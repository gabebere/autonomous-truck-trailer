"""Experimental nonlinear, spatial-reference pedal and steering MPC.

This module is independent of the LQR. It predicts the articulated kinematics
and a reduced longitudinal actuator model and jointly optimizes pedal effort
and steering rate. Actual physics and acceptance are evaluated in MuJoCo.
"""
from dataclasses import dataclass
from math import cos, hypot, isfinite, sin
from time import perf_counter

import casadi as ca
import numpy as np

from .planning import wrap
from .identification import load_calibration, WHEELBASE
from .simulation import (
    AccelerationCommand, CONTROL_PERIOD, STEERING_LIMIT, STEERING_RATE,
    FORWARD_ACCEL_LIMIT, REVERSE_ACCEL_LIMIT, SERVICE_BRAKE_LIMIT,
    DRIVE_RESPONSE_S, TRACTOR_BRAKE_RESPONSE_S, TRAILER_BRAKE_RESPONSE_S,
    DRIVE_DEMAND_RATE, BRAKE_DEMAND_RATE, SPEED_GOVERNOR_BAND,
    ROLLING_RESISTANCE_COEFF, VELOCITY_LIMITS, BRAKE_FRACTIONS,
)
from .trajectory import ReferenceSegment, SpatialTrajectory


@dataclass(frozen=True)
class NMPCConfig:
    period_s: float = 0.2
    horizon_steps: int = 18
    forward_speed_cap: float = 0.95
    reverse_speed_cap: float = 0.85
    progress_weight: float = 15.0
    max_iterations: int = 45
    calibrated: bool = True
    planning_limit_deg: float = 20.0
    steering_reserve_deg: float = 3.0
    aligned_staging: bool = False

    def __post_init__(self):
        if (not isfinite(self.period_s) or self.period_s < CONTROL_PERIOD
                or abs(self.period_s/CONTROL_PERIOD-round(self.period_s/CONTROL_PERIOD)) > 1e-8
                or self.horizon_steps < 2 or self.max_iterations < 1
                or not 0 < self.forward_speed_cap <= VELOCITY_LIMITS[1]
                or not 0 < self.reverse_speed_cap <= -VELOCITY_LIMITS[0]
                or not isfinite(self.progress_weight) or self.progress_weight <= 0
                or not 0 < self.planning_limit_deg <= 30
                or not 0 <= self.steering_reserve_deg < 30):
            raise ValueError("invalid MPC timing, horizon, or speed bounds")


def _clip(x, lo, hi):
    return ca.fmin(ca.fmax(x, lo), hi)


def _angle_error(angle):
    return ca.atan2(ca.sin(angle), ca.cos(angle))


class SegmentMPC:
    """One nonlinear program per constant-direction reference segment.

    State: tractor x/y, tractor/trailer yaw, speed magnitude, equivalent
    steering, drive/brake demands (tractor and trailer), local progress.
    Inputs: signed pedal effort and equivalent steering rate.
    """

    def __init__(self, segment: ReferenceSegment, config: NMPCConfig):
        self.segment = segment
        self.config = config
        self.gear = segment.direction
        self.s0 = segment.points[0].s_m
        self.s = np.array([p.s_m-self.s0 for p in segment.points])
        self.length = float(self.s[-1])
        self.xy = np.array([(p.tractor_x,p.tractor_y) for p in segment.points])
        self.theta = np.unwrap([p.tractor_heading for p in segment.points])
        self.trailer_theta = np.unwrap([p.trailer_heading for p in segment.points])
        self.steering = np.array([p.steering_rad for p in segment.points])
        self.speed = np.minimum([p.speed_limit_mps for p in segment.points],
                                config.forward_speed_cap if self.gear>0 else config.reverse_speed_cap)
        self.fit = load_calibration().for_gear(self.gear) if config.calibrated else None
        if self.fit:
            # At each geometric reference node estimate an admissible speed
            # with physical steering reserve. This is an upper bound, not a schedule.
            reserve = STEERING_LIMIT - np.deg2rad(config.steering_reserve_deg)
            speeds = np.linspace(.15, max(config.forward_speed_cap,config.reverse_speed_cap), 33)
            commands = np.linspace(0, reserve, 21)
            for i, (th,tt,delta) in enumerate(zip(self.theta,self.trailer_theta,self.steering)):
                if abs(delta)<1e-5:
                    continue
                beta = wrap(th-tt)*np.sign(delta)
                k = abs(np.tan(delta)/WHEELBASE)
                possible = np.max(self.fit.curvature(commands[None,:], beta, speeds[:,None]),axis=1)
                allowed = speeds[possible>=k]
                self.speed[i] = min(self.speed[i],float(allowed[-1]) if len(allowed) else .15)
        if self.fit:
            for i in range(len(self.speed)-2,-1,-1):
                self.speed[i] = min(self.speed[i], np.sqrt(self.speed[i+1]**2+2*.25*(self.s[i+1]-self.s[i])))
        self._last_progress = 0.0
        self._warm = None
        self._build()

    def project(self, x, y, heading):
        """Local projection prevents jumping to a later overlapping portion."""
        lo = max(0, int(np.searchsorted(self.s, self._last_progress-2.0))-1)
        hi = min(len(self.s)-1, int(np.searchsorted(self.s,self._last_progress+6.0))+1)
        if hi <= lo:
            return float(self.s[lo])
        starts, ends = self.xy[lo:hi], self.xy[lo+1:hi+1]
        d = ends-starts
        p = np.array([x,y])
        t = np.clip(np.sum((p-starts)*d,axis=1)/np.maximum(np.sum(d*d,axis=1),1e-12),0,1)
        error = starts+t[:,None]*d-p
        yaw = self.theta[lo:hi]+t*(self.theta[lo+1:hi+1]-self.theta[lo:hi])
        cost = np.sum(error*error,axis=1)+.15*(1-np.cos(heading-yaw))
        i = int(np.argmin(cost))
        progress = float(self.s[lo+i]+t[i]*(self.s[lo+i+1]-self.s[lo+i]))
        # Allow small negative corrections, but not a jump to another maneuver.
        self._last_progress = progress
        return progress

    def _build(self):
        cfg = self.config
        gear = self.gear
        n = cfg.horizon_steps
        dt = cfg.period_s
        stop = self.length
        drive_max = FORWARD_ACCEL_LIMIT if gear>0 else REVERSE_ACCEL_LIMIT
        max_gear_speed = VELOCITY_LIMITS[1] if gear>0 else -VELOCITY_LIMITS[0]
        # Numeric reference interpolation. Values are spatial, never timed.
        values = (self.xy[:,0],self.xy[:,1],self.theta,self.trailer_theta,self.steering,self.speed)
        lookup = [ca.interpolant(f"r{i}", "linear", [self.s.tolist()], np.asarray(a).tolist())
                  for i,a in enumerate(values)]

        def ref(s):
            s = _clip(s,0,stop)
            return [f(s) for f in lookup]

        def filter_demand(state, target, tau, rate, h):
            return state+_clip((target-state)*(1-np.exp(-h/tau)),-rate*h,rate*h)

        def advance(z,u):
            # Two substeps resolve the fast brake/drive response without
            # calling MuJoCo inside the optimizer.
            h = dt/2
            for _ in range(2):
                x,y,th,tt,v,delta,ad,bt,br,s = ca.vertsplit(z)
                effort, steer_rate = ca.vertsplit(u)
                a_cmd = ca.fmax(effort,0)
                b_cmd = ca.fmax(-effort,0)
                ad1 = filter_demand(ad,a_cmd,DRIVE_RESPONSE_S,DRIVE_DEMAND_RATE,h)
                bt1 = filter_demand(bt,b_cmd,TRACTOR_BRAKE_RESPONSE_S,BRAKE_DEMAND_RATE,h)
                br1 = filter_demand(br,b_cmd,TRAILER_BRAKE_RESPONSE_S,BRAKE_DEMAND_RATE,h)
                dm = _clip(delta+steer_rate*h/2,-STEERING_LIMIT,STEERING_LIMIT)
                delta1 = _clip(delta+steer_rate*h,-STEERING_LIMIT,STEERING_LIMIT)
                brake = (BRAKE_FRACTIONS["front"]+BRAKE_FRACTIONS["rear"])*(bt+bt1)/2+BRAKE_FRACTIONS["trailer"]*(br+br1)/2
                # Smooth approximate brake priority and release interlock.
                gate = 1/(1+((b_cmd+brake)/.025)**2)
                governor = _clip((max_gear_speed-v)/SPEED_GOVERNOR_BAND,0,1)
                drive = (ad+ad1)/2*gate*governor
                resistance = ROLLING_RESISTANCE_COEFF*9.81*ca.tanh(v/.075)
                accel = .98*(drive-brake-resistance)
                v1 = ca.fmax(0,v+h*accel)
                vm = gear*(v+v1)/2
                kappa = (self.fit.curvature(dm, _angle_error(th-tt), (v+v1)/2, ca)
                         if self.fit else ca.tan(dm)/WHEELBASE)
                yawrate = vm*kappa
                trayaw = vm*ca.sin(th-tt)/8.0
                thm = th+h*yawrate/2
                ttm = tt+h*trayaw/2
                # Midpoint kinematic integration.
                tt1 = tt+h*vm*ca.sin(thm-ttm)/8.0
                th1 = th+h*yawrate
                _,_,rth,_,_,_ = ref(s)
                s1 = s+h*ca.fmax(0,(v+v1)/2*ca.cos(thm-rth))
                z = ca.vertcat(x+h*vm*ca.cos(thm),y+h*vm*ca.sin(thm),
                               th1,tt1,v1,delta1,ad1,bt1,br1,s1)
            return z

        def track(z):
            x,y,th,tt,v,delta,ad,bt,br,s = ca.vertsplit(z)
            xr,yr,thr,ttr,dr,cap = ref(s)
            tx,ty = x-8*ca.cos(tt), y-8*ca.sin(tt)
            txr,tyr = xr-8*ca.cos(ttr),yr-8*ca.sin(ttr)
            tractor = (x-xr)**2+(y-yr)**2
            trailer = (tx-txr)**2+(ty-tyr)**2
            # Penalize full pose error, including transient articulation.
            ang = 1-ca.cos(th-thr)
            tang = 1-ca.cos(tt-ttr)
            beta = 1-ca.cos((th-tt)-(thr-ttr))
            speed_excess = ca.fmax(0,v-cap)
            remaining = ca.fmax(0,stop-s)
            # Increase endpoint importance within the last meter, where a
            # five-centimeter stopping tolerance is more important than progress.
            end_weight = 1+4*ca.exp(-remaining/.7)
            effective_steer = (ca.atan(WHEELBASE*self.fit.curvature(delta,_angle_error(th-tt),v,ca))
                               if self.fit else delta)
            return end_weight*(12*tractor+90*trailer+55*ang+100*tang+40*beta)+.9*(effective_steer-dr)**2+160*speed_excess**2

        U = ca.MX.sym("U",2,n)
        P = ca.MX.sym("P",12)  # measured state + preceding command
        z = P[:10]
        previous = P[10:]
        cost = 0
        constraints = []
        for k in range(n):
            u=U[:,k]
            next_z = advance(z,u)
            progress = _clip(next_z[9],0,stop)-_clip(z[9],0,stop)
            cost += track(next_z)*dt - cfg.progress_weight*progress
            cost += dt*(.08*u[0]**2+.15*u[1]**2)+.05*ca.sumsqr(u-previous)
            constraints.extend([_angle_error(next_z[2]-next_z[3]),next_z[4]])
            previous,z = u,next_z
        cost += 2.0*track(z)
        # Longitudinal terminal speed cost is applied only near the endpoint;
        # progress remains an optimized variable and not a timed reference.
        cost += 20*ca.exp(-ca.fmax(0,stop-z[9])/.7)*z[4]**2
        variables=ca.reshape(U,-1,1)
        nlp={"x":variables,"p":P,"f":cost,"g":ca.vertcat(*constraints)}
        opts={"ipopt.print_level":0,"print_time":False,"ipopt.sb":"yes",
              "ipopt.max_iter":cfg.max_iterations,"ipopt.tol":1e-4,
              "ipopt.acceptable_tol":2e-3,"ipopt.acceptable_iter":3,
              "ipopt.hessian_approximation":"limited-memory",
              "ipopt.warm_start_init_point":"yes"}
        self.solver=ca.nlpsol("mpc","ipopt",nlp,opts)
        self.lbx=np.tile([-SERVICE_BRAKE_LIMIT,-STEERING_RATE],n)
        self.ubx=np.tile([drive_max,STEERING_RATE],n)
        self.lbg=np.tile([-np.deg2rad(60),0.0],n)
        self.ubg=np.tile([np.deg2rad(60),max_gear_speed+.05],n)
        self._constraint_function=ca.Function("constraint_values",[variables,P],[nlp["g"]])

    def solve(self, observation, telemetry, previous):
        obs=observation
        s=self.project(obs.tractor_x,obs.tractor_y,obs.tractor_heading)
        z=np.array([obs.tractor_x,obs.tractor_y,obs.tractor_heading,obs.trailer_heading,
                    max(0,self.gear*obs.velocity),obs.steering_angle,
                    telemetry.drive_demand_mps2,telemetry.tractor_brake_demand_mps2,
                    telemetry.trailer_brake_demand_mps2,s,*previous],dtype=float)
        if self._warm is None:
            # Warm start in the intended steering direction with a gentle pedal.
            target=float(np.interp(min(s+.4,self.length),self.s,self.steering))
            rate=np.clip((target-obs.steering_angle)/self.config.period_s,-STEERING_RATE,STEERING_RATE)
            initial=np.tile([.15,rate], self.config.horizon_steps)
        else:
            initial=np.r_[self._warm[2:],self._warm[-2:]]
        t=perf_counter()
        try:
            result=self.solver(x0=initial,p=z,lbx=self.lbx,ubx=self.ubx,lbg=self.lbg,ubg=self.ubg)
            values=np.asarray(result["x"]).ravel()
            status=self.solver.stats()["return_status"]
            g=np.asarray(self._constraint_function(values,z)).ravel()
            feasible=(np.all(np.isfinite(values)) and np.all(np.isfinite(g))
                      and np.all(values>=self.lbx-1e-4) and np.all(values<=self.ubx+1e-4)
                      and np.all(g>=self.lbg-1e-4) and np.all(g<=self.ubg+1e-4))
        except RuntimeError:
            values=None;status="solver_error";feasible=False
        elapsed=perf_counter()-t
        if not feasible:
            self._warm=None
            return None,status,elapsed
        self._warm=values
        return values[:2],status,elapsed


class NMPCController:
    """Segment-aware integrated MPC; all outputs use AccelerationCommand."""
    def __init__(self, reference: SpatialTrajectory, config: NMPCConfig = NMPCConfig()):
        self.reference=reference
        self.config=config
        self.index=0
        self._models={}
        self._previous=np.zeros(2)
        self._next_solve=-1.0
        self._command=None
        self.solve_times=[]
        self.solve_statuses=[]
        self.fallbacks=0
        self.finished=not reference.segments

    def _model(self):
        if self.index not in self._models:
            self._models[self.index]=SegmentMPC(self.reference.segments[self.index],self.config)
        return self._models[self.index]

    def command(self, observation, telemetry):
        obs=observation
        if self.finished:
            return AccelerationCommand(brake_cmd=SERVICE_BRAKE_LIMIT,steering_cmd=obs.steering_angle,gear=0)
        segment=self.reference.segments[self.index]
        end=segment.points[-1]
        final=self.index==len(self.reference.segments)-1
        terr=hypot(obs.trailer_x-end.trailer_x,obs.trailer_y-end.trailer_y)
        cerr=hypot(obs.tractor_x-end.tractor_x,obs.tractor_y-end.tractor_y)
        angle=abs(wrap(obs.trailer_heading-end.trailer_heading))
        if final:
            at_stop=terr<.037 and angle<np.deg2rad(2.5) and abs(obs.velocity)<.035
        else:
            # A gear-change cusp is not the final docking target. Permit a
            # small correctable pose offset, but require both headings and near-zero speed.
            tractor_angle=abs(wrap(obs.tractor_heading-end.tractor_heading))
            at_stop=(terr<.10 and cerr<.18 and angle<np.deg2rad(3)
                     and tractor_angle<np.deg2rad(5) and abs(obs.velocity)<.035)
        if not final and self.config.aligned_staging and not at_stop:
            # A recovery staging point only fixes alignment. If the next
            # reference is a straight reverse, beginning partway down that
            # already checked line is valid once both axles are aligned.
            following = self.reference.segments[self.index+1]
            if (segment.direction == 1 and following.direction == -1
                    and max(abs(p.steering_rad) for p in following.points) < 1e-6
                    and abs(obs.velocity) < .035):
                th = end.trailer_heading
                dx, dy = obs.trailer_x-end.trailer_x, obs.trailer_y-end.trailer_y
                cx, cy = obs.tractor_x-end.tractor_x, obs.tractor_y-end.tractor_y
                along = dx*cos(th)+dy*sin(th)
                trailer_lateral = abs(-dx*sin(th)+dy*cos(th))
                tractor_lateral = abs(-cx*sin(th)+cy*cos(th))
                at_stop = (-1.5 < along <= .1 and trailer_lateral < .08
                           and tractor_lateral < .12 and angle < np.deg2rad(1)
                           and abs(wrap(obs.tractor_heading-end.tractor_heading)) < np.deg2rad(1.5))
        if at_stop:
            if final:
                self.finished=True
                return AccelerationCommand(brake_cmd=SERVICE_BRAKE_LIMIT,steering_cmd=obs.steering_angle,gear=segment.direction)
            self.index+=1
            self._previous=np.zeros(2)
            self._next_solve=-1
            self._command=None
            segment=self.reference.segments[self.index]
        if self._command is not None and obs.time < self._next_solve-1e-8:
            return self._command
        if obs.velocity*segment.direction < -.05:
            return AccelerationCommand(brake_cmd=SERVICE_BRAKE_LIMIT,steering_cmd=obs.steering_angle,gear=segment.direction)
        model=self._model()
        answer,status,elapsed=model.solve(obs,telemetry,self._previous)
        self.solve_times.append(elapsed)
        self.solve_statuses.append(status)
        if answer is None:
            self.fallbacks+=1
            self._previous=np.array([-SERVICE_BRAKE_LIMIT,0.])
            self._command=AccelerationCommand(0.,SERVICE_BRAKE_LIMIT,obs.steering_angle,segment.direction)
        else:
            effort,rate=map(float,np.clip(answer,model.lbx[:2],model.ubx[:2]))
            # Signed effort prevents simultaneous throttle and braking.
            effort=0. if abs(effort)<1e-4 else effort
            steer=float(np.clip(obs.steering_angle+rate*self.config.period_s,-STEERING_LIMIT,STEERING_LIMIT))
            self._previous=np.array([effort,rate])
            self._command=AccelerationCommand(max(0.,effort),max(0.,-effort),steer,segment.direction)
        self._next_solve=obs.time+self.config.period_s
        return self._command
