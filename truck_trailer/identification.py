"""Identify a reduced steering/contact model using independent MuJoCo experiments."""
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
import argparse
import csv
import json
from math import radians, sin, cos, tan

import numpy as np
from scipy.optimize import least_squares

from .simulation import AccelerationCommand, CONTROL_PERIOD, InitialState, TruckTrailerSimulator, STEERING_LIMIT

WHEELBASE = 3.6
CALIBRATION_PATH = Path(__file__).with_name("calibration.json")


@dataclass(frozen=True)
class CurvatureFit:
    attenuation: float
    center: float
    beta_width: float
    speed_factor: float

    def curvature(self, delta, beta, speed, ops=np):
        """Signed yaw per unit signed longitudinal distance, in 1/m.

        The Gaussian term captures the observed articulation-dependent contact
        response. The even steering factor preserves left/right symmetry.
        """
        ideal = ops.tan(delta) / WHEELBASE
        scale = (ops.tan(delta) / tan(STEERING_LIMIT))**2
        correction = self.attenuation * scale * ops.exp(
            -((beta-self.center*delta)/self.beta_width)**2
            + self.speed_factor*(speed-.5))
        return ideal/(1+correction)


@dataclass(frozen=True)
class Calibration:
    forward: CurvatureFit
    reverse: CurvatureFit

    def for_gear(self, gear):
        return self.forward if gear > 0 else self.reverse


def load_calibration(path=CALIBRATION_PATH):
    data = json.loads(Path(path).read_text())
    return Calibration(CurvatureFit(**data["forward"]), CurvatureFit(**data["reverse"]))


def collect():
    """Independent fixed-pedal tests; mirrored negative angles are held out."""
    rows=[]
    # Each trial starts from rest, settles the steering under service brake,
    # then drives for five seconds at a fixed torque demand.
    for gear, deg, beta, pedal in product((-1,1),(0,10,15,20,25,30,-15,-25,-30),
                                          (-30,0,30),(.25,.4)):
        sim=TruckTrailerSimulator("bench")
        try:
            obs=sim.reset(InitialState(trailer_heading=-radians(beta)))
            delta=radians(deg)
            for _ in range(30):
                obs=sim.step(AccelerationCommand(0,.8,delta,gear))
            for _ in range(100):
                prev=obs
                obs=sim.step(AccelerationCommand(pedal,0,delta,gear))
                if abs(obs.articulation_angle)>radians(55) or obs.collision:
                    break
                if abs(obs.velocity)<.2:
                    continue
                yaw=(obs.tractor_heading-prev.tractor_heading+np.pi)%(2*np.pi)-np.pi
                th=prev.tractor_heading+yaw/2
                dx=(obs.tractor_x-prev.tractor_x)/CONTROL_PERIOD
                dy=(obs.tractor_y-prev.tractor_y)/CONTROL_PERIOD
                v=(obs.velocity+prev.velocity)/2
                trayaw=(obs.trailer_heading-prev.trailer_heading+np.pi)%(2*np.pi)-np.pi
                rows.append(dict(gear=gear,steering_deg=deg,beta_start=beta,pedal=pedal,
                                 v=v,delta=(obs.steering_angle+prev.steering_angle)/2,
                                 beta=(obs.articulation_angle+prev.articulation_angle)/2,
                                 yaw=yaw/CONTROL_PERIOD,trayaw=trayaw/CONTROL_PERIOD,
                                 lateral=-sin(th)*dx+cos(th)*dy,
                                 longitudinal=cos(th)*dx+sin(th)*dy))
        finally:
            sim.close()
    return rows


def fit(rows):
    data=np.array([[float(r[k]) for k in ("gear","steering_deg","v","delta","beta","yaw","trayaw")] for r in rows])
    models, metrics = {}, {}
    for gear,name in ((1,"forward"),(-1,"reverse")):
        selected=data[(data[:,0]==gear)&(abs(data[:,2])>.25)&(abs(data[:,1])>=10)]
        train=selected[selected[:,1]>0]
        test=selected[selected[:,1]<0]
        def unpack(a):
            v,delta,beta,yaw=a[:,2:6].T
            return v,delta,beta,yaw/v
        def residual(p,a):
            v,delta,beta,target=unpack(a)
            return CurvatureFit(*p).curvature(delta,beta,abs(v))-target
        params=least_squares(lambda p:residual(p,train),[1,-.1,.3,1],
                             bounds=([0,-1,.05,-2],[5,1,1,5]),loss="soft_l1",f_scale=.01).x
        model=CurvatureFit(*map(float,params))
        models[name]=asdict(model)
        m={}
        for label,a in (("train",train),("heldout",test)):
            if not len(a):
                continue
            v,delta,beta,target=unpack(a)
            m[label]={"samples":len(a),"min_speed_mps":float(min(abs(v))),
                      "max_speed_mps":float(max(abs(v))),
                      "ideal_rmse_per_m":float(np.sqrt(np.mean((np.tan(delta)/WHEELBASE-target)**2))),
                      "fitted_rmse_per_m":float(np.sqrt(np.mean(residual(params,a)**2)))}
        metrics[name]=m
    return {**models,"metrics":metrics,"model":"articulation-dependent curvature attenuation",
            "source":"MuJoCo bench, physical pedal interface; train positive angles, hold out negative angles"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--reuse",type=Path,help="Fit previously measured CSV")
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.reuse:
        rows=list(csv.DictReader(args.reuse.open()))
    else:
        rows=collect()
    with (args.output_dir/"samples.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=fit(rows)
    (args.output_dir/"calibration.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
