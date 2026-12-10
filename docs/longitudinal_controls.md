# Longitudinal pedal control

The simulator supports two command interfaces. The original `ControlCommand(velocity_cmd, steering_cmd)` remains available for Adam's LQR and existing tests. The new `AccelerationCommand(acceleration_cmd, brake_cmd, steering_cmd, gear)` applies physical wheel torques rather than requesting a longitudinal speed. Both use the same MuJoCo bodies, joints, time step and Ackermann steering servos.

Both pedal demands are nonnegative magnitudes in m/s², steering is in radians, and gear is +1 (forward), −1 (reverse) or 0 (neutral). The acceleration magnitude names the nominal drive effort for a 22,000 kg combination. It is not a kinematic acceleration override. The service brake demand takes priority over drive. The gear interlock prevents an opposite-direction engagement until the measured speed is within 0.05 m/s of zero. Neutral removes propulsion; the vehicle coasts if the brake is released.

## Model

The 7,000 kg tractor drives its two rear wheels; the 15,000 kg trailer has no propulsion. The nominal drive torque per rear wheel is

`T_drive = gear * M_nominal * a_drive * r_w / 2`

where `a_drive` is the filtered acceleration demand. A torque governor tapers propulsion in the last 0.25 m/s below the yard speed cap. It does not impose speed by changing the state. Every wheel has a separate service-brake torque actuator. In pedal mode, each axle also receives rolling-resistance torque. With axle share `f`, wheel angular speed `omega`, and the axle's filtered brake demand `b`, the opposing torque per wheel is

`T_brake = -(M_nominal*b + C_rr*M*g) * f * r_w/2 * tanh(omega/0.15)`.

The smooth sign avoids commanding reverse rotation at standstill. The six service-brake actuators apply no propulsion. In legacy velocity mode, the new brake actuators are zero and the original wheel-speed servo is unchanged.

| Parameter | Value |
| --- | ---: |
| Nominal combination mass | 22,000 kg |
| Forward / reverse drive demands | 0.6 / 0.4 m/s² |
| Full yard service brake demand | 1.2 m/s² |
| Drive response time constant | 0.35 s |
| Tractor / trailer brake response time constants | 0.25 / 0.40 s |
| Drive / brake demand slew limits | 0.8 / 2.0 m/s³ |
| Brake/rolling force shares: front / rear / trailer | 16% / 27% / 57% |
| Rolling resistance coefficient | 0.006 |
| Equivalent wheel radius | 0.5 m |
| Forward / reverse yard speed caps | 3 / 1 m/s |

The demand filters approximate drive and brake build-up. The fixed axle shares approximate the nominal static axle load distribution. The EPA's heavy-duty vehicle model reports rolling resistance coefficients in a range of 0.006 to 0.01 ([EPA model](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P1007J05.TXT)). Low-speed tractor-trailer acceleration depends on the drivetrain and load ([SAE test study](https://saemobilus.sae.org/papers/low-speed-acceleration-tractor-semitrailers-equipped-automated-transmissions-2012-01-0597)). These sources motivate the structure and scale; the yard demands and response constants are provisional simulator assumptions, not a fit to a specific truck. No transmission map, engine power curve, pneumatic circuit, suspension, load-dependent brake system, or ABS is modeled.

## Bench verification

Accelerate for 6 s, release both pedals for 1 s, and request the full service brake for 5 s. Each experiment uses the same flat bench and no steering. The observed signed speed is an output of MuJoCo's dynamics.

| Quantity | Forward | Reverse |
| --- | ---: | ---: |
| Peak speed magnitude | 2.91 m/s | 0.96 m/s |
| Peak drive acceleration magnitude | 0.52 m/s² | 0.33 m/s² |
| Speed at brake request (magnitude) | 2.90 m/s | 0.92 m/s |
| Peak braking deceleration | 1.22 m/s² | 1.13 m/s² |
| Time to speed ≤ 0.05 m/s | 2.75 s | 1.10 s |
| Distance to speed ≤ 0.05 m/s | 4.40 m | 0.62 m |

Both runs stop without changing direction or contacting an obstacle. Brake tests check opposing torque on every wheel, brake priority, near-zero gear interlock, steering response and compatibility with legacy commands. The observation includes average measured longitudinal acceleration over the last 0.05 s. The `longitudinal_telemetry` property gives engaged gear, filtered pedal demands and commanded wheel torques (the brake torques include the rolling-resistance contribution).

The spatial trajectory generator retains velocity freedom. Its conservative planning envelope defaults to acceleration 0.4 m/s² forward and 0.25 m/s² reverse, braking 0.5 m/s², and a 0.4 s stop-distance allowance for brake build-up. These are envelope parameters, not enforced acceleration commands. Adam's controller has not been changed to use either the new pedals or the envelope.

## Run

```sh
python -m truck_trailer.longitudinal_benchmark --output-dir longitudinal-results
python -m truck_trailer --scene bench --acceleration-mode --accel 0.6 --seconds 6
mjpython -m truck_trailer --scene bench --acceleration-mode --viewer
```

The benchmark saves forward/reverse CSV histories, JSON metrics and a plot. In the viewer, press W to increase acceleration demand, X to increase brake demand, Z to release both pedals, S for full service brake, F/V/N for forward/reverse/neutral, A/D to steer, C to center, R to reset. Keyboard commands are latched; Z releases the pedals rather than setting velocity to zero.

From Python:

```python
from truck_trailer.simulation import AccelerationCommand, TruckTrailerSimulator

sim = TruckTrailerSimulator("bench")
try:
    for _ in range(60):
        obs = sim.step(AccelerationCommand(acceleration_cmd=0.6, gear=1))
    for _ in range(60):
        obs = sim.step(AccelerationCommand(brake_cmd=1.2, gear=1))
finally:
    sim.close()
```
