"""Measure physical accelerator, coast and service-brake responses on the bench."""
import argparse
import csv
import json
from math import hypot
from pathlib import Path

from .simulation import (AccelerationCommand, CONTROL_PERIOD, FORWARD_ACCEL_LIMIT,
                         REVERSE_ACCEL_LIMIT, SERVICE_BRAKE_LIMIT, TruckTrailerSimulator)


def run_profile(gear: int):
    """Return time histories and phase metrics from a fixed pedal experiment."""
    accel = FORWARD_ACCEL_LIMIT if gear > 0 else REVERSE_ACCEL_LIMIT
    phases = (
        ("accelerate", AccelerationCommand(accel, 0., 0., gear), 6.),
        ("coast", AccelerationCommand(0., 0., 0., gear), 1.),
        ("brake", AccelerationCommand(0., SERVICE_BRAKE_LIMIT, 0., gear), 5.),
    )
    sim = TruckTrailerSimulator("bench")
    try:
        initial = sim.reset()
        history = []
        metrics = []
        def row(phase, command, obs):
            t = sim.longitudinal_telemetry
            return {"phase": phase, "time_s": obs.time,
                    "tractor_x_m": obs.tractor_x, "tractor_y_m": obs.tractor_y,
                    "trailer_x_m": obs.trailer_x, "trailer_y_m": obs.trailer_y,
                    "velocity_mps": obs.velocity,
                    "acceleration_mps2": obs.longitudinal_acceleration_mps2,
                    "accel_command_mps2": command.acceleration_cmd,
                    "brake_command_mps2": command.brake_cmd,
                    "engaged_gear": t.engaged_gear,
                    "drive_demand_mps2": t.drive_demand_mps2,
                    "tractor_brake_demand_mps2": t.tractor_brake_demand_mps2,
                    "trailer_brake_demand_mps2": t.trailer_brake_demand_mps2,
                    "left_drive_torque_nm": t.drive_torque_nm[0],
                    "right_drive_torque_nm": t.drive_torque_nm[1],
                    **{f"{name}_torque_nm": v for name,v in zip(("front_left_brake","front_right_brake",
                        "rear_left_brake","rear_right_brake","trailer_left_brake","trailer_right_brake"),t.brake_torques_nm)},
                    "collision": obs.collision}
        history.append(row("initial", AccelerationCommand(gear=gear), initial))
        for phase,command,duration in phases:
            start = sim.observe()
            samples = []
            for _ in range(round(duration/CONTROL_PERIOD)):
                observation = sim.step(command)
                samples.append(observation)
                history.append(row(phase, command, observation))
            end = samples[-1]
            entry = {"phase": phase, "start_speed_mps": start.velocity, "end_speed_mps": end.velocity,
                     "distance_m": hypot(end.tractor_x-start.tractor_x, end.tractor_y-start.tractor_y),
                     "peak_acceleration_mps2": max(0.0, max(gear*o.longitudinal_acceleration_mps2 for o in samples)),
                     "peak_deceleration_mps2": max(0.0, max(-gear*o.longitudinal_acceleration_mps2 for o in samples))}
            if phase == "brake":
                stop = next((o for o in samples if abs(o.velocity) <= .05), None)
                entry.update(stopping_time_s=stop.time-start.time if stop else None,
                             stopping_distance_m=hypot(stop.tractor_x-start.tractor_x,
                                                       stop.tractor_y-start.tractor_y) if stop else None)
            metrics.append(entry)
        return history, {"gear": gear, "nominal_drive_demand_mps2": accel, "phases": metrics,
                         "max_abs_speed_mps": max(abs(row["velocity_mps"]) for row in history),
                         "collision": any(row["collision"] for row in history),
                         "final_speed_mps": history[-1]["velocity_mps"]}
    finally:
        sim.close()


def _save_plot(histories, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex="col", facecolor="#f4f7fa")
    fig.subplots_adjust(top=.84, bottom=.09, left=.10, right=.96, hspace=.24, wspace=.27)
    colors = {"velocity":"#167b75", "acceleration":"#4679b2", "drive":"#24845e", "brake":"#b45d3f", "trailer":"#d39b38"}
    for col, (history, metrics) in enumerate(histories):
        t = [r["time_s"] for r in history]
        a,b,c = axes[:,col]
        a.plot(t,[r["velocity_mps"] for r in history],color=colors["velocity"],lw=2.2)
        b.plot(t,[r["acceleration_mps2"] for r in history],color=colors["acceleration"],lw=1.8)
        c.plot(t,[r["drive_demand_mps2"] for r in history],label="Drive demand",color=colors["drive"],lw=2)
        c.plot(t,[r["tractor_brake_demand_mps2"] for r in history],label="Tractor brake",color=colors["brake"],lw=2)
        c.plot(t,[r["trailer_brake_demand_mps2"] for r in history],label="Trailer brake",color=colors["trailer"],lw=2,ls="--")
        a.set_title("FORWARD" if metrics["gear"]>0 else "REVERSE",loc="left",fontweight="bold",color="#243e51")
        for ax in (a,b,c):
            ax.axvline(6,color="#718292",linestyle=":",lw=1)
            ax.axvline(7,color="#718292",linestyle=":",lw=1)
            ax.grid(color="#dce3e9",lw=.6);ax.set_axisbelow(True)
            ax.spines[["top","right"]].set_visible(False)
        a.axhline(0,color="#899aa5",lw=.7);b.axhline(0,color="#899aa5",lw=.7)
        a.set_ylabel("Signed speed (m/s)")
        b.set_ylabel("Signed accel. (m/s²)")
        c.set_ylabel("Actuator demand (m/s²)")
        c.set_xlabel("Simulation time (s)")
    axes[2,0].legend(loc="upper left",fontsize=8,frameon=False)
    fig.text(.10,.96,"MUJOCO LONGITUDINAL BENCH  /  22,000 kg RIG",fontsize=10,color="#167b75",weight="bold")
    fig.text(.10,.915,"Accelerate, coast, brake — speed emerges from physics",fontsize=20,color="#243e51",weight="bold")
    fig.text(.10,.873,"6 s drive  |  1 s coast  |  5 s service brake",fontsize=10,color="#657889")
    fig.savefig(output,dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    results = []
    for gear,name in ((1,"forward"),(-1,"reverse")):
        history, metrics = run_profile(gear)
        results.append((history,metrics))
        with (args.output_dir/f"{name}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(history[0]))
            writer.writeheader();writer.writerows(history)
    report = [m for _,m in results]
    (args.output_dir/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    _save_plot(results,args.output_dir/"longitudinal-profiles.png")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
