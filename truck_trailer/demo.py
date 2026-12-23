"""Run the integrated V1.0 docking demo using a verified Hybrid A* plan."""
import argparse
from pathlib import Path

from .nmpc import NMPCConfig
from .nmpc_benchmark import run

CASES = ("course-easy", "course-medium", "course-hard", "course-maneuver")
ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES, nargs="?", default="course-maneuver")
    parser.add_argument("--output-dir", type=Path, default=Path("results/demo"))
    parser.add_argument("--preview", action="store_true", help="Open the live MuJoCo viewer")
    parser.add_argument("--record", action="store_true", help="Save measured MuJoCo state for video replay")
    args = parser.parse_args()
    plan = ROOT / "docs" / "benchmarks" / "calibrated" / f"{args.case}.json.gz"
    config = NMPCConfig(planning_limit_deg=26. if args.case == "course-medium" else 20.)
    result = run(args.case, args.output_dir / args.case, plan_file=plan,
                 config=config, preview=args.preview, terminal_recovery=True,
                 record_state=args.record)
    return 0 if result["status"] == "docked" else 1


if __name__ == "__main__":
    raise SystemExit(main())
