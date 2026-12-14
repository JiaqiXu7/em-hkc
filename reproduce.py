"""Run the metric graph experiments or redraw the numerical figures."""

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check-inputs", "algebra", "full", "figures"])
    parser.add_argument(
        "--run-id", default="paper", help="local output directory name (default: paper)"
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue an interrupted full run"
    )
    parser.add_argument(
        "--figure", type=int, choices=range(3, 10), help="redraw one numbered figure"
    )
    args = parser.parse_args()
    if args.figure is not None and args.action != "figures":
        parser.error("--figure applies to the figures command.")
    if not args.run_id or args.run_id in (".", "..") or Path(args.run_id).name != args.run_id:
        parser.error("Use a single directory name for --run-id.")
    if args.resume and args.action != "full":
        parser.error("--resume applies to full runs.")
    if args.action == "figures":
        from em_hkc.figures import draw

        draw(args.run_id, args.figure)
        return
    if args.action == "algebra":
        from em_hkc.validation import check_algebra

        out = ROOT / "reports" / args.run_id / "algebra"
        basis, traces = check_algebra(out)
        if not basis["all_checks_passed"] or not traces["passed"]:
            raise RuntimeError("Algebra check failed")
        print(f"Algebra checks passed. See {out}")
        return
    from em_hkc.experiments import execute, expected_cases
    from em_hkc.observation import verify_inputs

    cfg = yaml.safe_load((ROOT / "experiments.yaml").read_text())
    if args.action == "check-inputs":
        samples = verify_inputs(cfg)
        print(f"{len(samples)} observation vectors, {len(expected_cases(cfg))} cases")
        return
    execute(cfg, args)


if __name__ == "__main__":
    main()
