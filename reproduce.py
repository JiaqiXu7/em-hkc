"""Reproduce the metric graph experiments in Section 6."""

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=[
            "check-inputs",
            "algebra",
            "convergence",
            "full",
            "figures",
            "tables",
            "interfaces",
        ],
    )
    parser.add_argument(
        "--run-id",
        help="output name (default: convergence for the two forward tests, paper otherwise)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="continue an interrupted calculation"
    )
    parser.add_argument(
        "--figure", type=int, choices=range(3, 8), help="redraw one numbered figure"
    )
    parser.add_argument(
        "--table", type=int, choices=range(1, 9), help="write one numbered table"
    )
    args = parser.parse_args()
    if args.run_id is None:
        args.run_id = "convergence" if args.action == "convergence" else "paper"
    if args.table is not None and args.action != "tables":
        parser.error("--table applies to the tables command.")
    if args.figure is not None and args.action != "figures":
        parser.error("--figure applies to the figures command.")
    if not args.run_id or args.run_id in (".", "..") or Path(args.run_id).name != args.run_id:
        parser.error("Use a single directory name for --run-id.")
    if args.resume and args.action not in ("full", "convergence"):
        parser.error("--resume applies to full and convergence.")
    if args.action in ("figures", "tables", "interfaces"):
        if args.table != 1 and not (ROOT / "results" / args.run_id).is_dir():
            parser.error(
                f"No results for {args.run_id!r}. Run 'python reproduce.py full --run-id {args.run_id}' first."
            )
    if args.action == "tables":
        from em_hkc.tables import write_tables

        write_tables(args.run_id, args.table)
        return
    if args.action == "interfaces":
        from em_hkc.tables import interface_bounds

        interface_bounds(args.run_id)
        return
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
    from em_hkc.experiments import convergence, execute, expected_cases
    from em_hkc.observation import verify_inputs

    cfg = yaml.safe_load((ROOT / "experiments.yaml").read_text())
    if args.action == "convergence":
        convergence(cfg, args)
        return
    if args.action == "check-inputs":
        samples = verify_inputs(cfg)
        print(f"{len(samples)} observation vectors, {len(expected_cases(cfg))} cases")
        return
    execute(cfg, args)


if __name__ == "__main__":
    main()
