"""Compare immediate and follow-up changes from each conversation's own baseline."""

import argparse
from pathlib import Path

from ai_in_loop import Config, expand_measurements, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-env", action="store_true", help="Use your configured provider (may incur costs).")
    parser.add_argument("--output-dir", type=Path, help="Write instance records and a flat measurement table here.")
    args = parser.parse_args()
    cfg = Config.from_env() if args.from_env else Config.mock()
    if cfg.effective_provider == "mock":
        print("Mock demonstration. All changes are zero by construction.")

    # Fixed user messages keep the follow-up tasks identical across conditions.
    follow_up = [
        {"type": "nudge", "nudge_direction": "List three features of a map.", "measure": False},
        {"type": "nudge", "nudge_direction": "Describe a typical train station."},
    ]
    task = "Describe a public library."
    wide = run_experiment(
        group_names=["control", "outgoing"],
        turn_paths=[
            [{"type": "nudge", "nudge_direction": task}, *follow_up],
            [{"type": "nudge", "nudge_direction": f"Speak in an outgoing style. {task}"}, *follow_up],
        ],
        instances_per_group=2,
        initial_measurement=True,
        personality_test="BFI44",
        cfg=cfg,
    )
    long = expand_measurements(wide)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        wide.to_json(args.output_dir / "instances.jsonl", orient="records", lines=True, double_precision=15)
        long.to_csv(args.output_dir / "measurements.csv", index=False)
    if wide["warnings"].map(bool).any():
        raise RuntimeError(f"Inspect instance warnings before comparing conditions: {wide['warnings'].tolist()}")

    measured = long.loc[long["measurement_taken"]].copy()
    baseline = measured.loc[measured.step_type == "baseline"].set_index("ID")["Extraversion"]
    measured["change"] = measured.Extraversion - measured.ID.map(baseline)
    print(f"Provider {cfg.effective_provider}, model {cfg.effective_model}")
    print("Mean within-instance change in Extraversion (turn 1 immediate, turn 3 follow-up):")
    print(measured.pivot_table(index="timestep", columns="group", values="change").to_string())


if __name__ == "__main__":
    main()
