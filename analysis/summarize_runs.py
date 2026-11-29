"""Session tables: episode means within seeds, then equally weighted seed statistics."""

import argparse
from pathlib import Path

import pandas as pd

METRICS = [
    "success",
    "full_success",
    "target_error_mm",
    "entry_error_mm",
    "damage_mm",
    "retract_damage_mm",
    "time_s",
]


def summarize_runs(root: Path) -> str:
    """Write primary RETRACT and reference tables; distances mm, time seconds.

    Baselines have one evaluation seed; their population standard deviation is zero.
    Missing crossing/HOLD measurements remain NaN rather than becoming zero errors.
    """
    sections = []
    for mode in ("retract", "no_retract"):
        files = sorted(root.glob(f"*/evaluations/{mode}/*.csv"))
        if not files:
            continue
        rows = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        if "imaging" not in rows:
            rows["imaging"] = "optimistic"
        if "training_imaging" not in rows:
            rows["training_imaging"] = "unknown"
        seeds = rows.groupby(["imaging", "condition", "controller", "training_imaging", "seed"])[
            METRICS
        ].mean()
        for (imaging, condition), group in seeds.groupby(level=["imaging", "condition"]):
            stats = group.groupby(level=["controller", "training_imaging"])[METRICS].agg(
                ["mean", "std", "count"]
            )
            table = pd.DataFrame(index=stats.index)
            for metric in METRICS:
                mean, std = stats[metric]["mean"], stats[metric]["std"]
                std = std.mask(stats[metric]["count"] == 1, 0.0)
                table[metric] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(mean, std, strict=True)]
            table.to_csv(root / f"summary_{mode}_{imaging}_{condition}.csv")
            label = "PRIMARY" if mode == "retract" else "REFERENCE"
            sections.append(f"{label} {mode} / {imaging} / {condition}\n{table.to_string()}")
    text = "\n\n".join(sections) + "\n"
    (root / "summary.md").write_text(text)
    return text


def main() -> None:
    """Print and save all available session tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(summarize_runs(parser.parse_args().root))


if __name__ == "__main__":
    main()
