from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="data/processed/cti_hal/report_manifest.jsonl",
    )
    parser.add_argument(
        "--output",
        default="data/processed/cti_hal/splits/report_disjoint_split.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    reports = [
        report
        for report in read_jsonl(Path(args.manifest))
        if report.get("parse_status") == "ok"
    ]

    grouped: dict[str, list[dict]] = defaultdict(list)
    for report in reports:
        grouped[report["actor"]].append(report)

    rng = random.Random(args.seed)
    splits = {"train": [], "validation": [], "test": []}

    for actor, actor_reports in sorted(grouped.items()):
        actor_reports = sorted(actor_reports, key=lambda item: item["report_id"])
        rng.shuffle(actor_reports)

        count = len(actor_reports)
        train_count = max(1, round(count * 0.70))
        validation_count = max(1, round(count * 0.15))

        if train_count + validation_count >= count and count >= 3:
            validation_count = 1
            train_count = count - 2

        test_count = count - train_count - validation_count

        if test_count < 1 and count >= 3:
            test_count = 1
            train_count = max(1, count - validation_count - test_count)

        assignments = (
            [("train", report) for report in actor_reports[:train_count]]
            + [
                ("validation", report)
                for report in actor_reports[train_count:train_count + validation_count]
            ]
            + [
                ("test", report)
                for report in actor_reports[train_count + validation_count:]
            ]
        )

        for split_name, report in assignments:
            splits[split_name].append(
                {
                    "report_id": report["report_id"],
                    "actor": report["actor"],
                    "pdf_relative_path": report["pdf_relative_path"],
                }
            )

    output = {
        "seed": args.seed,
        "protocol": "report-disjoint, stratified by threat-group",
        "warning": (
            "Reports are never shared between splits. "
            "Threat groups may appear in multiple splits; "
            "a leave-one-group-out evaluation can be added separately."
        ),
        "counts": {name: len(items) for name, items in splits.items()},
        "splits": splits,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(json.dumps(output["counts"], indent=2))


if __name__ == "__main__":
    main()