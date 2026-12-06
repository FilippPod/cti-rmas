from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default="data/processed/cti_hal")
    parser.add_argument("--output-dir", default="data/processed/cti_hal/test_gold_review")
    args = parser.parse_args()

    root = Path(args.processed_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    templates = read_jsonl(root / "test_gold_annotation_templates.jsonl")
    sequences = {
        record["report_id"]: record
        for record in read_jsonl(root / "report_sequences_test.jsonl")
    }
    manifest_rows: list[dict[str, Any]] = []

    for template in templates:
        report_id = template["report_id"]
        report_dir = output / safe_name(report_id)
        report_dir.mkdir(parents=True, exist_ok=True)
        sequence = sequences[report_id]

        ioc_rows = []
        for index, candidate in enumerate(template["ioc_candidates_for_review"], start=1):
            ioc_rows.append({
                "candidate_id": f"{report_id}__ioc_{index:04d}",
                "report_id": report_id,
                "page_number": candidate["page_number"],
                "source_type": candidate["source_type"],
                "table_id": candidate.get("table_id") or "",
                "row_index": candidate.get("row_index") if candidate.get("row_index") is not None else "",
                "column_name": candidate.get("column_name") or "",
                "candidate_type": candidate["ioc_type"],
                "candidate_value": candidate["value"],
                "accepted": "",
                "corrected_type": "",
                "corrected_value": "",
                "reviewer_note": "",
            })
        write_csv(
            report_dir / "ioc_review.csv",
            ioc_rows,
            ["candidate_id", "report_id", "page_number", "source_type", "table_id", "row_index", "column_name", "candidate_type", "candidate_value", "accepted", "corrected_type", "corrected_value", "reviewer_note"],
        )

        prose_rows = []
        for index, label in enumerate(sequence["ttp_labels"], start=1):
            prose_rows.append({
                "prose_evidence_id": f"{report_id}__prose_{index:04d}",
                "report_id": report_id,
                "page_number": label["page_number"],
                "context": label["context"],
                "technique": label["technique"],
                "sub_technique": label.get("sub_technique") or "",
                "tactic": ";".join(
    str(value) for value in (label.get("tactic") or []) if value is not None
),
                "tool": ";".join(str(value) for value in (label.get("tool") or []) if value is not None),
"tool_name": ";".join(
    str(value) for value in (label.get("tool_name") or []) if value is not None
),
            })
        write_csv(
            report_dir / "prose_evidence.csv",
            prose_rows,
            ["prose_evidence_id", "report_id", "page_number", "context", "technique", "sub_technique", "tactic", "tool", "tool_name"],
        )

        write_csv(
            report_dir / "cross_source_relations.csv",
            [],
            ["relation_id", "report_id", "prose_evidence_id", "source_entity", "source_type", "relation", "target_ioc_candidate_id", "target_ioc_value", "evidence_note", "accepted"],
        )

        (report_dir / "README.txt").write_text(
            "1. In ioc_review.csv, set accepted to TRUE only for genuine IoCs in a table or explicit IoC list.\n"
            "2. Correct candidate_type/value only when extraction or normalization is wrong.\n"
            "3. Add missed valid IoCs as new rows; set candidate_id to MANUAL_001, MANUAL_002, etc.\n"
            "4. In cross_source_relations.csv, add only relations directly supported by the report.\n"
            "5. Use prose_evidence.csv to cite the prose evidence and ioc_review.csv candidate_id for structured evidence.\n",
            encoding="utf-8",
        )
        manifest_rows.append({
            "report_id": report_id,
            "actor": template["actor"],
            "pdf_relative_path": template["pdf_relative_path"],
            "ioc_candidates": len(ioc_rows),
            "prose_evidence_rows": len(prose_rows),
            "review_directory": str(report_dir),
        })

    write_csv(
        output / "review_manifest.csv",
        manifest_rows,
        ["report_id", "actor", "pdf_relative_path", "ioc_candidates", "prose_evidence_rows", "review_directory"],
    )
    print(json.dumps({"test_reports": len(manifest_rows), "output_dir": str(output), "ioc_candidates": sum(row["ioc_candidates"] for row in manifest_rows)}, indent=2))


if __name__ == "__main__":
    main()