from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def compact_table(table: dict[str, Any]) -> dict[str, Any]:
    return {
        "table_id": table["table_id"],
        "page_number": int(table["page_number"]),
        "header": table.get("header") or [],
        "rows": table.get("rows") or [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default="data/processed/cti_hal")
    args = parser.parse_args()
    root = Path(args.processed_dir)

    manifest = [row for row in read_jsonl(root / "report_manifest.jsonl") if row.get("parse_status") == "ok"]
    chunks = read_jsonl(root / "prose_chunks.jsonl")
    tables = read_jsonl(root / "tables.jsonl")
    iocs = read_jsonl(root / "iocs.jsonl")
    labels = read_jsonl(root / "ttp_labels.jsonl")
    split_document = json.loads((root / "splits" / "report_disjoint_split.json").read_text(encoding="utf-8"))
    report_to_split = {
        item["report_id"]: split
        for split, items in split_document["splits"].items()
        for item in items
    }

    chunks_by_report: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tables_by_report: dict[str, list[dict[str, Any]]] = defaultdict(list)
    iocs_by_report: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labels_by_report: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in chunks:
        chunks_by_report[row["report_id"]].append(row)
    for row in tables:
        tables_by_report[row["report_id"]].append(row)
    for row in iocs:
        iocs_by_report[row["report_id"]].append(row)
    for row in labels:
        if row.get("technique"):
            labels_by_report[row["report_id"]].append(row)

    output: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    gold_templates: list[dict[str, Any]] = []

    for report in manifest:
        report_id = report["report_id"]
        split = report_to_split.get(report_id)
        if split is None:
            continue

        prose_units = [
            {
                "unit_id": chunk["chunk_id"],
                "page_number": int(chunk["page_number"]),
                "chunk_index": int(chunk["chunk_index"]),
                "text": chunk["text"],
            }
            for chunk in sorted(
                chunks_by_report[report_id],
                key=lambda item: (int(item["page_number"]), int(item["chunk_index"])),
            )
        ]
        structured_units = [
            compact_table(table)
            for table in sorted(tables_by_report[report_id], key=lambda item: (int(item["page_number"]), int(item["table_index"])))
        ]
        ttp_labels = [
            {
                "page_number": int(label["page_number"]),
                "context": label["context"],
                "technique": label["technique"],
                "sub_technique": label.get("sub_technique"),
                "tactic": label.get("tactic") or [],
                "tool": label.get("tool") or [],
                "tool_name": label.get("tool_name") or [],
            }
            for label in sorted(labels_by_report[report_id], key=lambda item: int(item["page_number"]))
        ]

        seen: set[tuple[Any, ...]] = set()
        ioc_candidates = []
        for ioc in sorted(iocs_by_report[report_id], key=lambda item: (int(item["page_number"]), str(item.get("table_id") or ""), str(item["normalized_value"]))):
            candidate = {
                "page_number": int(ioc["page_number"]),
                "source_type": ioc["source_type"],
                "table_id": ioc.get("table_id"),
                "row_index": ioc.get("row_index"),
                "column_name": ioc.get("column_name"),
                "ioc_type": ioc["ioc_type"],
                "value": ioc["normalized_value"],
            }
            key = tuple(candidate.values())
            if key not in seen:
                seen.add(key)
                ioc_candidates.append(candidate)

        sequence = {
            "report_id": report_id,
            "actor": report["actor"],
            "split": split,
            "pdf_relative_path": report["pdf_relative_path"],
            "page_count": report["page_count"],
            "prose_units": prose_units,
            "structured_units": structured_units,
            "ttp_labels": ttp_labels,
            "ioc_candidates": ioc_candidates,
        }
        output[split].append(sequence)

        if split == "test":
            gold_templates.append(
                {
                    "report_id": report_id,
                    "actor": report["actor"],
                    "pdf_relative_path": report["pdf_relative_path"],
                    "annotation_instructions": {
                        "accept_ioc_candidate": "Set accepted=true only if the value is a genuine CTI IoC in a table or explicit IoC list.",
                        "add_missing_ioc": "Add a record for every valid table/list IoC missed by the candidate extractor.",
                        "cross_source_relation": "Link a prose actor/malware/tool/TTP mention to a table/list IoC only where the report supports the relation.",
                    },
                    "ioc_candidates_for_review": [
                        {**candidate, "accepted": None, "corrected_type": None, "corrected_value": None}
                        for candidate in ioc_candidates
                        if candidate["source_type"] in {"table", "prose_or_list"}
                    ],
                    "missing_iocs": [],
                    "gold_cross_source_relations": [],
                }
            )

    for split, rows in output.items():
        write_jsonl(root / f"report_sequences_{split}.jsonl", rows)
    write_jsonl(root / "test_gold_annotation_templates.jsonl", gold_templates)

    summary = {
        split: {
            "reports": len(rows),
            "prose_units": sum(len(row["prose_units"]) for row in rows),
            "structured_units": sum(len(row["structured_units"]) for row in rows),
            "ttp_labels": sum(len(row["ttp_labels"]) for row in rows),
            "ioc_candidates": sum(len(row["ioc_candidates"]) for row in rows),
        }
        for split, rows in output.items()
    }
    summary["test_gold_templates"] = len(gold_templates)
    (root / "report_sequence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()