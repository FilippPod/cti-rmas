from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def cell(value: Any) -> str:
    return "" if value is None else " ".join(str(value).replace("|", "\\|").split())


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    width = max(len(header), max((len(row) for row in rows), default=0))
    header = (header + [f"column_{i}" for i in range(len(header), width)])[:width]
    normalized_rows = [(row + [""] * width)[:width] for row in rows]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines.extend("| " + " | ".join(row) + " |" for row in normalized_rows)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default="data/processed/cti_hal")
    parser.add_argument("--output", default="data/processed/cti_hal/normalized_tables.jsonl")
    args = parser.parse_args()
    root = Path(args.processed_dir)
    tables = read_jsonl(root / "tables.jsonl")
    iocs = read_jsonl(root / "iocs.jsonl")

    iocs_by_table: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ioc in iocs:
        if ioc.get("source_type") == "table" and ioc.get("table_id"):
            iocs_by_table[str(ioc["table_id"])].append(ioc)

    normalized = []
    for table in tables:
        table_id = table["table_id"]
        header = [cell(value) for value in table.get("header") or []]
        rows = [[cell(value) for value in row] for row in table.get("rows") or []]
        candidates = []
        seen = set()
        for ioc in iocs_by_table.get(table_id, []):
            item = {
                "ioc_type": ioc["ioc_type"],
                "normalized_value": ioc["normalized_value"],
                "raw_value": ioc["raw_value"],
                "row_index": ioc.get("row_index"),
                "column_index": ioc.get("column_index"),
                "column_name": ioc.get("column_name"),
            }
            key = tuple(item.items())
            if key not in seen:
                seen.add(key)
                candidates.append(item)
        normalized.append({
            "table_id": table_id,
            "report_id": table["report_id"],
            "actor": table["actor"],
            "pdf_relative_path": table["pdf_relative_path"],
            "page_number": int(table["page_number"]),
            "table_index": int(table["table_index"]),
            "header": header,
            "rows": rows,
            "markdown": markdown_table(header, rows),
            "ioc_candidates": candidates,
        })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(output, normalized)
    summary = {
        "tables": len(normalized),
        "tables_with_ioc_candidates": sum(bool(row["ioc_candidates"]) for row in normalized),
        "table_ioc_candidates": sum(len(row["ioc_candidates"]) for row in normalized),
    }
    output.with_name("table_normalization_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()