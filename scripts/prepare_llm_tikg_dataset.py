from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any, Iterable
from ftfy import fix_text

TEXT_KEYS = ("instruction", "input", "output")
SUPPORTED_SUFFIXES = {".json", ".jsonl", ".ndjson", ".csv"}


def is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict)):
        return not value
    return False


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return fix_text(value).strip()

    return fix_text(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    ).strip()


def iter_json_values(path: Path) -> Iterable[Any]:
    """
    Obsługuje:
    - pojedynczy obiekt JSON,
    - listę JSON,
    - JSON Lines / NDJSON,
    - wiele kolejnych wartości JSON w jednym pliku.
    """
    content = path.read_text(encoding="utf-8-sig")
    decoder = json.JSONDecoder()
    position = 0
    content_length = len(content)

    while position < content_length:
        while position < content_length and content[position].isspace():
            position += 1

        if position >= content_length:
            break

        try:
            value, position = decoder.raw_decode(content, position)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON content in {path} near character "
                f"{position}: {exc}"
            ) from exc

        yield value


def iter_json_records(path: Path) -> Iterable[dict[str, Any]]:
    for payload in iter_json_values(path):
        if isinstance(payload, list):
            yield from (
                row
                for row in payload
                if isinstance(row, dict)
            )
            continue

        if not isinstance(payload, dict):
            continue

        for key in ("data", "records", "examples", "train"):
            if isinstance(payload.get(key), list):
                yield from (
                    row
                    for row in payload[key]
                    if isinstance(row, dict)
                )
                break
        else:
            yield payload


def iter_jsonl_records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path} at line {line_number}: {exc}") from exc
            if isinstance(row, dict):
                yield row


def iter_csv_records(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".json":
        return list(iter_json_records(path))
    if path.suffix in {".jsonl", ".ndjson"}:
        return list(iter_jsonl_records(path))
    if path.suffix == ".csv":
        return list(iter_csv_records(path))
    return []


def make_input(instruction: Any, model_input: Any) -> str:
    instruction_text = as_text(instruction) if not is_blank(instruction) else ""
    input_text = as_text(model_input) if not is_blank(model_input) else ""
    if instruction_text and input_text:
        return f"{instruction_text}\n\nAdditional input:\n{input_text}"
    return instruction_text or input_text


def normalize_record(row: dict[str, Any], source_file: str, source_index: int) -> dict[str, Any] | None:
    if not any(key in row for key in TEXT_KEYS):
        return None

    source_instruction = row.get("instruction")
    source_input = row.get("input")
    source_output = row.get("output")
    x = make_input(source_instruction, source_input)

    if not x or is_blank(source_output):
        return None

    y = as_text(source_output)
    content_hash = hashlib.sha256(f"{x}\n---\n{y}".encode("utf-8")).hexdigest()

    return {
        "id": f"llm-tikg-{content_hash[:16]}",
        "x": x,
        "y": y,
        "source_file": source_file,
        "source_index": source_index,
        "source_instruction": source_instruction,
        "source_input": source_input,
        "source_output": source_output,
    }


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def split_records(records: list[dict[str, Any]], seed: int, train_ratio: float, validation_ratio: float) -> dict[str, list[dict[str, Any]]]:
    if not 0 < train_ratio < 1 or not 0 < validation_ratio < 1 or train_ratio + validation_ratio >= 1:
        raise ValueError("train_ratio and validation_ratio must be in (0, 1), with sum below 1")

    shuffled = records.copy()
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)

    if total < 3:
        raise ValueError("At least 3 valid records are required for train/validation/test splits")

    train_end = max(1, int(total * train_ratio))
    validation_end = max(train_end + 1, int(total * (train_ratio + validation_ratio)))
    validation_end = min(validation_end, total - 1)

    return {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:validation_end],
        "test": shuffled[validation_end:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and prepare the LLM-TIKG dataset for RecursiveMAS inner-loop training.")
    parser.add_argument("--source-dir", type=Path, default=Path("data/external/LLM-TIKG-dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/llm_tikg"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.80)
    parser.add_argument("--validation-ratio", type=float, default=0.10)
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not source_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {source_dir}")

    source_files = sorted(
        path for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )

    if not source_files:
        raise FileNotFoundError(f"No JSON, JSONL, NDJSON, or CSV files found under: {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    valid_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []
    format_summary: list[dict[str, Any]] = []

    for path in source_files:
        relative_path = str(path.relative_to(source_dir))
        rows = read_records(path)
        matching_rows = 0

        for source_index, row in enumerate(rows):
            if any(key in row for key in TEXT_KEYS):
                matching_rows += 1
            normalized = normalize_record(row, relative_path, source_index)
            if normalized is None:
                rejected_records.append({
                    "source_file": relative_path,
                    "source_index": source_index,
                    "present_keys": sorted(row.keys()),
                    "reason": "missing instruction/input text, missing output, or unsupported record schema",
                })
            else:
                valid_records.append(normalized)

        format_summary.append({
            "file": relative_path,
            "suffix": path.suffix.lower(),
            "records_read": len(rows),
            "records_with_instruction_input_output_schema": matching_rows,
        })

    unique_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    duplicates = 0
    for record in valid_records:
        if record["id"] in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(record["id"])
        unique_records.append(record)

    splits = split_records(
        unique_records,
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
    )

    for split_name, split_data in splits.items():
        write_jsonl(output_dir / f"{split_name}.jsonl", split_data)

    write_jsonl(output_dir / "rejected_records.jsonl", rejected_records)

    manifest = {
        "dataset": "LLM-TIKG-dataset",
        "source_dir": str(source_dir),
        "seed": args.seed,
        "split_ratios": {
            "train": args.train_ratio,
            "validation": args.validation_ratio,
            "test": 1 - args.train_ratio - args.validation_ratio,
        },
        "input_target_contract": {
            "x": "instruction plus optional input; used as the CTI source text",
            "y": "output; used as the ground-truth target text for Emb(y) in the inner-loop cosine loss",
        },
        "files": format_summary,
        "validation": {
            "records_read": sum(item["records_read"] for item in format_summary),
            "schema_matching_records": sum(item["records_with_instruction_input_output_schema"] for item in format_summary),
            "valid_before_deduplication": len(valid_records),
            "duplicates_removed": duplicates,
            "rejected_records": len(rejected_records),
            "split_sizes": {name: len(data) for name, data in splits.items()},
        },
        "output_schema": {
            "id": "stable SHA-256-derived record identifier",
            "x": "model input",
            "y": "ground-truth output",
            "source_file": "path relative to source directory",
            "source_index": "row index in source file",
        },
    }

    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)

    print(json.dumps(manifest["validation"], ensure_ascii=False, indent=2))
    print(f"Prepared dataset written to: {output_dir}")


if __name__ == "__main__":
    main()