from __future__ import annotations

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any


def normalize(value: str) -> str:
    value = value or ""
    value = value.lower()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def actor_from_annotation_path(path: Path, annotation_root: Path) -> str:
    relative = path.relative_to(annotation_root)
    return relative.parts[0]


def best_page_match(
    context: str,
    page_candidates: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, float, str]:
    target = normalize(context)
    if not target:
        return None, 0.0, "empty_context"

    best_page = None
    best_score = 0.0
    match_type = "none"

    for page in page_candidates:
        page_text = normalize(page.get("text", ""))
        if not page_text:
            continue

        if target in page_text:
            score = 1.0
            current_type = "exact_or_substring"
        else:
            score = SequenceMatcher(None, target, page_text).ratio()
            current_type = "fuzzy"

        if score > best_score:
            best_page = page
            best_score = score
            match_type = current_type

    return best_page, best_score, match_type


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations-dir", default="data/external/CTI-HAL/data")
    parser.add_argument("--pages-path", default="data/processed/cti_hal/pages.jsonl")
    parser.add_argument("--output-dir", default="data/processed/cti_hal")
    parser.add_argument("--minimum-fuzzy-score", type=float, default=0.20)
    args = parser.parse_args()

    annotation_dir = Path(args.annotations_dir)
    pages = read_jsonl(Path(args.pages_path))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pages_by_actor_and_number: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for page in pages:
        key = (page["actor"].lower(), int(page["page_number"]))
        pages_by_actor_and_number.setdefault(key, []).append(page)

    labels: list[dict[str, Any]] = []
    mapping_issues: list[dict[str, Any]] = []

    for json_path in sorted(annotation_dir.rglob("*.json")):
        actor = actor_from_annotation_path(json_path, annotation_dir)

        try:
            entries = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            mapping_issues.append(
                {"annotation_file": str(json_path), "error": f"invalid_json: {exc}"}
            )
            continue

        if not isinstance(entries, list):
            mapping_issues.append(
                {"annotation_file": str(json_path), "error": "root_is_not_list"}
            )
            continue

        annotator = None
        relative_parts = json_path.relative_to(annotation_dir).parts
        if len(relative_parts) >= 3:
            annotator = relative_parts[1]

        for entry_index, entry in enumerate(entries):
            metadata = entry.get("metadata") or {}
            context = entry.get("context") or ""
            page_number = metadata.get("page_number")
            technique = entry.get("technique")

            if not context or not page_number:
                continue

            candidates = pages_by_actor_and_number.get(
                (actor.lower(), int(page_number)),
                [],
            )

            matched_page, score, match_type = best_page_match(context, candidates)
            if matched_page is None or (
                match_type == "fuzzy" and score < args.minimum_fuzzy_score
            ):
                mapping_issues.append(
                    {
                        "annotation_file": str(json_path),
                        "entry_index": entry_index,
                        "actor": actor,
                        "page_number": page_number,
                        "context": context,
                        "error": "no_reliable_pdf_page_match",
                        "best_score": score,
                    }
                )
                continue

            labels.append(
                {
                    "label_id": (
                        f"{matched_page['report_id']}__p{page_number}"
                        f"__{json_path.stem}__{entry_index}"
                    ),
                    "report_id": matched_page["report_id"],
                    "actor": actor,
                    "page_number": int(page_number),
                    "context": context,
                    "technique": technique,
                    "tactic": metadata.get("tactic") or [],
                    "tactic_name": metadata.get("tactic_name") or [],
                    "sub_technique": metadata.get("sub_technique"),
                    "sub_technique_name": metadata.get("sub_technique_name"),
                    "tool": metadata.get("tool") or [],
                    "tool_name": metadata.get("tool_name") or [],
                    "annotation_id": metadata.get("id"),
                    "links": metadata.get("link") or [],
                    "source": metadata.get("source"),
                    "annotation_file": str(json_path),
                    "annotator": annotator,
                    "match_type": match_type,
                    "match_score": round(score, 4),
                }
            )

    write_jsonl(output_dir / "ttp_labels.jsonl", labels)
    write_jsonl(output_dir / "ttp_label_mapping_issues.jsonl", mapping_issues)

    summary = {
        "mapped_ttp_labels": len(labels),
        "mapping_issues": len(mapping_issues),
        "reports_with_labels": len({label["report_id"] for label in labels}),
        "labels_with_technique": sum(
            label["technique"] is not None for label in labels
        ),
    }

    with (output_dir / "ttp_label_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()