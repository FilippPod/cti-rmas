from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import pdfplumber
from tqdm import tqdm


URL_RE = re.compile(r"(?i)\b(?:hxxps?|https?|ftp)://[^\s<>'\"|\\]+")
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
IPV4_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
IPV6_RE = re.compile(r"(?<![\w:])(?:[0-9a-f]{1,4}:){2,7}[0-9a-f]{1,4}(?![\w:])", re.I)
MD5_RE = re.compile(r"(?i)(?<![a-f0-9])[a-f0-9]{32}(?![a-f0-9])")
SHA1_RE = re.compile(r"(?i)(?<![a-f0-9])[a-f0-9]{40}(?![a-f0-9])")
SHA256_RE = re.compile(r"(?i)(?<![a-f0-9])[a-f0-9]{64}(?![a-f0-9])")
CVE_RE = re.compile(r"(?i)\bCVE-\d{4}-\d{4,7}\b")
FILENAME_RE = re.compile(
    r"(?i)(?<![\w.-])[\w][\w .-]{0,100}\.(?:exe|dll|sys|bat|cmd|ps1|vbs|js|jar|scr|docx?|xlsx?|pptx?|pdf|zip|rar)(?![\w.-])"
)
DOMAIN_RE = re.compile(
    r"(?i)(?<![@\w.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}(?![\w.-])"
)

SKIP_DOMAIN_SUFFIXES = {
    ".dll", ".exe", ".sys", ".pdf", ".doc", ".docx", ".xlsx", ".pptx",
    ".zip", ".rar", ".jpg", ".jpeg", ".png", ".gif", ".html", ".js",
    ".css", ".xml", ".json", ".txt", ".csv", ".py", ".ps1", ".vbs",
}


def slugify(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    value = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return value or "unknown"


def normalize_ioc(value: str) -> str:
    value = value.strip().strip(".,;:)]}>\"'")
    value = re.sub(r"(?i)^hxxps://", "https://", value)
    value = re.sub(r"(?i)^hxxp://", "http://", value)
    value = value.replace("[.]", ".").replace("(.)", ".").replace("{.}", ".")
    value = value.replace("[://]", "://")
    return value.lower()


def valid_ipv4(value: str) -> bool:
    try:
        ipaddress.IPv4Address(value)
        return True
    except ipaddress.AddressValueError:
        return False


def ioc_matches(text: str) -> list[dict[str, str]]:
    text = text or ""
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(ioc_type: str, raw_value: str) -> None:
        normalized = normalize_ioc(raw_value)
        if not normalized:
            return
        key = (ioc_type, normalized)
        if key not in seen:
            seen.add(key)
            found.append(
                {
                    "ioc_type": ioc_type,
                    "raw_value": raw_value,
                    "normalized_value": normalized,
                }
            )

    for value in URL_RE.findall(text):
        add("url", value)

    for value in EMAIL_RE.findall(text):
        add("email", value)

    for value in IPV4_RE.findall(text):
        if valid_ipv4(value):
            add("ipv4", value)

    for value in IPV6_RE.findall(text):
        try:
            ipaddress.IPv6Address(value)
            add("ipv6", value)
        except ipaddress.AddressValueError:
            pass

    for value in SHA256_RE.findall(text):
        add("sha256", value)

    for value in SHA1_RE.findall(text):
        add("sha1", value)

    for value in MD5_RE.findall(text):
        add("md5", value)

    for value in CVE_RE.findall(text):
        add("cve", value)

    for value in FILENAME_RE.findall(text):
        add("filename", value)

    for value in DOMAIN_RE.findall(text):
        normalized = normalize_ioc(value)
        if not any(normalized.endswith(suffix) for suffix in SKIP_DOMAIN_SUFFIXES):
            add("domain", value)

    return found


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def split_text(text: str, max_chars: int = 1800, overlap: int = 250) -> list[str]:
    text = clean_text(text)
    if not text:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0

    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = max(
                text.rfind(". ", start, end),
                text.rfind("; ", start, end),
                text.rfind(" ", start, end),
            )
            if boundary > start + max_chars // 2:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_tables(page: pdfplumber.page.Page) -> list[list[list[str]]]:
    strategies = [
        {
            "vertical_strategy": "lines",
            "horizontal_strategy": "lines",
            "intersection_tolerance": 5,
        },
        {
            "vertical_strategy": "text",
            "horizontal_strategy": "text",
            "min_words_vertical": 2,
            "min_words_horizontal": 1,
        },
    ]

    tables: list[list[list[str]]] = []
    seen: set[str] = set()

    for settings in strategies:
        try:
            candidates = page.extract_tables(table_settings=settings) or []
        except Exception:
            continue

        for table in candidates:
            rows = [[clean_text(cell) for cell in row] for row in table if row]
            non_empty = sum(1 for row in rows for cell in row if cell)
            if len(rows) < 2 or non_empty < 4:
                continue

            signature = json.dumps(rows, ensure_ascii=False)
            if signature not in seen:
                seen.add(signature)
                tables.append(rows)

    return tables


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        default="data/external/CTI-HAL/reports",
        help="Path to source CTI-HAL PDF reports.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/processed/cti_hal",
        help="Directory for parser artifacts.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(input_dir.rglob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in: {input_dir.resolve()}")

    manifests: list[dict[str, Any]] = []
    pages: list[dict[str, Any]] = []
    prose_chunks: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    iocs: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for pdf_path in tqdm(pdf_files, desc="Parsing CTI-HAL PDFs"):
        actor = pdf_path.parent.name
        report_id = f"{slugify(actor)}__{slugify(pdf_path.stem)}"
        relative_path = str(pdf_path.relative_to(input_dir)).replace("\\", "/")

        report_table_count = 0
        report_ioc_count = 0
        report_page_count = 0

        try:
            with pdfplumber.open(pdf_path) as pdf:
                report_page_count = len(pdf.pages)

                for page_number, page in enumerate(pdf.pages, start=1):
                    page_text = clean_text(page.extract_text() or "")

                    pages.append(
                        {
                            "report_id": report_id,
                            "actor": actor,
                            "pdf_relative_path": relative_path,
                            "page_number": page_number,
                            "text": page_text,
                        }
                    )

                    for chunk_index, chunk_text in enumerate(split_text(page_text)):
                        prose_chunks.append(
                            {
                                "chunk_id": f"{report_id}__p{page_number}__c{chunk_index}",
                                "report_id": report_id,
                                "actor": actor,
                                "pdf_relative_path": relative_path,
                                "page_number": page_number,
                                "chunk_index": chunk_index,
                                "text": chunk_text,
                                "source_type": "prose",
                            }
                        )

                    for ioc in ioc_matches(page_text):
                        iocs.append(
                            {
                                "report_id": report_id,
                                "actor": actor,
                                "pdf_relative_path": relative_path,
                                "page_number": page_number,
                                "source_type": "prose_or_list",
                                "table_id": None,
                                "row_index": None,
                                "column_index": None,
                                "column_name": None,
                                **ioc,
                            }
                        )
                        report_ioc_count += 1

                    for table_index, rows in enumerate(extract_tables(page), start=1):
                        table_id = f"{report_id}__p{page_number}__t{table_index}"
                        header = rows[0] if rows else []
                        table_record = {
                            "table_id": table_id,
                            "report_id": report_id,
                            "actor": actor,
                            "pdf_relative_path": relative_path,
                            "page_number": page_number,
                            "table_index": table_index,
                            "header": header,
                            "rows": rows,
                        }
                        tables.append(table_record)
                        report_table_count += 1

                        for row_index, row in enumerate(rows):
                            for column_index, cell in enumerate(row):
                                if not cell:
                                    continue

                                column_name = (
                                    header[column_index]
                                    if row_index > 0 and column_index < len(header)
                                    else None
                                )

                                for ioc in ioc_matches(cell):
                                    iocs.append(
                                        {
                                            "report_id": report_id,
                                            "actor": actor,
                                            "pdf_relative_path": relative_path,
                                            "page_number": page_number,
                                            "source_type": "table",
                                            "table_id": table_id,
                                            "row_index": row_index,
                                            "column_index": column_index,
                                            "column_name": column_name,
                                            **ioc,
                                        }
                                    )
                                    report_ioc_count += 1

            manifests.append(
                {
                    "report_id": report_id,
                    "actor": actor,
                    "pdf_relative_path": relative_path,
                    "file_name": pdf_path.name,
                    "sha256": sha256_file(pdf_path),
                    "page_count": report_page_count,
                    "table_count": report_table_count,
                    "ioc_count": report_ioc_count,
                    "parse_status": "ok",
                }
            )

        except Exception as exc:
            failures.append(
                {
                    "pdf_relative_path": relative_path,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            manifests.append(
                {
                    "report_id": report_id,
                    "actor": actor,
                    "pdf_relative_path": relative_path,
                    "file_name": pdf_path.name,
                    "parse_status": "failed",
                }
            )

    write_jsonl(output_dir / "report_manifest.jsonl", manifests)
    write_jsonl(output_dir / "pages.jsonl", pages)
    write_jsonl(output_dir / "prose_chunks.jsonl", prose_chunks)
    write_jsonl(output_dir / "tables.jsonl", tables)
    write_jsonl(output_dir / "iocs.jsonl", iocs)
    write_jsonl(output_dir / "parser_failures.jsonl", failures)

    summary = {
        "input_pdf_count": len(pdf_files),
        "successfully_parsed_reports": sum(x["parse_status"] == "ok" for x in manifests),
        "failed_reports": len(failures),
        "pages": len(pages),
        "prose_chunks": len(prose_chunks),
        "tables": len(tables),
        "ioc_candidates": len(iocs),
    }

    with (output_dir / "parser_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()