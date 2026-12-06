from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def node_id(kind: str, value: str) -> str:
    return f"{kind}:{value}".replace("\n", " ")


def add_node(nodes: dict[str, dict[str, str]], identifier: str, label: str, name: str, **properties: Any) -> None:
    nodes[identifier] = {
        "id:ID": identifier,
        ":LABEL": label,
        "name": str(name),
        **{key: "" if value is None else str(value) for key, value in properties.items()},
    }


def add_edge(edges: list[dict[str, str]], source: str, target: str, relation: str, **properties: Any) -> None:
    edges.append({
        ":START_ID": source,
        ":END_ID": target,
        ":TYPE": relation,
        **{key: "" if value is None else str(value) for key, value in properties.items()},
    })


def write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poc-dir", default="artifacts/table_aware_poc")
    parser.add_argument("--processed-dir", default="data/processed/cti_hal")
    parser.add_argument("--output-dir", default="artifacts/table_aware_poc/neo4j_export")
    args = parser.parse_args()

    poc_dir, processed_dir, output_dir = Path(args.poc_dir), Path(args.processed_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected = json.loads((poc_dir / "selected_reports.json").read_text(encoding="utf-8"))
    selected_ids = {item["report_id"] for item in selected}
    tables = read_jsonl(poc_dir / "normalized_tables.jsonl")
    sequences = {row["report_id"]: row for row in read_jsonl(processed_dir / "report_sequences_test.jsonl")}
    a1 = {row["report_id"]: row for row in read_jsonl(poc_dir / "a1_prose_outputs.jsonl")}
    a2 = {row["report_id"]: row for row in read_jsonl(poc_dir / "a2_table_ioc_outputs.jsonl")}
    a3 = {row["report_id"]: row for row in read_jsonl(poc_dir / "a3_fusion_outputs.jsonl")}

    nodes: dict[str, dict[str, str]] = {}
    edges: list[dict[str, str]] = []
    for report_id in sorted(selected_ids):
        sequence = sequences[report_id]
        report_node = node_id("Report", report_id)
        actor_node = node_id("Actor", sequence["actor"])
        run_node = node_id("AnalysisRun", report_id)
        add_node(nodes, report_node, "Report", report_id, pdf_relative_path=sequence["pdf_relative_path"], page_count=sequence["page_count"])
        add_node(nodes, actor_node, "ThreatActor", sequence["actor"])
        add_node(nodes, run_node, "RecursiveMASRun", f"Table-aware RecursiveMAS: {report_id}", a1_output=a1.get(report_id, {}).get("output", ""), a2_output=a2.get(report_id, {}).get("output", ""), a3_output=a3.get(report_id, {}).get("output", ""))
        add_edge(edges, report_node, actor_node, "ATTRIBUTED_TO", source_type="prose", page="")
        add_edge(edges, run_node, report_node, "ANALYSES", source_type="recursive_mas", page="")

        seen_ttp = set()
        for label in sequence.get("ttp_labels", []):
            technique = label.get("technique")
            if not technique:
                continue
            key = (technique, label["page_number"])
            if key in seen_ttp:
                continue
            seen_ttp.add(key)
            technique_node = node_id("Technique", technique)
            add_node(nodes, technique_node, "AttackTechnique", technique)
            add_edge(edges, report_node, technique_node, "MENTIONS_TECHNIQUE", source_type="prose", page=label["page_number"], table_id="", row="", column="")

    seen_iocs = set()
    for table in tables:
        report_id = table["report_id"]
        if report_id not in selected_ids:
            continue
        report_node = node_id("Report", report_id)
        table_node = node_id("Table", table["table_id"])
        add_node(nodes, table_node, "CTITable", table["table_id"], report_id=report_id, page_number=table["page_number"], table_index=table["table_index"], markdown=table["markdown"])
        add_edge(edges, report_node, table_node, "CONTAINS_TABLE", source_type="table", page=table["page_number"], table_id=table["table_id"], row="", column="")
        for ioc in table.get("ioc_candidates", []):
            value = ioc["normalized_value"]
            ioc_type = ioc["ioc_type"]
            ioc_node = node_id(ioc_type.upper(), value)
            add_node(nodes, ioc_node, "IoC", value, ioc_type=ioc_type)
            key = (table["table_id"], ioc_type, value, ioc.get("row_index"), ioc.get("column_name"))
            if key in seen_iocs:
                continue
            seen_iocs.add(key)
            add_edge(edges, table_node, ioc_node, "CONTAINS_IOC", source_type="table", page=table["page_number"], table_id=table["table_id"], row=ioc.get("row_index"), column=ioc.get("column_name"))

    node_columns = ["id:ID", ":LABEL", "name", "pdf_relative_path", "page_count", "report_id", "page_number", "table_index", "markdown", "ioc_type", "a1_output", "a2_output", "a3_output"]
    edge_columns = [":START_ID", ":END_ID", ":TYPE", "source_type", "page", "table_id", "row", "column"]
    write_csv(output_dir / "nodes.csv", list(nodes.values()), node_columns)
    write_csv(output_dir / "relationships.csv", edges, edge_columns)

    cypher = """// Copy nodes.csv and relationships.csv into Neo4j's import directory.
// This proof-of-concept graph preserves evidence provenance; it does not assert unsupported semantic IoC relations.
LOAD CSV WITH HEADERS FROM 'file:///nodes.csv' AS row
MERGE (n:CTIEntity {id: row.`id:ID`})
SET n.name = row.name, n.kind = row.`:LABEL`, n.pdf_relative_path = row.pdf_relative_path,
    n.page_count = row.page_count, n.report_id = row.report_id, n.page_number = row.page_number,
    n.table_index = row.table_index, n.markdown = row.markdown, n.ioc_type = row.ioc_type,
    n.a1_output = row.a1_output, n.a2_output = row.a2_output, n.a3_output = row.a3_output;

LOAD CSV WITH HEADERS FROM 'file:///relationships.csv' AS row
MATCH (a:CTIEntity {id: row.`:START_ID`}), (b:CTIEntity {id: row.`:END_ID`})
MERGE (a)-[r:CTI_RELATION {relation_type: row.`:TYPE`, page: row.page, table_id: row.table_id, row: row.row, column: row.column}]->(b)
SET r.source_type = row.source_type;
"""
    (output_dir / "import_neo4j.cypher").write_text(cypher, encoding="utf-8")
    summary = {"reports": len(selected_ids), "nodes": len(nodes), "relationships": len(edges), "table_ioc_edges": sum(edge[":TYPE"] == "CONTAINS_IOC" for edge in edges), "output_dir": str(output_dir)}
    (output_dir / "export_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()