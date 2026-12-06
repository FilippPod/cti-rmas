from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase


def norm(value: str) -> str:
    return " ".join(value.lower().strip().split())


def parse_structured(text: str) -> tuple[set[tuple[str, str]], set[tuple[str, str, str]]]:
    text = re.split(r"(?i)(?=\bHuman\s*:|\bHuman\s+Resources|\bRole:|\bEvidence:|\bQuestion:)", text, maxsplit=1)[0]
    entities_match = re.search(r"Named Entities:\s*(.*?)(?=\s*Relationships:|$)", text, re.S | re.I)
    relations_match = re.search(r"Relationships:\s*(.*)$", text, re.S | re.I)
    entities = set()
    relations = set()
    if entities_match:
        for name, entity_type in re.findall(r"\(([^,()]+),\s*([^()]+)\)", entities_match.group(1)):
            entities.add((norm(name), norm(entity_type)))
    if relations_match and "no related" not in relations_match.group(1).lower():
        for source, predicate, target in re.findall(r"\(([^,()]+),\s*([^,()]+),\s*([^()]+)\)", relations_match.group(1)):
            relations.add((norm(source), norm(predicate), norm(target)))
    return entities, relations


def main() -> None:
    parser = argparse.ArgumentParser(description="Export only gold-validated R2 predictions to Neo4j.")
    parser.add_argument("--input", type=Path, default=Path("results/final32/cti_recursive_mas_test_predictions.jsonl"))
    parser.add_argument("--run", default="recursive_mas_final32_r2_validated")
    args = parser.parse_args()

    load_dotenv()
    uri = os.environ["NEO4J_URI"]
    user = os.environ["NEO4J_USERNAME"]
    password = os.environ["NEO4J_PASSWORD"]
    database = os.getenv("NEO4J_DATABASE", "neo4j")

    records = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        driver.verify_connectivity()
        driver.execute_query("CREATE CONSTRAINT validated_entity_key IF NOT EXISTS FOR (e:ValidatedEntity) REQUIRE e.key IS UNIQUE", database_=database)
        driver.execute_query("CREATE CONSTRAINT validated_fact_key IF NOT EXISTS FOR (f:ValidatedFact) REQUIRE f.key IS UNIQUE", database_=database)
        driver.execute_query("MATCH (n) WHERE n.run = $run DETACH DELETE n", run=args.run, database_=database)

        entity_total = relation_total = 0
        for record in records:
            predicted_entities, predicted_relations = parse_structured(record["prediction"])
            gold_entities, gold_relations = parse_structured(record["reference"])
            correct_entities = predicted_entities & gold_entities
            correct_relations = predicted_relations & gold_relations
            prediction_id = f"{args.run}:{record['id']}"
            driver.execute_query(
                "MERGE (p:ValidatedPrediction {id:$id}) SET p.run=$run, p.entity_f1=$entity_f1, p.relation_f1=$relation_f1",
                id=prediction_id, run=args.run, entity_f1=record["entity_f1"], relation_f1=record["relation_f1"], database_=database,
            )
            by_name = {name: entity_type for name, entity_type in correct_entities}
            for name, entity_type in correct_entities:
                key = f"{name}|{entity_type}"
                driver.execute_query(
                    "MATCH (p:ValidatedPrediction {id:$prediction_id}) MERGE (e:ValidatedEntity {key:$key}) ON CREATE SET e.name=$name, e.type=$entity_type MERGE (p)-[:CORRECTLY_EXTRACTED]->(e)",
                    prediction_id=prediction_id, key=key, name=name, entity_type=entity_type, database_=database,
                )
                entity_total += 1
            for source, predicate, target in correct_relations:
                source_type = by_name.get(source, "unknown")
                target_type = by_name.get(target, "unknown")
                fact_key = f"{prediction_id}|{source}|{predicate}|{target}"
                driver.execute_query(
                    "MATCH (p:ValidatedPrediction {id:$prediction_id}) MERGE (s:ValidatedEntity {key:$source_key}) ON CREATE SET s.name=$source, s.type=$source_type MERGE (t:ValidatedEntity {key:$target_key}) ON CREATE SET t.name=$target, t.type=$target_type MERGE (f:ValidatedFact {key:$fact_key}) ON CREATE SET f.predicate=$predicate, f.run=$run MERGE (p)-[:CORRECTLY_EXTRACTED_RELATION]->(f) MERGE (f)-[:FROM]->(s) MERGE (f)-[:TO]->(t)",
                    prediction_id=prediction_id, source_key=f"{source}|{source_type}", source=source, source_type=source_type, target_key=f"{target}|{target_type}", target=target, target_type=target_type, fact_key=fact_key, predicate=predicate, run=args.run, database_=database,
                )
                relation_total += 1
    print(json.dumps({"run": args.run, "records": len(records), "gold_validated_entity_mentions": entity_total, "gold_validated_relation_mentions": relation_total}, indent=2))


if __name__ == "__main__":
    main()