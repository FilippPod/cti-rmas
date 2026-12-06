from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

from scripts.evaluation_codes.evaluate_cti_recursive_mas import parse_output

CONSTRAINTS = (
    "CREATE CONSTRAINT cti_prediction_id IF NOT EXISTS FOR (p:CTIPrediction) REQUIRE p.id IS UNIQUE",
    "CREATE CONSTRAINT cti_entity_key IF NOT EXISTS FOR (e:CTIEntity) REQUIRE e.key IS UNIQUE",
)

UPSERT_PREDICTION = """
MERGE (p:CTIPrediction {id: $id})
SET p.run = $run,
    p.source_file = $source_file,
    p.reference = $reference,
    p.prediction = $prediction,
    p.teacher_forced_ce_loss = $teacher_forced_ce_loss,
    p.entity_precision = $entity_precision,
    p.entity_recall = $entity_recall,
    p.entity_f1 = $entity_f1,
    p.relation_precision = $relation_precision,
    p.relation_recall = $relation_recall,
    p.relation_f1 = $relation_f1,
    p.exact_match = $exact_match
"""

UPSERT_ENTITY = """
MATCH (p:CTIPrediction {id: $prediction_id})
MERGE (e:CTIEntity {key: $entity_key})
ON CREATE SET e.name = $name, e.type = $entity_type
MERGE (p)-[:EXTRACTED {run: $run}]->(e)
"""

UPSERT_RELATION = """
MATCH (p:CTIPrediction {id: $prediction_id})
MERGE (source:CTIEntity {key: $source_key})
ON CREATE SET source.name = $source_name, source.type = 'unknown'
MERGE (target:CTIEntity {key: $target_key})
ON CREATE SET target.name = $target_name, target.type = 'unknown'
MERGE (fact:CTIRelation {key: $relation_key})
ON CREATE SET fact.predicate = $predicate
MERGE (fact)-[:FROM]->(source)
MERGE (fact)-[:TO]->(target)
MERGE (p)-[:EXTRACTED_RELATION {run: $run}]->(fact)
"""


def normalize(value: str) -> str:
    return " ".join(value.lower().strip().split())


def entity_key(name: str, entity_type: str) -> str:
    return f"{normalize(name)}|{normalize(entity_type)}"


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export CTI RecursiveMAS R2 predictions to Neo4j.")
    parser.add_argument("--input", type=Path, default=Path("results/final32/cti_recursive_mas_test_predictions.jsonl"))
    parser.add_argument("--run", default="recursive_mas_final32_r2")
    parser.add_argument("--clear-run", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    uri = os.getenv("NEO4J_URI")
    database = os.getenv("NEO4J_DATABASE", "neo4j")
    username = os.getenv("NEO4J_USERNAME")
    password = os.getenv("NEO4J_PASSWORD")
    if not all((uri, username, password)):
        raise RuntimeError("Set NEO4J_URI, NEO4J_USERNAME, and NEO4J_PASSWORD in .env")
    if not args.input.is_file():
        raise FileNotFoundError(f"Predictions file not found: {args.input}")

    records = list(read_jsonl(args.input))
    with GraphDatabase.driver(uri, auth=(username, password)) as driver:
        driver.verify_connectivity()
        for query in CONSTRAINTS:
            driver.execute_query(query, database_=database)
        if args.clear_run:
            driver.execute_query("MATCH (p:CTIPrediction {run: $run}) DETACH DELETE p", run=args.run, database_=database)

        exported_entities = 0
        exported_relations = 0
        for record in records:
            prediction_id = f"{args.run}:{record['id']}"
            driver.execute_query(
                UPSERT_PREDICTION,
                id=prediction_id, run=args.run, source_file=record.get("source_file", "unknown"),
                reference=record["reference"], prediction=record["prediction"],
                teacher_forced_ce_loss=record["teacher_forced_ce_loss"],
                entity_precision=record["entity_precision"], entity_recall=record["entity_recall"], entity_f1=record["entity_f1"],
                relation_precision=record["relation_precision"], relation_recall=record["relation_recall"], relation_f1=record["relation_f1"],
                exact_match=record["exact_match"], database_=database,
            )

            entities, relations = parse_output(record["prediction"])
            parsed_entities: dict[str, tuple[str, str]] = {}
            for entity in entities:
                name, entity_type = entity.split("|", maxsplit=1)
                key = entity_key(name, entity_type)
                parsed_entities[normalize(name)] = (key, entity_type)
                driver.execute_query(UPSERT_ENTITY, prediction_id=prediction_id, run=args.run, entity_key=key, name=name, entity_type=entity_type, database_=database)
                exported_entities += 1

            for relation in relations:
                source_name, predicate, target_name = relation.split("|", maxsplit=2)
                source_key = parsed_entities.get(normalize(source_name), (entity_key(source_name, "unknown"), "unknown"))[0]
                target_key = parsed_entities.get(normalize(target_name), (entity_key(target_name, "unknown"), "unknown"))[0]
                relation_key = f"{prediction_id}|{normalize(source_name)}|{normalize(predicate)}|{normalize(target_name)}"
                driver.execute_query(
                    UPSERT_RELATION, prediction_id=prediction_id, run=args.run, relation_key=relation_key,
                    source_key=source_key, source_name=source_name, target_key=target_key, target_name=target_name,
                    predicate=predicate, database_=database,
                )
                exported_relations += 1

    print(json.dumps({"run": args.run, "predictions_processed": len(records), "parsed_entities_exported": exported_entities, "parsed_relations_exported": exported_relations, "database": database}, indent=2))


if __name__ == "__main__":
    main()