from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROLE_PROMPTS = {
    "prose_analyst": (
        "Role: CTI Prose Analyst. Extract evidence-supported named entities and relationships "
        "from the following cyber-threat-intelligence report.\n\nReport:\n"
    ),
    "evidence_critic": (
        "Role: CTI Evidence Critic. Validate named entities and relationships against the supplied "
        "cyber-threat-intelligence evidence. Preserve only evidence-supported facts.\n\nEvidence:\n"
    ),
    "kg_solver": (
        "Role: CTI Knowledge-Graph Solver. Produce the correct named-entity and relationship extraction "
        "from the following cyber-threat-intelligence evidence.\n\nEvidence:\n"
    ),
}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record.get("x"), str) or not isinstance(record.get("y"), str):
                raise ValueError(f"Invalid x/y record in {path} at line {line_number}")
            records.append(record)
    return records


def role_conditioned_x(record: dict[str, Any], role: str) -> str:
    try:
        return ROLE_PROMPTS[role] + record["x"]
    except KeyError as exc:
        raise ValueError(f"Unknown role: {role}. Expected one of {sorted(ROLE_PROMPTS)}") from exc