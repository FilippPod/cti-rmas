from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cti_recursive_mas import CTIRecursiveMAS
from src.latent_agent import LatentAgent


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def clip(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"


def checkpoint_state(path: Path, preferred_key: str | None = None) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if preferred_key and isinstance(payload, dict) and preferred_key in payload:
        return payload[preferred_key]
    if isinstance(payload, dict) and "inner_link_state_dict" in payload:
        return payload["inner_link_state_dict"]
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    if isinstance(payload, dict) and all(isinstance(value, torch.Tensor) for value in payload.values()):
        return payload
    raise ValueError(f"Unsupported checkpoint schema: {path}")


def load_outer(model: CTIRecursiveMAS, path: Path) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = (
    payload.get(
        "outer_links_state_dict",
        payload.get("outer_state_dict", payload),
    )
    if isinstance(payload, dict)
    else payload
)
    names = ("outer_1_2", "outer_2_3", "outer_3_1")
    modules = (model.outer_1_2, model.outer_2_3, model.outer_3_1)
    for name, module in zip(names, modules):
        candidate = state.get(name) if isinstance(state, dict) else None
        if candidate is None and isinstance(payload, dict):
            candidate = payload.get(f"{name}_state_dict")
        if candidate is None:
            raise KeyError(f"Outer checkpoint lacks {name}. Available keys: {list(state)[:10]}")
        module.load_state_dict(candidate)


def generate(agent: LatentAgent, prompt: str, latents: torch.Tensor, max_new_tokens: int) -> str:
    context, attention = agent.get_input_embeddings(prompt, max_length=512)
    latent_embeddings = agent.inner_link(latents.float()).to(agent.model_dtype)
    latent_attention = torch.ones((attention.shape[0], latent_embeddings.shape[1]), device=agent.device, dtype=attention.dtype)
    output = agent.model.generate(
        inputs_embeds=torch.cat([context, latent_embeddings], dim=1),
        attention_mask=torch.cat([attention, latent_attention], dim=1),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=agent.tokenizer.eos_token_id,
        eos_token_id=agent.tokenizer.eos_token_id,
    )
    return agent.tokenizer.decode(output[0], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default="data/processed/cti_hal")
    parser.add_argument("--output-dir", default="artifacts/table_aware_poc")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--models-dir", default="models/final32")
    parser.add_argument("--reports", type=int, default=3)
    parser.add_argument("--latent-steps", type=int, default=4)
    parser.add_argument("--max-prose-chars", type=int, default=3000)
    parser.add_argument("--max-table-chars", type=int, default=3000)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("The proof of concept requires CUDA.")
    root, output = Path(args.processed_dir), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables = read_jsonl(root / "normalized_tables.jsonl")
    sequences = {row["report_id"]: row for row in read_jsonl(root / "report_sequences_test.jsonl")}
    by_report: dict[str, list[dict[str, Any]]] = {}
    for table in tables:
        if table["report_id"] in sequences and table["ioc_candidates"]:
            by_report.setdefault(table["report_id"], []).append(table)
    selected_ids = sorted(by_report, key=lambda report_id: (len(by_report[report_id]), sequences[report_id]["page_count"]), reverse=True)[:args.reports]
    selected = [{"report_id": report_id, "actor": sequences[report_id]["actor"], "tables_with_iocs": len(by_report[report_id]), "pages": sequences[report_id]["page_count"]} for report_id in selected_ids]
    (output / "selected_reports.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

    device, dtype = "cuda", torch.float16
    a1 = LatentAgent(args.model_id, device, dtype)
    a2 = LatentAgent(args.model_id, device, dtype)
    a3 = LatentAgent(args.model_id, device, dtype)
    model = CTIRecursiveMAS(a1, a2, a3).to(device)
    models_dir = Path(args.models_dir)
    a1.inner_link.load_state_dict(checkpoint_state(models_dir / "inner_link_prose_analyst_best.pt"))
    a2.inner_link.load_state_dict(checkpoint_state(models_dir / "inner_link_evidence_critic_best.pt"))
    a3.inner_link.load_state_dict(checkpoint_state(models_dir / "inner_link_kg_solver_best.pt"))
    load_outer(model, models_dir / "outer_links_cti_recursive_mas_best.pt")
    model.eval()

    normalized_selected, a1_rows, a2_rows, a3_rows, traces = [], [], [], [], []
    with torch.no_grad():
        for report_id in selected_ids:
            sequence = sequences[report_id]
            prose = clip("\n\n".join(unit["text"] for unit in sequence["prose_units"]), args.max_prose_chars)
            report_tables = sorted(by_report[report_id], key=lambda item: (item["page_number"], item["table_index"]))
            table_text = clip("\n\n".join(f"TABLE {item['table_id']} | page={item['page_number']}\n{item['markdown']}" for item in report_tables), args.max_table_chars)
            normalized_selected.extend(report_tables)
            a1_prompt = "Role: CTI Prose Specialist. Identify actor, malware, tool and ATT&CK evidence from the report prose. Return concise JSON.\n\nPROSE:\n" + prose
            a1_latents = a1.generate_latent_thoughts(a1_prompt, args.latent_steps)
            a1_text = generate(a1, a1_prompt, a1_latents, args.max_new_tokens)
            a1_to_a2 = model.outer_1_2(a1_latents.float())
            a2_prompt = "Role: CTI Table/IoC Specialist. Read the structured CTI evidence. Extract only IoC type, normalized value, page, table, row and column. Return concise JSON.\n\nTABLES:\n" + table_text
            a2_latents = a2.generate_latent_thoughts(a2_prompt, args.latent_steps, a1_to_a2)
            a2_text = generate(a2, a2_prompt, a2_latents, args.max_new_tokens)
            a2_to_a3 = model.outer_2_3(a2_latents.float())
            fusion_prompt = "Role: CTI KG Fusion Specialist. Combine prose and table evidence. State only supported links between actor, malware, tools, TTPs and IoCs. Return concise JSON.\n\nPROSE:\n" + prose + "\n\nTABLES:\n" + table_text
            a3_latents = a3.generate_latent_thoughts(fusion_prompt, args.latent_steps, a2_to_a3)
            a3_text = generate(a3, fusion_prompt, a3_latents, args.max_new_tokens)
            feedback = model.outer_3_1(a3_latents.float())
            common = {"report_id": report_id, "actor": sequence["actor"]}
            a1_rows.append({**common, "input_prose_chars": len(prose), "output": a1_text})
            a2_rows.append({**common, "input_table_chars": len(table_text), "tables": len(report_tables), "output": a2_text})
            a3_rows.append({**common, "output": a3_text})
            traces.append({**common, "a1_latent_shape": list(a1_latents.shape), "a1_to_a2_shape": list(a1_to_a2.shape), "a2_latent_shape": list(a2_latents.shape), "a2_to_a3_shape": list(a2_to_a3.shape), "a3_latent_shape": list(a3_latents.shape), "a3_to_a1_shape": list(feedback.shape)})

    write_jsonl(output / "normalized_tables.jsonl", normalized_selected)
    write_jsonl(output / "a1_prose_outputs.jsonl", a1_rows)
    write_jsonl(output / "a2_table_ioc_outputs.jsonl", a2_rows)
    write_jsonl(output / "a3_fusion_outputs.jsonl", a3_rows)
    write_jsonl(output / "latent_transfer_trace.jsonl", traces)
    print(json.dumps({"selected_reports": len(selected_ids), "normalized_tables": len(normalized_selected), "artifacts": str(output)}, indent=2))


if __name__ == "__main__":
    main()