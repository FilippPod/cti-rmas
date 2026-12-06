from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch

from scripts.train_codes.train_outer_loop import build_system
from src.dataset_utils import load_jsonl


def normalize_item(value: str) -> str:
    return " ".join(value.strip().lower().split())


def parse_output(text: str) -> tuple[set[str], set[str]]:
    entity_match = re.search(r"Named Entities:\s*(.*?)(?:\nRelationships:|$)", text, flags=re.S | re.I)
    relation_match = re.search(r"Relationships:\s*(.*)$", text, flags=re.S | re.I)

    entities: set[str] = set()
    relations: set[str] = set()

    if entity_match:
        entities = {
            normalize_item(f"{name}|{kind}")
            for name, kind in re.findall(r"\(([^,()]+),\s*([^()]+)\)", entity_match.group(1))
        }
    if relation_match:
        relation_text = relation_match.group(1)
        if "no related entities and relations" not in relation_text.lower():
            relations = {
                normalize_item("|".join(parts))
                for parts in re.findall(r"\(([^,()]+),\s*([^,()]+),\s*([^()]+)\)", relation_text)
            }
    return entities, relations


def prf(predicted: set[str], expected: set[str]) -> tuple[float, float, float]:
    if not predicted and not expected:
        return 1.0, 1.0, 1.0
    if not predicted:
        return 0.0, 0.0, 0.0
    overlap = len(predicted & expected)
    precision = overlap / len(predicted)
    recall = overlap / len(expected) if expected else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return precision, recall, f1


@torch.no_grad()
def generate_prediction(system, source_text: str, latent_steps: int, recursion_rounds: int, max_new_tokens: int) -> str:
    states = system.forward_latent(source_text, latent_steps, recursion_rounds)
    context_embeddings, context_attention = system.solver_agent.get_input_embeddings(
        system._solver_context(source_text)
    )
    latent_embeddings = system.solver_agent.inner_link(states["solver_latents"].float())
    latent_embeddings = latent_embeddings.to(system.solver_agent.model_dtype)
    latent_attention = torch.ones(
        (context_attention.shape[0], latent_embeddings.shape[1]),
        device=system.solver_agent.device,
        dtype=context_attention.dtype,
    )
    prefix_embeddings = torch.cat([context_embeddings, latent_embeddings], dim=1)
    prefix_attention = torch.cat([context_attention, latent_attention], dim=1)

    tokenizer = system.solver_agent.tokenizer
    generated_ids = system.solver_agent.model.generate(
        inputs_embeds=prefix_embeddings,
        attention_mask=prefix_attention,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        use_cache=True,
    )
    return tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the frozen CTI RecursiveMAS checkpoint on the untouched test split.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/llm_tikg"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/outer_links_cti_recursive_mas_best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/cti_recursive_mas_test_predictions.jsonl"))
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--latent-steps", type=int, default=None)
    parser.add_argument("--recursion-rounds", type=int, default=None)
    parser.add_argument("--max-target-tokens", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Outer-loop checkpoint not found: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    latent_steps = args.latent_steps or checkpoint["latent_steps"]
    recursion_rounds = args.recursion_rounds or checkpoint["recursion_rounds"]
    max_target_tokens = args.max_target_tokens or checkpoint["max_target_tokens"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    system = build_system(args.model_id, device, model_dtype, args.models_dir)
    system.outer_1_2.load_state_dict(checkpoint["outer_links_state_dict"]["outer_1_2"])
    system.outer_2_3.load_state_dict(checkpoint["outer_links_state_dict"]["outer_2_3"])
    system.outer_3_1.load_state_dict(checkpoint["outer_links_state_dict"]["outer_3_1"])
    system.freeze_inner_links()
    system.eval()

    records = load_jsonl(args.data_dir / "test.jsonl")
    if args.limit is not None:
        records = records[:args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    ce_losses: list[float] = []
    entity_scores: list[tuple[float, float, float]] = []
    relation_scores: list[tuple[float, float, float]] = []
    exact_matches = 0

    with args.output.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(records, start=1):
            ce_loss = system.outer_loss(
                source_text=record["x"],
                target_text=record["y"],
                latent_steps=latent_steps,
                recursion_rounds=recursion_rounds,
                max_target_tokens=max_target_tokens,
            ).item()
            prediction = generate_prediction(
                system, record["x"], latent_steps, recursion_rounds, args.max_new_tokens
            )
            predicted_entities, predicted_relations = parse_output(prediction)
            expected_entities, expected_relations = parse_output(record["y"])
            entity_score = prf(predicted_entities, expected_entities)
            relation_score = prf(predicted_relations, expected_relations)
            exact_match = normalize_item(prediction) == normalize_item(record["y"])

            ce_losses.append(ce_loss)
            entity_scores.append(entity_score)
            relation_scores.append(relation_score)
            exact_matches += int(exact_match)

            handle.write(json.dumps({
                "id": record["id"],
                "source_file": record["source_file"],
                "reference": record["y"],
                "prediction": prediction,
                "teacher_forced_ce_loss": ce_loss,
                "entity_precision": entity_score[0],
                "entity_recall": entity_score[1],
                "entity_f1": entity_score[2],
                "relation_precision": relation_score[0],
                "relation_recall": relation_score[1],
                "relation_f1": relation_score[2],
                "exact_match": exact_match,
            }, ensure_ascii=False) + "\n")

            if index % 10 == 0 or index == len(records):
                print(f"evaluated {index}/{len(records)}")

    def average(scores, position):
        return sum(score[position] for score in scores) / max(1, len(scores))

    summary = {
        "examples": len(records),
        "checkpoint": str(args.checkpoint),
        "latent_steps": latent_steps,
        "recursion_rounds": recursion_rounds,
        "max_target_tokens": max_target_tokens,
        "mean_teacher_forced_ce_loss": sum(ce_losses) / max(1, len(ce_losses)),
        "exact_match": exact_matches / max(1, len(records)),
        "entity_macro_precision": average(entity_scores, 0),
        "entity_macro_recall": average(entity_scores, 1),
        "entity_macro_f1": average(entity_scores, 2),
        "relation_macro_precision": average(relation_scores, 0),
        "relation_macro_recall": average(relation_scores, 1),
        "relation_macro_f1": average(relation_scores, 2),
        "predictions": str(args.output),
    }
    summary_path = args.output.with_name(args.output.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()