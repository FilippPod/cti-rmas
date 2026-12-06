from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.evaluation_codes.evaluate_cti_recursive_mas import normalize_item, parse_output, prf
from src.dataset_utils import load_jsonl
from src.latent_agent import LatentAgent

SOLVER_PROMPT = (
    "Role: CTI Knowledge-Graph Solver. Produce the correct named-entity and relationship extraction "
    "from the following cyber-threat-intelligence evidence.\n\nEvidence:\n"
)


def solver_context(source_text: str) -> str:
    return SOLVER_PROMPT + source_text.strip()


def load_inner_link(agent: LatentAgent, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=agent.device, weights_only=False)
    if checkpoint["hidden_size"] != agent.hidden_size:
        raise ValueError("Inner-link checkpoint hidden size does not match the selected model")
    agent.inner_link.load_state_dict(checkpoint["inner_link_state_dict"])
    agent.inner_link.eval()
    for parameter in agent.inner_link.parameters():
        parameter.requires_grad = False


def latent_prefix(agent: LatentAgent, source_text: str, latent_steps: int):
    context = solver_context(source_text)
    latent_states = agent.generate_latent_thoughts(context, latent_steps)
    context_embeddings, attention_mask = agent.get_input_embeddings(context)
    latent_embeddings = agent.inner_link(latent_states.float()).to(agent.model_dtype)
    latent_attention = torch.ones(
        (attention_mask.shape[0], latent_embeddings.shape[1]),
        device=agent.device,
        dtype=attention_mask.dtype,
    )
    return (
        torch.cat([context_embeddings, latent_embeddings], dim=1),
        torch.cat([attention_mask, latent_attention], dim=1),
    )


@torch.no_grad()
def generate_prediction(agent: LatentAgent, source_text: str, latent_steps: int, max_new_tokens: int) -> str:
    prefix_embeddings, prefix_attention = latent_prefix(agent, source_text, latent_steps)
    tokenizer = agent.tokenizer
    generated_ids = agent.model.generate(
        inputs_embeds=prefix_embeddings,
        attention_mask=prefix_attention,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        use_cache=True,
    )
    return tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()


@torch.no_grad()
def teacher_forced_loss(agent: LatentAgent, source_text: str, target_text: str, latent_steps: int, max_target_tokens: int) -> float:
    prefix_embeddings, prefix_attention = latent_prefix(agent, source_text, latent_steps)
    target = agent.tokenize(target_text, max_length=max_target_tokens, add_special_tokens=False)
    target_ids = target["input_ids"]
    target_embeddings = agent.model.get_input_embeddings()(target_ids)
    full_embeddings = torch.cat([prefix_embeddings, target_embeddings], dim=1)
    full_attention = torch.cat(
        [prefix_attention, torch.ones_like(target_ids, dtype=prefix_attention.dtype)], dim=1
    )
    logits = agent.model(
        inputs_embeds=full_embeddings,
        attention_mask=full_attention,
        return_dict=True,
        use_cache=False,
    ).logits
    prefix_length = prefix_embeddings.shape[1]
    target_logits = logits[:, prefix_length - 1:prefix_length - 1 + target_ids.shape[1], :]
    return F.cross_entropy(target_logits.reshape(-1, target_logits.shape[-1]), target_ids.reshape(-1)).item()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the single-agent latent baseline using only the KG Solver inner link.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/llm_tikg_final32"))
    parser.add_argument("--models-dir", type=Path, default=Path("models/final32"))
    parser.add_argument("--output", type=Path, default=Path("results/final32/single_agent_test_predictions.jsonl"))
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--latent-steps", type=int, default=8)
    parser.add_argument("--max-target-tokens", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = torch.bfloat16 if device == "cuda" else torch.float32
    agent = LatentAgent(args.model_id, device, model_dtype)
    load_inner_link(agent, args.models_dir / "inner_link_kg_solver_best.pt")
    agent.model.eval()

    records = load_jsonl(args.data_dir / "test.jsonl")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ce_losses, entity_scores, relation_scores = [], [], []
    exact_matches = 0

    with args.output.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(records, start=1):
            prediction = generate_prediction(agent, record["x"], args.latent_steps, args.max_new_tokens)
            ce_loss = teacher_forced_loss(agent, record["x"], record["y"], args.latent_steps, args.max_target_tokens)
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
                "id": record["id"], "reference": record["y"], "prediction": prediction,
                "teacher_forced_ce_loss": ce_loss,
                "entity_precision": entity_score[0], "entity_recall": entity_score[1], "entity_f1": entity_score[2],
                "relation_precision": relation_score[0], "relation_recall": relation_score[1], "relation_f1": relation_score[2],
                "exact_match": exact_match,
            }, ensure_ascii=False) + "\n")
            if index % 10 == 0 or index == len(records):
                print(f"evaluated {index}/{len(records)}")

    def average(values, position):
        return sum(value[position] for value in values) / len(values)

    summary = {
        "examples": len(records), "model": args.model_id, "latent_steps": args.latent_steps,
        "max_target_tokens": args.max_target_tokens,
        "mean_teacher_forced_ce_loss": sum(ce_losses) / len(ce_losses),
        "exact_match": exact_matches / len(records),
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