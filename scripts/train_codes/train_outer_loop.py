from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch

from src.cti_recursive_mas import CTIRecursiveMAS
from src.dataset_utils import load_jsonl
from src.latent_agent import LatentAgent


CHECKPOINTS = {
    "prose_analyst": "inner_link_prose_analyst_best.pt",
    "evidence_critic": "inner_link_evidence_critic_best.pt",
    "kg_solver": "inner_link_kg_solver_best.pt",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_system(model_id: str, device: str, model_dtype: torch.dtype, models_dir: Path) -> CTIRecursiveMAS:
    prose_agent = LatentAgent(model_id=model_id, device=device, model_dtype=model_dtype)
    evidence_agent = LatentAgent(model_id=model_id, device=device, model_dtype=model_dtype)
    solver_agent = LatentAgent(model_id=model_id, device=device, model_dtype=model_dtype)

    system = CTIRecursiveMAS(prose_agent, evidence_agent, solver_agent)
    for role, agent in (
        ("prose_analyst", prose_agent),
        ("evidence_critic", evidence_agent),
        ("kg_solver", solver_agent),
    ):
        checkpoint_path = models_dir / CHECKPOINTS[role]
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Missing inner-loop checkpoint: {checkpoint_path}")
        checkpoint = system.load_inner_checkpoint(agent, checkpoint_path)
        print(
            f"Loaded {role}: epoch={checkpoint['epoch']} "
            f"validation_loss={checkpoint['validation_loss']:.6f}"
        )

    system.freeze_inner_links()
    return system


def mean_outer_loss(
    system: CTIRecursiveMAS,
    records: list[dict],
    latent_steps: int,
    recursion_rounds: int,
    max_target_tokens: int,
    limit: int | None,
) -> float:
    selected = records if limit is None else records[:limit]
    losses: list[float] = []

    for record in selected:
        with torch.no_grad():
            loss = system.outer_loss(
                source_text=record["x"],
                target_text=record["y"],
                latent_steps=latent_steps,
                recursion_rounds=recursion_rounds,
                max_target_tokens=max_target_tokens,
            )
        losses.append(loss.item())
    return sum(losses) / max(1, len(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train only the three OuterRecursiveLink modules of CTI RecursiveMAS.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/llm_tikg"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--latent-steps", type=int, default=8)
    parser.add_argument("--recursion-rounds", type=int, default=1)
    parser.add_argument("--max-target-tokens", type=int, default=16)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--validation-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_jsonl(args.data_dir / "train.jsonl")
    validation_records = load_jsonl(args.data_dir / "validation.jsonl")
    if args.train_limit is not None:
        train_records = train_records[:args.train_limit]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Device: {device}")
    print(f"Model: {args.model_id}")
    print(f"Train records: {len(train_records)}")
    print(f"Validation records: {len(validation_records)}")
    print(f"Latent steps: {args.latent_steps}")
    print(f"Recursion rounds: {args.recursion_rounds}")

    system = build_system(args.model_id, device, model_dtype, args.models_dir)
    optimizer = torch.optim.AdamW(system.outer_parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs * len(train_records))
    )

    best_validation_loss = math.inf
    checkpoint_path = args.output_dir / "outer_links_cti_recursive_mas_best.pt"

    for epoch in range(1, args.epochs + 1):
        system.train()
        system.freeze_inner_links()
        shuffled = train_records.copy()
        random.shuffle(shuffled)
        running_loss = 0.0

        for step, record in enumerate(shuffled, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = system.outer_loss(
                source_text=record["x"],
                target_text=record["y"],
                latent_steps=args.latent_steps,
                recursion_rounds=args.recursion_rounds,
                max_target_tokens=args.max_target_tokens,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(system.outer_parameters()), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

            if step % 10 == 0 or step == len(shuffled):
                print(
                    f"epoch {epoch:02d}/{args.epochs:02d} | "
                    f"step {step:04d}/{len(shuffled):04d} | "
                    f"mean outer CE loss {running_loss / step:.6f}"
                )

        system.eval()
        validation_loss = mean_outer_loss(
            system=system,
            records=validation_records,
            latent_steps=args.latent_steps,
            recursion_rounds=args.recursion_rounds,
            max_target_tokens=args.max_target_tokens,
            limit=args.validation_limit,
        )
        print(f"epoch {epoch:02d}/{args.epochs:02d} | validation outer CE loss {validation_loss:.6f}")

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "model_id": args.model_id,
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "latent_steps": args.latent_steps,
                    "recursion_rounds": args.recursion_rounds,
                    "max_target_tokens": args.max_target_tokens,
                    "outer_links_state_dict": system.outer_state_dict(),
                },
                checkpoint_path,
            )
            print(f"Saved best outer-loop checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()