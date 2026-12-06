from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.dataset_utils import load_jsonl, role_conditioned_x
from src.latent_agent import LatentAgent

ROLES = ("prose_analyst", "evidence_critic", "kg_solver")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mean_inner_loss(
    agent: LatentAgent,
    records: list[dict],
    role: str,
    max_target_tokens: int,
    limit: int | None = None,
) -> float:
    agent.inner_link.eval()
    selected = records if limit is None else records[:limit]
    losses: list[float] = []

    with torch.no_grad():
        for record in selected:
            loss = agent.inner_loss(
                source_text=role_conditioned_x(record, role),
                target_text=record["y"],
                max_target_tokens=max_target_tokens,
            )
            losses.append(loss.item())

    return sum(losses) / max(len(losses), 1)


def train_role(
    role: str,
    train_records: list[dict],
    validation_records: list[dict],
    model_id: str,
    device: str,
    model_dtype: torch.dtype,
    epochs: int,
    learning_rate: float,
    max_target_tokens: int,
    validation_limit: int | None,
    output_dir: Path,
) -> None:
    print(f"\n{'=' * 72}\nTraining inner link: {role}\n{'=' * 72}")

    agent = LatentAgent(
        model_id=model_id,
        device=device,
        model_dtype=model_dtype,
    )

    optimizer = torch.optim.AdamW(
        agent.inner_link.parameters(),
        lr=learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs * len(train_records)),
    )

    checkpoint_path = output_dir / f"inner_link_{role}_best.pt"
    best_validation_loss = math.inf

    for epoch in range(1, epochs + 1):
        agent.inner_link.train()
        shuffled = train_records.copy()
        random.shuffle(shuffled)
        running_loss = 0.0

        for step, record in enumerate(shuffled, start=1):
            optimizer.zero_grad(set_to_none=True)

            loss = agent.inner_loss(
                source_text=role_conditioned_x(record, role),
                target_text=record["y"],
                max_target_tokens=max_target_tokens,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.inner_link.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()

            if step % 100 == 0 or step == len(shuffled):
                print(
                    f"{role} | epoch {epoch:02d}/{epochs:02d} | "
                    f"step {step:04d}/{len(shuffled):04d} | "
                    f"mean train loss {running_loss / step:.6f}"
                )

        validation_loss = mean_inner_loss(
            agent=agent,
            records=validation_records,
            role=role,
            max_target_tokens=max_target_tokens,
            limit=validation_limit,
        )

        print(
            f"{role} | epoch {epoch:02d}/{epochs:02d} | "
            f"validation cosine loss {validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "role": role,
                    "model_id": model_id,
                    "hidden_size": agent.hidden_size,
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "inner_link_state_dict": agent.inner_link.state_dict(),
                },
                checkpoint_path,
            )
            print(f"Saved best checkpoint: {checkpoint_path}")

    del agent
    if device == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Warm-start the three CTI RecursiveMAS InnerRecursiveLink modules.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/llm_tikg"))
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--max-source-tokens", type=int, default=384)
    parser.add_argument("--max-target-tokens", type=int, default=128)
    parser.add_argument("--validation-limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_jsonl(args.data_dir / "train.jsonl")
    validation_records = load_jsonl(args.data_dir / "validation.jsonl")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"Device: {device}")
    print(f"Model: {args.model_id}")
    print(f"Train records: {len(train_records)}")
    print(f"Validation records: {len(validation_records)}")

    for role in ROLES:
        train_role(
            role=role,
            train_records=train_records,
            validation_records=validation_records,
            model_id=args.model_id,
            device=device,
            model_dtype=model_dtype,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            max_target_tokens=args.max_target_tokens,
            validation_limit=args.validation_limit,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()