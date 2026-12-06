import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.recursive_link import InnerRecursiveLink, OuterRecursiveLink


device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

batch_size = 2
sequence_length = 12
agent_a_hidden_size = 896
agent_b_hidden_size = 1024

latent_a = torch.randn(
    batch_size,
    sequence_length,
    agent_a_hidden_size,
    device=device,
    dtype=dtype,
    requires_grad=True,
)

inner_link = InnerRecursiveLink(agent_a_hidden_size).to(device=device, dtype=dtype)
outer_link = OuterRecursiveLink(
    agent_a_hidden_size,
    agent_b_hidden_size,
).to(device=device, dtype=dtype)

latent_a_refined = inner_link(latent_a)
latent_b_condition = outer_link(latent_a_refined)

loss = latent_b_condition.float().square().mean()
loss.backward()

print(f"Device: {device}")
print(f"Input A: {tuple(latent_a.shape)}")
print(f"After inner link: {tuple(latent_a_refined.shape)}")
print(f"After outer link A->B: {tuple(latent_b_condition.shape)}")
print(f"Loss: {loss.item():.6f}")
print(f"Inner gradients: {inner_link.fc1.weight.grad is not None}")
print(f"Outer gradients: {outer_link.fc1.weight.grad is not None}")