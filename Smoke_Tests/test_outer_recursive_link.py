import gc
import torch

from src.latent_agent import LatentAgent
from src.recursive_link import OuterRecursiveLink


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
model_dtype = torch.bfloat16 if device == "cuda" else torch.float32

prose_text = (
    "The malware used PowerShell to download payload.exe from "
    "evil-example.org and connected to 192.0.2.10."
)

table_context = (
    "Task: analyze IoC evidence received from another agent. "
    "Extract relationships between malware, files, domains and IP addresses."
)

latent_steps = 8

print(f"Device: {device}")

print("\nLoading Prose Specialist...")
prose_agent = LatentAgent(
    model_id=MODEL_ID,
    device=device,
    model_dtype=model_dtype,
)

with torch.no_grad():
    prose_latent_thoughts = prose_agent.generate_latent_thoughts(
        text=prose_text,
        latent_steps=latent_steps,
    )

source_hidden_size = prose_agent.hidden_size

print(
    "Prose latent thoughts:",
    tuple(prose_latent_thoughts.shape),
)

del prose_agent
gc.collect()

if device == "cuda":
    torch.cuda.empty_cache()

print("\nLoading Table Specialist...")
table_agent = LatentAgent(
    model_id=MODEL_ID,
    device=device,
    model_dtype=model_dtype,
)

outer_link = OuterRecursiveLink(
    source_hidden_size=source_hidden_size,
    target_hidden_size=table_agent.hidden_size,
).to(
    device=device,
    dtype=torch.float32,
)

received_embeddings = outer_link(prose_latent_thoughts.float())

table_latent_thoughts = table_agent.generate_latent_thoughts(
    text=table_context,
    latent_steps=latent_steps,
    transferred_embeddings=received_embeddings,
)

control_loss = table_latent_thoughts.float().square().mean()
control_loss.backward()

print(
    "Transferred embeddings:",
    tuple(received_embeddings.shape),
)

print(
    "Table latent thoughts:",
    tuple(table_latent_thoughts.shape),
)

print(
    "Outer-link gradients available:",
    outer_link.fc1.weight.grad is not None,
)

import os
os.makedirs("models", exist_ok=True)
torch.save(
    outer_link.state_dict(),
    "models/outer_link_prose_to_table_test.pt",
)

print("Saved: models/outer_link_prose_to_table_test.pt")