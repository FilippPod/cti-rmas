import torch

from src.latent_agent import LatentAgent


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
model_dtype = torch.bfloat16 if device == "cuda" else torch.float32

agent = LatentAgent(
    model_id=MODEL_ID,
    device=device,
    model_dtype=model_dtype,
)

source_text = (
    "The malware downloaded payload.exe from evil-example.org "
    "and connected to the IP address 192.0.2.10."
)

target_text = (
    '{"entities":["payload.exe","evil-example.org","192.0.2.10"],'
    '"relations":["malware-downloads-payload.exe",'
    '"payload.exe-connects_to-evil-example.org"]}'
)

optimizer = torch.optim.AdamW(
    agent.inner_link.parameters(),
    lr=5e-4,
)

print(f"Device: {device}")
print(f"Hidden size: {agent.hidden_size}")

for step in range(1, 11):
    optimizer.zero_grad()

    loss = agent.inner_loss(
        source_text=source_text,
        target_text=target_text,
        max_target_tokens=8,
    )

    loss.backward()
    optimizer.step()

    print(f"Step {step:02d} | Inner cosine loss: {loss.item():.6f}")

import os
os.makedirs("models", exist_ok=True)
torch.save(
    agent.inner_link.state_dict(),
    "models/inner_link_qwen_cti_warmstart.pt",
)

print("Saved: models/inner_link_qwen_cti_warmstart.pt")