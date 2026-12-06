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

cti_text = (
    "The malware used the IP address 192.0.2.10 and downloaded "
    "payload.exe from evil-example.org. The hash of payload.exe is "
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef."
)

latent_steps = 8

print(f"Device: {device}")
print(f"Agent hidden size: {agent.hidden_size}")
print(f"Latent steps: {latent_steps}")

latent_thoughts = agent.generate_latent_thoughts(
    text=cti_text,
    latent_steps=latent_steps,
)

loss = latent_thoughts.float().square().mean()
loss.backward()

print(f"Latent thoughts shape: {tuple(latent_thoughts.shape)}")
print(f"Latent dtype: {latent_thoughts.dtype}")
print(f"Latent device: {latent_thoughts.device}")
print(f"Control loss: {loss.item():.6f}")
print(
    "Inner-link gradients available:",
    agent.inner_link.fc1.weight.grad is not None,
)