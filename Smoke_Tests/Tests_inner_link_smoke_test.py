import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.recursive_link import InnerRecursiveLink


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
model_dtype = torch.bfloat16 if device == "cuda" else torch.float32

print(f"Device: {device}")
print(f"Loading: {MODEL_ID}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype=model_dtype,
).to(device)

model.eval()
model.config.use_cache = False

for parameter in model.parameters():
    parameter.requires_grad = False

text = (
    "The malware used the IP address 192.0.2.10 and downloaded "
    "payload.exe from evil-example.org."
)

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=256,
).to(device)

with torch.no_grad():
    outputs = model(
        **inputs,
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )

    latent_thoughts = outputs.hidden_states[-1].detach().float()

    target_embeddings = model.get_input_embeddings()(
        inputs["input_ids"]
    ).detach().float()

hidden_size = model.config.hidden_size
inner_link = InnerRecursiveLink(hidden_size).to(device=device, dtype=torch.float32)

optimizer = torch.optim.AdamW(
    inner_link.parameters(),
    lr=5e-4,
)

print(f"Latent thoughts shape: {tuple(latent_thoughts.shape)}")
print(f"Target embeddings shape: {tuple(target_embeddings.shape)}")
print(f"Hidden size: {hidden_size}")

for step in range(1, 11):
    optimizer.zero_grad()

    predicted_embeddings = inner_link(latent_thoughts)

    loss = 1 - F.cosine_similarity(
        predicted_embeddings,
        target_embeddings,
        dim=-1,
    ).mean()

    loss.backward()
    optimizer.step()

    print(f"Step {step:02d} | Inner loss: {loss.item():.6f}")

print(
    "Inner-link gradients available:",
    inner_link.fc1.weight.grad is not None,
)

import os
os.makedirs("models", exist_ok=True)
torch.save(
    inner_link.state_dict(),
    "models/inner_link_qwen_0_5b_test.pt",
)

print("Saved: models/inner_link_qwen_0_5b_test.pt")