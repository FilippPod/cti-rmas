import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

print(f"Device: {device}")
print(f"Loading tokenizer: {MODEL_ID}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
).to(device)

model.eval()

text = (
    "The malware used the IP address 192.0.2.10 and downloaded "
    "a file named payload.exe from evil-example.org."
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

last_hidden_states = outputs.hidden_states[-1]

print(f"Input IDs shape: {tuple(inputs['input_ids'].shape)}")
print(f"Last hidden states shape: {tuple(last_hidden_states.shape)}")
print(f"Model hidden size: {model.config.hidden_size}")
print(f"Tensor dtype: {last_hidden_states.dtype}")
print(f"Tensor device: {last_hidden_states.device}")