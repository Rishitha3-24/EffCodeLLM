import torch

from models.policy_model import PolicyModel

print("=" * 65)
print("CODEALCHEMIST SFT UPDATE DIAGNOSTIC")
print("=" * 65)

policy = PolicyModel()
model = policy.get_model()
tokenizer = policy.get_tokenizer()

device = next(model.parameters()).device

model.train()
model.config.use_cache = False

# Find trainable parameters
trainable_params = [
    (name, param)
    for name, param in model.named_parameters()
    if param.requires_grad
]

if not trainable_params:
    raise RuntimeError("No trainable parameters found!")

print(f"\nTrainable parameter tensors: {len(trainable_params)}")
print(f"Model device: {device}")

# Select a small subset of LoRA parameters to inspect
tracked = [
    (name, param)
    for name, param in trainable_params
    if "lora_" in name
][:10]

if not tracked:
    raise RuntimeError("No LoRA parameters found!")

# Snapshot weights before the update
before = {
    name: param.detach().clone()
    for name, param in tracked
}

# Small synthetic training batch
text = (
    "You are a programming assistant.\n"
    "Problem: Read two integers and print their sum.\n"
    "Solution:\n"
    "a, b = map(int, input().split())\n"
    "print(a + b)"
)

encoded = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=256,
)

input_ids = encoded["input_ids"].to(device)
attention_mask = encoded["attention_mask"].to(device)

# Train on this short sequence as a diagnostic.
# This is NOT a replacement for the actual SFT dataset.
labels = input_ids.clone()
labels[attention_mask == 0] = -100

model.zero_grad(set_to_none=True)

outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    labels=labels,
)

loss = outputs.loss

print(f"\nLoss: {loss.item():.6f}")

if not torch.isfinite(loss):
    raise RuntimeError("Loss is not finite!")

loss.backward()

# Check gradients
gradient_tensors = 0
nonfinite_gradients = 0

for name, param in trainable_params:
    if param.grad is not None:
        gradient_tensors += 1

        if not torch.isfinite(param.grad).all():
            nonfinite_gradients += 1

print(f"Parameters with gradients: {gradient_tensors}")
print(f"Parameters with non-finite gradients: {nonfinite_gradients}")

# A temporary optimizer is used only for this diagnostic.
optimizer = torch.optim.AdamW(
    [param for _, param in trainable_params],
    lr=1e-4,
)

optimizer.step()

changed_tensors = 0

for name, param in tracked:
    if not torch.equal(before[name], param.detach()):
        changed_tensors += 1

print(f"Tracked LoRA tensors: {len(tracked)}")
print(f"Tracked LoRA tensors changed: {changed_tensors}")

if gradient_tensors == 0:
    print("\nFAIL: No gradients were produced.")
elif nonfinite_gradients > 0:
    print("\nFAIL: Non-finite gradients detected.")
elif changed_tensors == 0:
    print("\nWARNING: No tracked LoRA weights changed.")
else:
    print("\nPASS: Gradients exist and LoRA weights changed.")

print("\nDiagnostic complete.")