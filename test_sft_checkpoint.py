import torch
from pathlib import Path
from safetensors.torch import load_file

checkpoint_dir = Path("checkpoints/sft")
weights_path = checkpoint_dir / "adapter_model.safetensors"
config_path = checkpoint_dir / "adapter_config.json"

print("=" * 60)
print("SFT CHECKPOINT INTEGRITY TEST")
print("=" * 60)

for path in [config_path, weights_path]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    print(f"Found: {path}")

state_dict = load_file(str(weights_path), device="cpu")

print(f"\nNumber of tensors: {len(state_dict)}")
print(
    "Total adapter parameters:",
    f"{sum(t.numel() for t in state_dict.values()):,}"
)

nonfinite = [
    name for name, tensor in state_dict.items()
    if not torch.isfinite(tensor).all()
]

print("Non-finite tensors:", len(nonfinite))

if nonfinite:
    print("Examples:", nonfinite[:10])
    raise RuntimeError("Checkpoint contains NaN or Inf values.")

print("\nPASS: Checkpoint weights are readable and finite.")