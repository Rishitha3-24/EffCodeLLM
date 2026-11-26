from models.base.model_factory import ModelFactory

def main():
    print("=" * 60)
    print("SFT TRAINABLE PARAMETER DIAGNOSTIC")
    print("=" * 60)

    model, tokenizer = ModelFactory.load()

    total_params = 0
    trainable_params = 0
    trainable_names = []

    for name, param in model.named_parameters():
        total_params += param.numel()

        if param.requires_grad:
            trainable_params += param.numel()
            trainable_names.append(name)

    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    if total_params:
        percentage = 100 * trainable_params / total_params
        print(f"Trainable percentage: {percentage:.4f}%")

    print("\nFirst 20 trainable parameter names:")

    for name in trainable_names[:20]:
        print(name)

    if trainable_params == 0:
        raise RuntimeError(
            "No trainable parameters found!"
        )

    print("\nDiagnostic passed: trainable parameters exist.")

if __name__ == "__main__":
    main()