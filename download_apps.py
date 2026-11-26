from datasets import load_dataset

print("Downloading APPS dataset...")

dataset = load_dataset("codeparrot/apps")

print(dataset)

dataset.save_to_disk("data_pipeline/apps")

print("Dataset downloaded successfully!")