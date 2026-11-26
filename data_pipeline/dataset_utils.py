"""
dataset_utils.py

Utility functions for the CodeAlchemist data pipeline.

These helper functions are shared across DatasetManager,
Preprocessor and DataLoader.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, List


def load_json(path: str | Path) -> Any:
    """Load a JSON file."""
    path = Path(path)

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> None:
    """Save data to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def read_text(path: str | Path) -> str:
    """Read a UTF-8 text file."""
    path = Path(path)

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_text(text: str, path: str | Path) -> None:
    """Write text to a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def ensure_directory(path: str | Path) -> None:
    """Create a directory if it doesn't exist."""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_problem_directories(root: str | Path) -> List[Path]:
    """Return all problem folders inside a dataset split."""
    root = Path(root)

    return sorted([p for p in root.iterdir() if p.is_dir()])


def train_validation_split(data: List[Any], ratio: float = 0.9):
    """Split data into train and validation sets."""
    split = int(len(data) * ratio)

    return data[:split], data[split:]


def shuffle_dataset(data: List[Any], seed: int = 42):
    """Shuffle dataset deterministically."""
    random.seed(seed)
    random.shuffle(data)

    return data