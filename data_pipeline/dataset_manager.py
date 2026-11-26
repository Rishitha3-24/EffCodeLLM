"""
CodeAlchemist
--------------

dataset_manager.py

Centralized dataset manager for the APPS benchmark.

Responsibilities
----------------
1. Validate dataset structure
2. Load train/test splits
3. Read programming problems
4. Read solutions
5. Read test cases
6. Provide statistics
7. Return structured samples for preprocessing

Author: CodeAlchemist
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional
import json
import logging


logger = logging.getLogger(__name__)


class APPSDatasetManager:
    """
    Dataset manager for the APPS benchmark.
    """

    def __init__(self, dataset_root: str | Path):
        """
        Initialize the APPS Dataset Manager.

        Parameters
        ----------
        dataset_root : str | Path
            Path to the extracted APPS dataset.
        """

        self.dataset_root = Path(dataset_root)

        
        self.test_dir = self.dataset_root / "test"

        # Validate dataset structure
        self._validate_dataset()

        # Cache problem directories
       
        self.test_problems = self.load_test()
    # ----------------------------------------------------
    # Dataset Validation
    # ----------------------------------------------------

    def _validate_dataset(self):

        if not self.dataset_root.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.dataset_root}"
            )

        

        if not self.test_dir.exists():
            raise FileNotFoundError(
                "Test directory missing."
            )

        logger.info("Dataset validated successfully.")

    # ----------------------------------------------------
    # Split Loading
    # ----------------------------------------------------

    

    def load_test(self) -> List[Path]:
        """
        Returns all testing problem directories.
        """

        return sorted(
            [
                p for p in self.test_dir.iterdir()
                if p.is_dir()
            ]
        )

    # ----------------------------------------------------
    # File Readers
    # ----------------------------------------------------

    @staticmethod
    def _read_text(file_path: Path) -> str:

        if not file_path.exists():
            return ""

        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()

    @staticmethod
    def _read_json(file_path: Path):

        if not file_path.exists():
            return None

        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # ----------------------------------------------------
    # Sample Loader
    # ----------------------------------------------------

    def load_problem(self, problem_dir: Path) -> Dict:
        """
        Loads one APPS problem.

        Returns
        -------
        dict
        """

        return {

            "problem_id": problem_dir.name,

            "question": self._read_text(
                problem_dir / "question.txt"),

            "solutions": self._read_json(
                problem_dir / "solutions.json"
            ),

            "input_output": self._read_json(
                problem_dir / "input_output.json"
            ),

            "starter_code": self._read_text(
                problem_dir / "starter_code.py"
            ),

            "metadata": self._read_json(
                problem_dir / "metadata.json"
            )

        }

    # ----------------------------------------------------
    # Statistics
    # ----------------------------------------------------

    def statistics(self) -> Dict:

        

        test = self.load_test()

        return {
            "num_problems":len(test),
            "dataset_root": str(self.dataset_root)

        }

    # ----------------------------------------------------
    # Utility
    # ----------------------------------------------------

    def get_problem(self, index: int):

        directory = self.test_problems[index]

        return self.load_problem(directory)