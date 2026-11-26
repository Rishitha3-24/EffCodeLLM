"""
preprocess.py

Preprocessing pipeline for CodeAlchemist.

Source:
    APPS TEST split

Processing:
    5000 APPS test problems
            ↓
    keep only problems with usable solutions
            ↓
    3765 usable problems
            ↓
    90:10 split
            ↓
    3388 SFT training
     377 final testing

Problems without usable solutions are ignored.

No validation split is used.
"""

from pathlib import Path
from typing import List, Dict

import json
import logging
import random

from data_pipeline.dataset_manager import (
    APPSDatasetManager
)

from data_pipeline.dataset_validator import (
    DatasetValidator
)

from data_pipeline.dataset_cleaner import (
    DatasetCleaner
)


# ==========================================================
# Configuration
# ==========================================================

RANDOM_SEED = 42

TRAIN_RATIO = 0.90

TEST_RATIO = 0.10


# ==========================================================
# Logging
# ==========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================================
# APPS Preprocessor
# ==========================================================

class APPSPreprocessor:

    def __init__(
        self,
        dataset_root: str,
        output_dir: str
    ):

        self.dataset_root = Path(
            dataset_root
        )

        self.output_dir = Path(
            output_dir
        )

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.manager = APPSDatasetManager(
            self.dataset_root
        )

        self.validator = DatasetValidator()

        self.cleaner = DatasetCleaner()


    # ======================================================
    # Build Sample
    # ======================================================

    def build_sample(
        self,
        sample: Dict
    ) -> Dict:

        return {

            "problem_id":
                sample.get(
                    "problem_id",
                    ""
                ),

            "question":
                sample.get(
                    "question",
                    ""
                ),

            "solution":
                sample.get(
                    "solutions",
                    []
                ),

            "input_output":
                sample.get(
                    "input_output",
                    {}
                ),

            "starter_code":
                sample.get(
                    "starter_code",
                    ""
                ),

            "metadata":
                sample.get(
                    "metadata",
                    {}
                )
        }


    # ======================================================
    # Process Problems
    # ======================================================

    def process_problems(
        self,
        problems
    ) -> List[Dict]:

        processed = []

        logger.info(
            f"Processing {len(problems)} problems..."
        )


        for folder in problems:

            sample = self.manager.load_problem(
                folder
            )

            sample = self.cleaner.clean_sample(
                sample
            )

            sample = self.build_sample(
                sample
            )

            # --------------------------------------------------
            # Final safety check
            # --------------------------------------------------

            question = str(
                sample.get(
                    "question",
                    ""
                )
            ).strip()

            solutions = sample.get(
                "solution",
                []
            )


            if not question:

                raise RuntimeError(
                    f"Empty question in "
                    f"{folder.name}"
                )


            if isinstance(
                solutions,
                list
            ):

                usable = [

                    str(s).strip()

                    for s in solutions

                    if s is not None

                    and str(s).strip()

                ]

                if not usable:

                    raise RuntimeError(
                        f"No usable solution in "
                        f"{folder.name}"
                    )


            elif isinstance(
                solutions,
                str
            ):

                if not solutions.strip():

                    raise RuntimeError(
                        f"Empty solution in "
                        f"{folder.name}"
                    )

            else:

                raise RuntimeError(
                    f"Invalid solution format in "
                    f"{folder.name}"
                )


            processed.append(
                sample
            )


        logger.info(
            f"Successfully processed "
            f"{len(processed)} samples."
        )

        return processed


    # ======================================================
    # Save JSON
    # ======================================================

    def save_json(
        self,
        data: List[Dict],
        filename: str
    ):

        output_path = (
            self.output_dir / filename
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                data,
                f,
                indent=2,
                ensure_ascii=False
            )

        logger.info(
            f"Saved {len(data)} samples → "
            f"{output_path}"
        )


    # ======================================================
    # Main
    # ======================================================

    def preprocess(self):

        logger.info("=" * 60)

        logger.info(
            "Starting CodeAlchemist preprocessing"
        )

        logger.info("=" * 60)


        # ==================================================
        # Load APPS TEST split
        # ==================================================

        all_problems = (
            self.manager.test_problems
        )

        logger.info(
            f"Total APPS test problems: "
            f"{len(all_problems)}"
        )


        # ==================================================
        # Validate
        # ==================================================

        usable_problems = []

        rejected_problems = []


        logger.info(
            "Validating problems..."
        )


        for folder in all_problems:

            valid, reason = (
                self.validator.validate_problem(
                    folder
                )
            )


            if valid:

                usable_problems.append(
                    folder
                )

            else:

                rejected_problems.append(
                    (folder.name, reason)
                )


        # ==================================================
        # Statistics
        # ==================================================

        logger.info("=" * 60)

        logger.info(
            f"Total problems: "
            f"{len(all_problems)}"
        )

        logger.info(
            f"Usable problems: "
            f"{len(usable_problems)}"
        )

        logger.info(
            f"Ignored problems: "
            f"{len(rejected_problems)}"
        )

        logger.info("=" * 60)


        # ==================================================
        # Expected dataset
        # ==================================================

        if len(usable_problems) != 3765:

            logger.warning(
                f"Expected 3765 usable problems, "
                f"but found "
                f"{len(usable_problems)}."
            )


        # ==================================================
        # Shuffle
        # ==================================================

        random.seed(
            RANDOM_SEED
        )

        random.shuffle(
            usable_problems
        )


        # ==================================================
        # 90:10 Split
        # ==================================================

        split_index = int(
            len(usable_problems)
            * TRAIN_RATIO
        )


        train_problems = (
            usable_problems[
                :split_index
            ]
        )


        test_problems = (
            usable_problems[
                split_index:
            ]
        )


        # ==================================================
        # Print Split
        # ==================================================

        logger.info("=" * 60)

        logger.info(
            f"Total usable: "
            f"{len(usable_problems)}"
        )

        logger.info(
            f"Training (90%): "
            f"{len(train_problems)}"
        )

        logger.info(
            f"Testing (10%): "
            f"{len(test_problems)}"
        )

        logger.info("=" * 60)


        # ==================================================
        # Process Training
        # ==================================================

        train = self.process_problems(
            train_problems
        )


        # ==================================================
        # Process Testing
        # ==================================================

        test = self.process_problems(
            test_problems
        )


        # ==================================================
        # Verify
        # ==================================================

        expected_train = int(
            len(usable_problems)
            * TRAIN_RATIO
        )

        expected_test = (
            len(usable_problems)
            - expected_train
        )


        if len(train) != expected_train:

            raise RuntimeError(
                f"Train size mismatch: "
                f"expected {expected_train}, "
                f"got {len(train)}"
            )


        if len(test) != expected_test:

            raise RuntimeError(
                f"Test size mismatch: "
                f"expected {expected_test}, "
                f"got {len(test)}"
            )


        # ==================================================
        # Save
        # ==================================================

        self.save_json(
            train,
            "train.json"
        )

        self.save_json(
            test,
            "test.json"
        )


        # ==================================================
        # Final Summary
        # ==================================================

        logger.info("=" * 60)

        logger.info(
            "PREPROCESSING COMPLETE"
        )

        logger.info(
            f"Usable problems : "
            f"{len(usable_problems)}"
        )

        logger.info(
            f"SFT train       : "
            f"{len(train)}"
        )

        logger.info(
            f"Final test      : "
            f"{len(test)}"
        )

        logger.info(
            "Validation      : 0"
        )

        logger.info("=" * 60)


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    preprocessor = APPSPreprocessor(

        dataset_root=(
            "data_pipeline/raw/APPS/APPS"
        ),

        output_dir=(
            "data_pipeline/processed"
        )
    )

    preprocessor.preprocess()