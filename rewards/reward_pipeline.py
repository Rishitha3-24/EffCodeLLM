"""
reward_pipeline.py

Central reward pipeline for CodeAlchemist.

GRPO reward flow:

Generated candidate group
        ↓
Compilation Reward
        ↓
Correctness Reward
        ↓
Group-relative Efficiency Reward
        ↓
Fused Reward

The efficiency reward is calculated across the entire
GRPO candidate group because the DC-GRPO base paper
normalizes execution time using group-level minimum
and maximum execution times.
"""

from __future__ import annotations

from typing import Dict, Any

from rewards.compilation_reward import compilation_reward
from rewards.correctness_reward import correctness_reward
from rewards.efficiency_reward import calculate_efficiency_rewards
from rewards.fused_reward import fused_reward


class RewardPipeline:

    def __init__(
        self,
        timeout: int | None = None
    ):
        self.timeout = timeout

    # ========================================================
    # Compute rewards for an entire GRPO candidate group
    # ========================================================

    def compute_group(
        self,
        candidates: list[str],
        input_output: Dict[str, Any]
    ) -> list[Dict[str, float]]:
        """
        Calculate rewards for all candidates in a GRPO group.

        Args:
            candidates:
                Generated code candidates.

            input_output:
                APPS test inputs and expected outputs.

        Returns:
            One reward dictionary for each candidate.
        """

        if not candidates:

            return []

        # ====================================================
        # 1. Compilation rewards
        # ====================================================

        compilation_rewards: list[float] = []

        for code in candidates:

            compilation = compilation_reward(
                code,
                timeout=self.timeout
            )

            compilation_rewards.append(compilation)

        # ====================================================
        # 2. Correctness rewards
        # ====================================================

        correctness_rewards: list[float] = []

        for code in candidates:

            correctness = correctness_reward(
                code,
                input_output,
                timeout=self.timeout
            )

            correctness_rewards.append(correctness)

        # ====================================================
        # 3. Group-relative efficiency rewards
        #
        # IMPORTANT:
        #
        # Efficiency is calculated for the ENTIRE group.
        #
        # It uses:
        #
        #     R_eff =
        #     1 - (eff - eff_min)
        #         ----------------
        #         eff_max - eff_min
        #
        # where efficiency is total execution time across
        # ALL test cases.
        # ====================================================

        efficiency_rewards = calculate_efficiency_rewards(
            candidates=candidates,
            correctness_rewards=correctness_rewards,
            input_output=input_output,
            timeout=self.timeout
        )

        # ====================================================
        # 4. Fused rewards
        # ====================================================

        results: list[Dict[str, float]] = []

        for i in range(len(candidates)):

            total = fused_reward(
                compilation=compilation_rewards[i],
                correctness=correctness_rewards[i],
                efficiency=efficiency_rewards[i]
            )

            results.append(
                {
                    "compilation": compilation_rewards[i],
                    "correctness": correctness_rewards[i],
                    "efficiency": efficiency_rewards[i],
                    "reward": total
                }
            )

        return results

    # ========================================================
    # Single-candidate helper
    # ========================================================

    def compute(
        self,
        code: str,
        input_output: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Calculate compilation and correctness for one candidate.

        IMPORTANT:
        The true DC-GRPO efficiency reward is group-relative,
        so this method does not calculate the final efficiency
        reward.

        Use compute_group() during GRPO/DC-GRPO training.
        """

        # ----------------------------------------------------
        # Compilation
        # ----------------------------------------------------

        compilation = compilation_reward(
            code,
            timeout=self.timeout
        )

        # ----------------------------------------------------
        # Correctness
        # ----------------------------------------------------

        correctness = correctness_reward(
            code,
            input_output,
            timeout=self.timeout
        )

        # ----------------------------------------------------
        # Efficiency cannot be correctly calculated for a
        # single candidate because the base-paper formula
        # requires group-level eff_min and eff_max.
        # ----------------------------------------------------

        efficiency = 0.0

        # ----------------------------------------------------
        # Fused reward
        # ----------------------------------------------------

        total = fused_reward(
            compilation=compilation,
            correctness=correctness,
            efficiency=efficiency
        )

        return {
            "compilation": compilation,
            "correctness": correctness,
            "efficiency": efficiency,
            "reward": total
        }