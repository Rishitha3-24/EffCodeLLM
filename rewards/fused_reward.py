"""
fused_reward.py

Combines compilation, correctness and efficiency
rewards into a single reward.
"""

from __future__ import annotations

from configs.reward_config import REWARD_CONFIG


def fused_reward(
    compilation: float,
    correctness: float,
    efficiency: float
) -> float:
    """
    Compute weighted fused reward.

    R =
        compilation_weight * compilation
        +
        correctness_weight * correctness
        +
        efficiency_weight * efficiency
    """

    reward = 0.0

    if REWARD_CONFIG.ENABLE_COMPILATION_REWARD:

        reward += (
            REWARD_CONFIG.COMPILATION_WEIGHT
            * compilation
        )

    if REWARD_CONFIG.ENABLE_CORRECTNESS_REWARD:

        reward += (
            REWARD_CONFIG.CORRECTNESS_WEIGHT
            * correctness
        )

    if REWARD_CONFIG.ENABLE_EFFICIENCY_REWARD:

        reward += (
            REWARD_CONFIG.EFFICIENCY_WEIGHT
            * efficiency
        )

    return reward