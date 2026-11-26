"""
advantages.py

Group-relative advantage calculation for GRPO/DC-GRPO.

Advantages are computed by standardizing rewards within a group:

    A_i = (R_i - mean(R)) / (std(R) + epsilon)

Population standard deviation is used.
"""

from __future__ import annotations

import torch


def compute_group_advantages(
    rewards: torch.Tensor,
) -> torch.Tensor:
    """
    Calculate standardized group-relative advantages.

    Args:
        rewards: One-dimensional tensor containing the reward
                 for each generated response in a group.

    Returns:
        Standardized advantages with the same shape as rewards.

    If all rewards are equal, returns zero advantages.
    """

    if rewards.numel() == 0:
        raise ValueError("Rewards tensor must not be empty.")

    if not torch.isfinite(rewards).all():
        raise ValueError(
            "Rewards contain NaN or infinite values."
        )

    rewards = rewards.float()

    mean_reward = rewards.mean()

    std_reward = rewards.std(unbiased=False)

    if std_reward.item() < 1e-8:
        return torch.zeros_like(rewards)

    advantages = (
        rewards - mean_reward
    ) / (std_reward + 1e-8)

    return advantages