"""
grpo_loss.py

GRPO and DC-GRPO policy loss calculations.
"""

from __future__ import annotations

import torch


def compute_grpo_loss(
    ratio: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.20,
) -> torch.Tensor:
    """
    Standard GRPO/PPO-style clipped objective.
    """

    clipped_ratio = torch.clamp(
        ratio,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    )

    objective_1 = (
        ratio * advantages
    )

    objective_2 = (
        clipped_ratio * advantages
    )

    return -torch.mean(
        torch.minimum(
            objective_1,
            objective_2,
        )
    )


def compute_dc_grpo_loss(
    ratio: torch.Tensor,
    advantages: torch.Tensor,
    lower_bound: torch.Tensor,
    upper_bound: torch.Tensor,
) -> torch.Tensor:
    """
    DC-GRPO policy loss.

    Each response receives its own dynamic clipping
    interval.
    """

    clipped_ratio = torch.clamp(
        ratio,
        min=lower_bound,
        max=upper_bound,
    )

    objective_1 = (
        ratio * advantages
    )

    objective_2 = (
        clipped_ratio * advantages
    )

    return -torch.mean(
        torch.minimum(
            objective_1,
            objective_2,
        )
    )