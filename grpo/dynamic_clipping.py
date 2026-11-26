"""
dynamic_clipping.py

Dynamic clipping mechanism for DC-GRPO.

Implements:
    1. Adjusted probability
    2. Dynamic clipping weight
    3. Dynamic lower and upper clipping bounds

Parameters from the paper:
    epsilon = 0.20
    gamma   = 1.8
    lambda  = 0.15

Equations:

    pi_i = p_i          if A_i <= 0
           1 - p_i      if A_i > 0

    delta_i = sigmoid(|A_i|) * pi_i^gamma

    epsilon_low  = epsilon + lambda * delta_i * (-sign(A_i))
    epsilon_high = epsilon + lambda * delta_i * sign(A_i)

    lower_bound = 1 - epsilon_low
    upper_bound = 1 + epsilon_high
"""

from __future__ import annotations

from typing import Tuple

import torch


class DynamicClipper:
    """Calculate response-specific clipping bounds for DC-GRPO."""

    def __init__(
        self,
        epsilon: float = 0.20,
        gamma: float = 1.8,
        lambda_: float = 0.15,
    ) -> None:
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative.")

        if gamma < 0:
            raise ValueError("gamma must be non-negative.")

        if lambda_ < 0:
            raise ValueError("lambda_ must be non-negative.")

        self.epsilon = float(epsilon)
        self.gamma = float(gamma)
        self.lambda_ = float(lambda_)

    def adjusted_probability(
        self,
        probability: torch.Tensor,
        advantage: torch.Tensor,
    ) -> torch.Tensor:
        """
        pi_i = p_i       if A_i <= 0
        pi_i = 1 - p_i   if A_i > 0
        """

        return torch.where(
            advantage > 0,
            1.0 - probability,
            probability,
        )

    def clipping_weight(
        self,
        advantage: torch.Tensor,
        adjusted_probability: torch.Tensor,
    ) -> torch.Tensor:
        """
        delta_i = sigmoid(|A_i|) * pi_i^gamma
        """

        advantage_weight = torch.sigmoid(
            torch.abs(advantage)
        )

        probability_weight = torch.pow(
            adjusted_probability,
            self.gamma,
        )

        return advantage_weight * probability_weight

    def compute(
        self,
        probability: torch.Tensor,
        advantage: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Calculate dynamic clipping bounds.

        Args:
            probability: Sequence-level probabilities p_i.
            advantage: Group-standardized advantages A_i.

        Returns:
            Tuple containing:
                lower_bound
                upper_bound
        """

        probability = torch.clamp(
            probability,
            min=0.0,
            max=1.0,
        )

        adjusted_probability = self.adjusted_probability(
            probability,
            advantage,
        )

        delta = self.clipping_weight(
            advantage,
            adjusted_probability,
        )

        advantage_sign = torch.sign(advantage)

        epsilon_low = (
            self.epsilon
            - self.lambda_ * delta * advantage_sign
        )

        epsilon_high = (
            self.epsilon
            + self.lambda_ * delta * advantage_sign
        )

        lower_bound = 1.0 - epsilon_low
        upper_bound = 1.0 + epsilon_high

        return lower_bound, upper_bound

    def compute_details(
        self,
        probability: torch.Tensor,
        advantage: torch.Tensor,
    ) -> dict:
        """Return intermediate values for debugging."""

        probability = torch.clamp(
            probability,
            min=0.0,
            max=1.0,
        )

        adjusted_probability = self.adjusted_probability(
            probability,
            advantage,
        )

        delta = self.clipping_weight(
            advantage,
            adjusted_probability,
        )

        advantage_sign = torch.sign(advantage)

        epsilon_low = (
            self.epsilon
            - self.lambda_ * delta * advantage_sign
        )

        epsilon_high = (
            self.epsilon
            + self.lambda_ * delta * advantage_sign
        )

        return {
            "probability": probability,
            "adjusted_probability": adjusted_probability,
            "delta": delta,
            "epsilon_low": epsilon_low,
            "epsilon_high": epsilon_high,
            "lower_bound": 1.0 - epsilon_low,
            "upper_bound": 1.0 + epsilon_high,
        }