"""
probabilities.py

Sequence-level probability calculations for GRPO/DC-GRPO.

The sequence probability is calculated as:

    p_i = exp(sum_t log p(token_t))

No length normalization is applied.
"""

from __future__ import annotations

import torch


def sequence_probability(
    sequence_log_probability: torch.Tensor,
) -> torch.Tensor:
    """
    Convert sequence log probabilities into probabilities.

    Args:
        sequence_log_probability:
            Sum of token-level log probabilities for each sequence.

    Returns:
        Sequence probabilities in the range [0, 1].

    Notes:
        No length normalization is applied.

        The lower numerical clamp limits underflow for very small
        probabilities. Values below this threshold are approximated,
        so extremely unlikely sequences may receive identical
        probabilities.
    """

    # Sequence log probabilities should not be positive when
    # calculated from a normalized probability distribution.
    log_probability = torch.clamp(
        sequence_log_probability,
        max=0.0,
    )

    # Use the dtype's smallest positive normal value as a numerical
    # floor, rather than hard-coding -50 for every dtype.
    finfo = torch.finfo(log_probability.dtype)

    min_log_probability = torch.log(
        torch.tensor(
            finfo.tiny,
            device=log_probability.device,
            dtype=log_probability.dtype,
        )
    )

    log_probability = torch.clamp(
        log_probability,
        min=min_log_probability.item(),
    )

    return torch.exp(log_probability)