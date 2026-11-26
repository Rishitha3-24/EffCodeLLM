import torch

from grpo.dynamic_clipping import DynamicClipper
from grpo.probabilities import sequence_probability


def test_sequence_probability():
    log_probs = torch.tensor(
        [-1.0, -2.0, -10.0],
        dtype=torch.float32,
    )

    probabilities = sequence_probability(log_probs)

    expected = torch.exp(log_probs)

    assert torch.allclose(
        probabilities,
        expected,
        atol=1e-7,
    )

    assert torch.all(probabilities >= 0)
    assert torch.all(probabilities <= 1)

    print("Sequence probability test passed.")
    print(probabilities)


def test_dynamic_clipping():
    clipper = DynamicClipper(
        epsilon=0.20,
        gamma=1.8,
        lambda_=0.15,
    )

    probabilities = torch.tensor(
        [0.95, 0.15, 0.85, 0.08],
        dtype=torch.float32,
    )

    advantages = torch.tensor(
        [-1.5, -0.8, 2.0, 3.5],
        dtype=torch.float32,
    )

    details = clipper.compute_details(
        probabilities,
        advantages,
    )

    lower_bound, upper_bound = clipper.compute(
        probabilities,
        advantages,
    )

    assert torch.all(lower_bound < upper_bound)
    assert torch.all(lower_bound > 0)

    assert torch.allclose(
        lower_bound,
        details["lower_bound"],
    )

    assert torch.allclose(
        upper_bound,
        details["upper_bound"],
    )

    print("\nDynamic clipping test passed.")

    for key, value in details.items():
        print(f"{key}: {value.tolist()}")


if __name__ == "__main__":
    test_sequence_probability()
    test_dynamic_clipping()

    print("\nAll tests passed!")