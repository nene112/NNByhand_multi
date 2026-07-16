from __future__ import annotations

from pathlib import Path

import torch


DATA = torch.tensor(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.25, 0.75],
        [0.75, 0.25],
    ],
    dtype=torch.float64,
)

LABELS = torch.stack(
    (
        0.20 + 0.35 * DATA[:, 0] + 0.15 * DATA[:, 1],
        0.30 + 0.25 * DATA[:, 0] * DATA[:, 1] + 0.20 * DATA[:, 0],
    ),
    dim=1,
)

EPOCHS = 25
LEARNING_RATE = 0.2
PARAM_TOL = 1e-12
PRED_TOL = 1e-12


def read_model(path: str):
    tokens = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tokens.extend(line.split())

    idx = 0

    def take():
        nonlocal idx
        token = tokens[idx]
        idx += 1
        return token

    assert take() == "ARCHITECTURE"
    num_layers = int(take())
    layers = [int(take()) for _ in range(num_layers)]

    assert take() == "HYPERPARAMETERS"
    learning_rate = float(take())
    epochs = int(take())

    assert take() == "WEIGHTS"
    num_weight_layers = int(take())
    weights = []
    for _ in range(num_weight_layers):
        neurons = int(take())
        inputs = int(take())
        layer = []
        for _ in range(neurons):
            layer.append([float(take()) for _ in range(inputs)])
        weights.append(torch.tensor(layer, dtype=torch.float64))

    assert take() == "BIASES"
    num_bias_layers = int(take())
    biases = []
    for _ in range(num_bias_layers):
        neurons = int(take())
        biases.append(torch.tensor([float(take()) for _ in range(neurons)], dtype=torch.float64))

    return {
        "layers": layers,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "weights": weights,
        "biases": biases,
    }


def forward(x: torch.Tensor, weights, biases) -> torch.Tensor:
    a = x
    for weight, bias in zip(weights, biases):
        a = torch.sigmoid(weight @ a + bias)
    return a


def clone_trainable(tensors):
    return [tensor.clone().detach().requires_grad_(True) for tensor in tensors]


def train_like_cpp(initial):
    weights = clone_trainable(initial["weights"])
    biases = clone_trainable(initial["biases"])

    for _ in range(EPOCHS):
        for x, target in zip(DATA, LABELS):
            for param in weights + biases:
                if param.grad is not None:
                    param.grad.zero_()

            pred = forward(x, weights, biases)
            loss = torch.sum((pred - target) ** 2)
            loss.backward()

            with torch.no_grad():
                for param in weights + biases:
                    param -= LEARNING_RATE * param.grad

    return weights, biases


def mean_mse(weights, biases) -> float:
    losses = []
    for x, target in zip(DATA, LABELS):
        pred = forward(x, weights, biases)
        losses.append(torch.mean((pred - target) ** 2))
    return torch.stack(losses).mean().item()


def max_abs_diff(left, right) -> float:
    return max(
        torch.max(torch.abs(a.detach() - b.detach())).item()
        for a, b in zip(left, right)
    )


def main() -> int:
    initial = read_model("verify_multiio_initial.txt")
    cpp_final = read_model("verify_multiio_cpp_final.txt")

    torch_weights, torch_biases = train_like_cpp(initial)

    max_weight_diff = max_abs_diff(torch_weights, cpp_final["weights"])
    max_bias_diff = max_abs_diff(torch_biases, cpp_final["biases"])
    max_pred_diff = 0.0
    for x in DATA:
        torch_pred = forward(x, torch_weights, torch_biases)
        cpp_pred = forward(x, cpp_final["weights"], cpp_final["biases"])
        max_pred_diff = max(max_pred_diff, torch.max(torch.abs(torch_pred - cpp_pred)).item())

    initial_loss = mean_mse(initial["weights"], initial["biases"])
    torch_final_loss = mean_mse(torch_weights, torch_biases)
    cpp_final_loss = mean_mse(cpp_final["weights"], cpp_final["biases"])

    print("PyTorch/C++ multi-input multi-output verification")
    print(f"architecture: {initial['layers']}")
    print(f"samples: {len(DATA)}, epochs: {EPOCHS}, lr: {LEARNING_RATE}")
    print(f"initial mean MSE: {initial_loss:.15e}")
    print(f"cpp final mean MSE: {cpp_final_loss:.15e}")
    print(f"torch final mean MSE: {torch_final_loss:.15e}")
    print(f"max weight abs diff: {max_weight_diff:.15e}")
    print(f"max bias abs diff: {max_bias_diff:.15e}")
    print(f"max prediction abs diff: {max_pred_diff:.15e}")

    passed = (
        max_weight_diff < PARAM_TOL
        and max_bias_diff < PARAM_TOL
        and max_pred_diff < PRED_TOL
    )
    print("RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
