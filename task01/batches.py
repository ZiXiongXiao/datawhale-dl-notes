"""Three samples, one update. Run with --last-target 0 to change the outlier."""

import argparse
import csv
from math import isclose
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def one_step(data, batch_size, average, lr=0.1):
    """All methods evaluate the same data and call optimizer.step() exactly once."""
    loader = DataLoader(data, batch_size=batch_size, shuffle=False, drop_last=False)
    model = nn.Linear(1, 1, bias=False, dtype=torch.float64)
    nn.init.zeros_(model.weight)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    mse = nn.MSELoss()
    x, y = data.tensors

    opt.zero_grad(set_to_none=True)
    for xb, yb in loader:
        loss = mse(model(xb), yb)
        if average == "batches":
            weight = 1 / len(loader)
        elif average == "samples":
            weight = len(xb) / len(data)
        else:
            raise ValueError(average)
        (loss * weight).backward()

    gradient = model.weight.grad.item()
    assert model.weight.item() == 0.0  # backward has not moved w
    opt.step()
    model.eval()
    with torch.no_grad():
        w = model.weight.item()
        after = mse(model(x), y).item()
    return gradient, w, after


def run(last_target, save):
    x = torch.tensor([[1.], [2.], [3.]], dtype=torch.float64)
    y = torch.tensor([[1.], [4.], [last_target]], dtype=torch.float64)
    data = TensorDataset(x, y)
    start = y.square().mean().item()
    print(f"Initial sample MSE = {start:.6f}")
    trials = [
        ("full", 3, "samples"),
        ("2+1, equal batch weight", 2, "batches"),
        ("2+1, sample weight", 2, "samples"),
        ("1+1+1, equal batch weight", 1, "batches"),
    ]
    records = []
    for label, size, average in trials:
        grad, w, mse = one_step(data, size, average)
        print(f"{label:28} grad={grad:+.6f}  w={w:+.6f}  MSE={mse:.6f}")
        records.append((label, grad, w, mse))

    # Derivative of the full mean at w=0, computed without Autograd.
    expected = -2 * (x * y).mean().item()
    assert isclose(records[0][1], expected, abs_tol=1e-12)
    for i in (2, 3):
        torch.testing.assert_close(records[i][1:], records[0][1:], rtol=0, atol=1e-12)
    if last_target == -2:
        assert isclose(records[1][1], 1.5)
        assert records[0][3] < start < records[1][3]

    # Each of the three samples gets one turn as the final, smaller batch.
    print("\nPosition of the final sample (1-based) | equal batches | equal samples")
    checks = []
    for tail in (3, 2, 1):
        order = [i for i in range(3) if i != tail - 1] + [tail - 1]
        reordered = TensorDataset(x[order], y[order])
        g1 = one_step(reordered, 2, "batches")[0]
        g2 = one_step(reordered, 2, "samples")[0]
        assert isclose(g2, expected, abs_tol=1e-12)
        print(f"{tail:36d}  | {g1:+13.6f} | {g2:+13.6f}")
        checks.append((tail, g1, g2))
    if save:
        if last_target != -2:
            raise ValueError("Only the reference data can be saved with --save")
        for filename, header, rows in [
            ("one_step.csv", ["strategy", "gradient", "w_after", "sample_mse_after"], records),
            ("order.csv", ["last_sample", "batch_gradient", "sample_gradient"], checks),
        ]:
            with Path(__file__).with_name(filename).open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(header)
                writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--last-target", type=float, default=-2.0)
    parser.add_argument("--save", action="store_true", help="write the two reference CSV files")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    run(args.last_target, args.save)
