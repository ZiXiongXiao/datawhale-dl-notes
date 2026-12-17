"""Small CPU checks for the chapter exercises, with a real in-memory checkpoint."""

from io import BytesIO
from math import isclose

import torch
from torch import nn


def single_step():
    # L = (theta - 3)^2
    theta = nn.Parameter(torch.tensor(5., dtype=torch.float64))
    opt = torch.optim.SGD([theta], lr=0.1)
    opt.zero_grad(set_to_none=True)
    loss = (theta - 3).square()
    loss.backward()
    print(f"before step: theta={theta.item():.4f}  grad={theta.grad.item():.4f}")
    assert theta.item() == 5. and theta.grad.item() == 4.
    opt.step()
    after = (theta.detach() - 3).square().item()
    print(f"after step: theta={theta.item():.4f}  loss={loss.item():.4f} -> {after:.4f}")
    assert isclose(theta.item(), 4.6) and isclose(after, 2.56)


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(2.))
        self.tensor = torch.tensor(1., requires_grad=True)

    def forward(self, x):
        return self.param * x + self.tensor


def modes():
    layer = Scale()
    layer.eval()
    x = torch.tensor(3.)
    a = layer(x)
    with torch.no_grad():
        b = layer(x)
    assert a.requires_grad and not b.requires_grad
    a.backward()
    names = [name for name, _ in layer.named_parameters()]
    print(f"eval: grad tracked={a.requires_grad}, eval + no_grad: {b.requires_grad}")
    print(f"registered: {names}, grads: {layer.param.grad.item()}, {layer.tensor.grad.item()}")
    assert names == ["param"]
    assert layer.param.grad.item() == 3. and layer.tensor.grad.item() == 1.


def resume():
    # Fixed full batch and no stochastic layers: isolate the role of Adam's state.
    x = torch.tensor([[1.], [2.], [3.]], dtype=torch.float64)
    y = torch.tensor([[1.], [4.], [-2.]], dtype=torch.float64)

    def build():
        model = nn.Linear(1, 1, bias=False, dtype=x.dtype)
        nn.init.zeros_(model.weight)
        return model, torch.optim.Adam(model.parameters(), lr=0.1)

    def train(model, opt, steps):
        model.train()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x), y)
            loss.backward()
            opt.step()
        return model.weight.item()

    model, opt = build()
    train(model, opt, 4)
    memory = BytesIO()
    torch.save({"step": 4, "model": model.state_dict(), "optimizer": opt.state_dict()}, memory)
    ref = train(model, opt, 4)
    memory.seek(0)
    saved = torch.load(memory, map_location="cpu", weights_only=True)
    print(f"Adam step 8, uninterrupted: w={ref:.8f}")
    for restore_opt in (False, True):
        model, opt = build()
        model.load_state_dict(saved["model"])
        if restore_opt:
            opt.load_state_dict(saved["optimizer"])
        w = train(model, opt, 8 - saved["step"])
        print(f"restore optimizer={str(restore_opt):5s}: w={w:.8f}  difference={abs(ref - w):.8f}")
        assert isclose(ref, w, abs_tol=1e-12) == restore_opt


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    single_step()
    modes()
    resume()
