"""第 1、2 章九道练习题：每道题都用代码核对一遍，不只是抄答案。"""

from io import BytesIO
from math import isclose

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset


def q1_1():
    """1-1：θ 是模型参数，训练让它对应的损失变小。"""
    x = torch.tensor([[2.]], dtype=torch.float64)
    model = nn.Linear(1, 1, dtype=torch.float64)
    nn.init.constant_(model.weight, 0.5)
    nn.init.zeros_(model.bias)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    with torch.no_grad():
        loss_before = (model(x) - 6).square().mean().item()
    for _ in range(40):
        opt.zero_grad()
        loss = (model(x) - 6).square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        w, b = model.weight.item(), model.bias.item()
        pred = model(x).item()
        loss_after = (model(x) - 6).square().mean().item()
    print(f"[1-1] 参数个数={sum(p.numel() for p in model.parameters())}（w、b） "
          f"w 0.50 -> {w:.4f}, b={b:.4f}, 预测 {pred:.4f}, loss {loss_before:.4f} -> {loss_after:.6f}")
    assert loss_after < loss_before and abs(pred - 6) < 1e-3


def q1_2():
    """1-2：backward 只算梯度，step 才改参数。答案 B。"""
    theta = nn.Parameter(torch.tensor(5., dtype=torch.float64))
    opt = torch.optim.SGD([theta], lr=0.1)
    opt.zero_grad(set_to_none=True)
    loss = (theta - 3).square()
    loss.backward()
    grad, before = theta.grad.item(), theta.item()
    print(f"[1-2] backward 后 theta={before:.4f} grad={grad:.4f}（参数没动）")
    assert before == 5. and grad == 4.
    opt.step()
    print(f"[1-2] step 后 theta={theta.item():.4f}")
    assert isclose(theta.item(), 4.6)


def q1_3():
    """1-3：梯度为 0 可能极小、极大或鞍点，要看曲率。答案 C。"""
    def curvatures(f):
        # 在原点上分别沿 x、沿 y 取二阶中心差分
        h = 1e-4
        dxx = (f(torch.tensor([[h]]), torch.tensor([[0.]])) - 2 * f(torch.zeros(1, 1), torch.zeros(1, 1))
               + f(torch.tensor([[-h]]), torch.tensor([[0.]]))) / h**2
        dyy = (f(torch.zeros(1, 1), torch.tensor([[h]])) - 2 * f(torch.zeros(1, 1), torch.zeros(1, 1))
               + f(torch.zeros(1, 1), torch.tensor([[-h]]))) / h**2
        return float(dxx), float(dyy)

    saddle = lambda a, b: a.square() - b.square()  # noqa: E731
    bowl = lambda a, b: a.square() + b.square()  # noqa: E731
    for name, f in [("x^2+y^2", bowl), ("x^2-y^2", saddle)]:
        a = torch.zeros(1, 1, requires_grad=True)
        b = torch.zeros(1, 1, requires_grad=True)
        f(a, b).backward()
        cx, cy = curvatures(f)
        print(f"[1-3] {name}: 原点梯度=({a.grad.item():.1f},{b.grad.item():.1f}) "
              f"沿 x 二阶导={cx:+.1f} 沿 y 二阶导={cy:+.1f}")
        assert abs(a.grad.item()) < 1e-9 and abs(b.grad.item()) < 1e-9
        if name == "x^2-y^2":
            assert cx > 0 > cy  # 鞍点：一个方向向上弯，一个方向向下弯
    print("[1-3] 梯度为 0 只说明是临界点，极小/极大/鞍点要靠曲率分辨")


def q1_4():
    """1-4：练习题里那段代码的输出。"""
    theta, lr = 5.0, 0.1
    loss1 = (theta - 3) ** 2
    grad = 2 * (theta - 3)
    theta = theta - lr * grad
    loss2 = (theta - 3) ** 2
    print(f"[1-4] theta={theta:.4f}  loss1={loss1:.4f}  loss2={loss2:.4f}")
    assert (round(theta, 4), round(loss1, 4), round(loss2, 4)) == (4.6, 4.0, 2.56)


class Three(Dataset):
    """2-1：map-style Dataset 需要 __len__ 和 __getitem__。"""

    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def q2_1():
    x = torch.tensor([[1.], [2.], [3.]], dtype=torch.float64)
    y = torch.tensor([[1.], [4.], [-2.]], dtype=torch.float64)
    data = Three(x, y)
    loader = DataLoader(data, batch_size=2, shuffle=False, drop_last=False)
    shapes = [(tuple(a.shape), tuple(b.shape)) for a, b in loader]
    print(f"[2-1] len(dataset)={len(data)}  getitem(0)={data[0][0].item():.0f}; "
          f"batches={shapes}")
    assert len(data) == 3 and shapes == [((2, 1), (2, 1)), ((1, 1), (1, 1))]


class Scale(nn.Module):
    def __init__(self, mode="tensor"):
        super().__init__()
        self.param = nn.Parameter(torch.tensor(2.))
        self.tensor = torch.tensor(1., requires_grad=True)
        self.mode = mode

    def forward(self, x):
        if self.mode == "tensor":
            return self.param * x + self.tensor
        return self.param * x


def q2_2():
    """2-2：eval 换模块行为，no_grad 关 Autograd。答案 C。"""
    layer = Scale("param")
    layer.eval()
    x = torch.tensor(3.)
    tracked, untracked = layer(x), None
    with torch.no_grad():
        untracked = layer(x)
    print(f"[2-2] eval 之后 requires_grad={tracked.requires_grad}，"
          f"再套 no_grad: {untracked.requires_grad}")
    assert tracked.requires_grad and not untracked.requires_grad


def q2_3():
    """2-3：zero_grad、backward、step 的顺序。"""
    w = nn.Parameter(torch.tensor(1., dtype=torch.float64))
    opt = torch.optim.SGD([w], lr=0.1)
    opt.zero_grad(set_to_none=True)
    loss = (w - 3).square()
    loss.backward(retain_graph=True)
    first = w.grad.item()
    loss.backward()  # 梯度默认累加，所以是上一次的两倍
    second = w.grad.item()
    print(f"[2-3] 一次 backward grad={first:.1f}，两次累加 grad={second:.1f}")
    assert isclose(second, 2 * first)
    opt.step()
    moved = w.item()
    opt.zero_grad(set_to_none=True)
    print(f"[2-3] step 后 w={moved:.4f}，zero_grad 后 grad={w.grad}")
    assert isclose(moved, 1 - 0.1 * second)
    assert w.grad is None


def q2_4():
    """2-4：只存权重会改掉 Adam 的续训轨迹。答案 B。"""
    x = torch.tensor([[1.], [2.], [3.]], dtype=torch.float64)
    y = torch.tensor([[1.], [4.], [-2.]], dtype=torch.float64)

    def build():
        model = nn.Linear(1, 1, bias=False, dtype=x.dtype)
        nn.init.zeros_(model.weight)
        return model, torch.optim.Adam(model.parameters(), lr=0.1)

    def train(model, opt, steps):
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
    print(f"[2-4] 连续 8 步: w={ref:.8f}")
    for restore_opt in (False, True):
        model, opt = build()
        model.load_state_dict(saved["model"])
        if restore_opt:
            opt.load_state_dict(saved["optimizer"])
        w = train(model, opt, 8 - saved["step"])
        print(f"[2-4] 恢复优化器={str(restore_opt):5s}: w={w:.8f}  差={abs(ref - w):.8f}")
        assert isclose(ref, w, abs_tol=1e-12) == restore_opt


def q2_5():
    """2-5：普通张量能算梯度，但不是 Parameters。"""
    layer = Scale()
    a = layer(torch.tensor(3.))
    a.backward()
    names = [name for name, _ in layer.named_parameters()]
    print(f"[2-5] named_parameters={names}  grads={layer.param.grad.item()}, {layer.tensor.grad.item()}")
    assert names == ["param"]
    assert layer.param.grad.item() == 3. and layer.tensor.grad.item() == 1.


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    for fn in (q1_1, q1_2, q1_3, q1_4, q2_1, q2_2, q2_3, q2_4, q2_5):
        fn()
