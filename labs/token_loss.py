"""词元级损失的加权演示：序列不等长时，“每条序列等权”与“每个词元等权”不是同一个目标。

和 task01 的实验一完全同构，只是把“批”换成“序列”、把“样本”换成“词元”。
运行：python labs/token_loss.py
"""

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(87)

vocab = 8
seqs = [torch.tensor([1, 2, 3]), torch.tensor([4, 5])]  # 长度 3 和 2，预测 loss 有 2 和 1 个
emb = nn.Embedding(vocab, 4)
head = nn.Linear(4, vocab)


def losses(seq):
    """预测下一个词元：输入 seq[:-1]，目标 seq[1:]，返回每个位置的交叉熵。"""
    return F.cross_entropy(head(emb(seq[:-1])), seq[1:], reduction="none")


def grads(build):
    for p in (emb.weight, head.weight, head.bias):
        p.grad = None
    loss = build()
    loss.backward()
    return loss.item(), torch.cat([p.grad.reshape(-1) for p in (emb.weight, head.weight, head.bias)])


n = [len(s) - 1 for s in seqs]
total = sum(n)

# ① 每条序列算平均，再对序列取平均（把每条序列当作一个等权的“批”）
# ② 所有有效词元一起平均（正确目标）
# ③ 每条序列按自己的词元数加权：sum_b（n_b / N × 序列均值）
v_seq, g_seq = grads(lambda: sum(losses(s).mean() for s in seqs) / len(seqs))
v_tok, g_tok = grads(lambda: torch.cat([losses(s) for s in seqs]).mean())
v_fix, g_fix = grads(lambda: sum(losses(s).mean() * len(s[:-1]) for s in seqs) / total)

cos = F.cosine_similarity(g_seq, g_tok, dim=0).item()
print(f"每条序列的 loss 数: {n}，总词元: {total}")
print(f"序列等权 loss={v_seq:.6f}  词元等权 loss={v_tok:.6f}  加权修正 loss={v_fix:.6f}")
print(f"梯度范数: 序列等权 {g_seq.norm():.6f}  词元等权 {g_tok.norm():.6f}")
print(f"两者余弦: {cos:+.6f}  相对差: {(g_seq - g_tok).norm() / g_tok.norm():.2%}")
print(f"③ 与 ② 的最大绝对差: {(g_fix - g_tok).abs().max().item():.3e}")

assert torch.allclose(g_fix, g_tok, rtol=0, atol=1e-12)
assert (g_seq - g_tok).norm() > 0.05 * g_tok.norm()
