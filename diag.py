"""诊断 JNU 数据 + 训练问题"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from src.data.jnu_loader import build_transfer_task
from collections import Counter

# 用法: python diag.py [工况] [epoch数]   工况 0/1/2 = 600/800/1000 r/min
cond = int(sys.argv[1]) if len(sys.argv) > 1 else 0
n_epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 20

task = build_transfer_task(
    "data/JNU", cond, cond,
    window=2048, stride=1024, adapt_ratio=0.7, normalize=True,
)

print("\n=== 数据集分布 ===")
for name, ds in [("src_train", task["src_train"]),
                 ("tgt_adapt", task["tgt_adapt"]),
                 ("src_test", task["src_test"]),
                 ("tgt_test", task["tgt_test"])]:
    labels = []
    for x, y in ds:
        labels.append(y.item())
    c = Counter(labels)
    print(f"  {name}: {len(labels)} 窗口 | 分布={dict(sorted(c.items()))}")
    print(f"    x.shape={x.shape}, x.dtype={x.dtype}, x.range=[{x.min():.3f}, {x.max():.3f}]")

# ── 训练单域 sanity check ──
print(f"\n=== 单域 Sanity Check ({n_epochs} epochs, Adam, lr=1e-3) ===")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from src.models.backbone import MSResCNN
from src.models.heads import EvidenceHead
from src.losses import edl_loss
from src.metrics import compute_all_metrics

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

# 只用源域训练
train_loader = DataLoader(task["src_train"], batch_size=64, shuffle=True, drop_last=False)
# 源域 test 做验证
test_loader = DataLoader(task["src_test"], batch_size=64, shuffle=False)

class SimpleClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.G = MSResCNN(feature_dim=256)
        self.head = EvidenceHead(d_in=256, num_classes=4, hidden=128, p_drop=0.2)
    def forward(self, x):
        return self.head(self.G(x))

model = SimpleClassifier().to(device)
opt = optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(n_epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        h = model(x)
        loss = edl_loss(h["alpha"], y, kl_coeff=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item() * x.size(0)
        correct += (h["p"].argmax(1) == y).sum().item()
        total += x.size(0)

    # 验证: 用统一指标函数, M2 验收需要 Acc 与 ECE
    model.eval()
    with torch.no_grad():
        probs, us, ys = [], [], []
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            h = model(x)
            probs.append(h["p"].cpu().numpy())
            us.append(h["u"].squeeze(1).cpu().numpy())
            ys.append(y.cpu().numpy())

    m = compute_all_metrics(np.concatenate(probs),
                            np.concatenate(us),
                            np.concatenate(ys))

    tr_acc = correct / total
    print(f"  Epoch {epoch:2d}: train_loss={total_loss/total:.3f}  train_acc={tr_acc:.3f}  "
          f"src_test_acc={m['Acc']:.3f}  ECE={m['ECE']:.4f}")

# ── M2 验收判定 ──
print("\n=== M2 验收指标 (单域闭集 J%d, 目标=源域留出段) ===" % cond)
print(f"  Acc          = {m['Acc']:.4f}   (要求 >= 0.98)")
print(f"  Macro-F1     = {m['Macro-F1']:.4f}")
print(f"  ECE          = {m['ECE']:.4f}   (要求 < 0.05)")
print(f"  Brier        = {m['Brier']:.4f}")
print(f"  NLL          = {m['NLL']:.4f}")
print(f"  ErrDet-AUROC = {m['ErrDet-AUROC']:.4f}")
print(f"  AURC         = {m['AURC']:.4f}")
passed = (m["Acc"] >= 0.98) and (m["ECE"] < 0.05)
print(f"  结论: {'PASS ✓ M2 通过, 可进入 M3' if passed else 'FAIL ✗ 见下方排查'}")
if not passed:
    if m["Acc"] < 0.98:
        print("  - Acc 未达标: 先查数据管线 (标签映射 / 归一化 / 划分), 再考虑加 epoch")
    if m["ECE"] >= 0.05:
        print("  - ECE 未达标: 模型过度自信, 多半是训练不足或 KL 系数偏低, 先加 epoch")
