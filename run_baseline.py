"""快速跨域基线: J0→J1, 50 epoch, Adam, 看目标域精度"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import torch
import numpy as np
from torch.utils.data import DataLoader
from src.utils import load_config, merge_configs, set_seed, make_run_dir, save_config_snapshot, count_parameters
from src.data.jnu_loader import build_transfer_task
from src.data.datasets import make_paired_loaders
from src.models.msr_edda import MSREDDA
from src.engine import Trainer

# 配置
cfg = merge_configs(load_config("configs/base.yaml"), load_config("configs/jnu.yaml"))
cfg["train"]["epochs"] = 50
cfg["train"]["optimizer"] = "adam"
cfg["train"]["lr"] = 1e-3
set_seed(0, True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}, model params: ", end="")

# 数据
task = build_transfer_task("data/JNU", 0, 1, window=2048, stride=1024, adapt_ratio=0.7)
src_loader, tgt_loader = make_paired_loaders(task["src_train"], task["tgt_adapt"], batch_size=64, seed=0)
val_loader = DataLoader(task["src_val"], batch_size=64, shuffle=False)
test_loader = DataLoader(task["tgt_test"], batch_size=64, shuffle=False)
src_test_loader = DataLoader(task["src_test"], batch_size=64, shuffle=False)

# 模型
model = MSREDDA(num_classes=4).to(device)
print(f"{count_parameters(model):,}")

# 训练
trainer = Trainer(model, cfg, device)
run_dir = make_run_dir("jnu", "J0→J1", "EDDA-v2", 0, root="runs")
save_config_snapshot(cfg, run_dir)

print(f"\nRun dir: {run_dir}")
print(f"JNU 600rpm → 800rpm (inductive 70/30)")
print(f"src_train={len(task['src_train'])}  tgt_adapt={len(task['tgt_adapt'])}  tgt_test={len(task['tgt_test'])}")
print(f"Optimizer: {cfg['train']['optimizer']}  lr={cfg['train']['lr']}  epochs={cfg['train']['epochs']}")
print()

result = trainer.fit(src_loader, tgt_loader, val_loader, test_loader, run_dir)

print(f"\n[源域测试] 验证一下单域精度:")
trainer.model.eval()
from src.metrics import compute_all_metrics
with torch.no_grad():
    all_p, all_u, all_y = [], [], []
    for x, y in src_test_loader:
        x = x.to(device)
        h = trainer.model.C1(trainer.model.G(x))
        all_p.append(h["p"].cpu().numpy())
        all_u.append(h["u"].squeeze(1).cpu().numpy())
        all_y.append(y.numpy())
    p = np.concatenate(all_p); u = np.concatenate(all_u); y = np.concatenate(all_y)
    m = compute_all_metrics(p, u, y)
    print(f"  src_test Acc={m['Acc']:.4f}  Macro-F1={m['Macro-F1']:.4f}")
    print(f"  tgt_test Acc={result['test_metrics']['Acc']:.4f}")
    print(f"  delta (src - tgt) = {m['Acc'] - result['test_metrics']['Acc']:.4f}")
