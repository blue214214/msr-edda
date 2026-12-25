"""
M3 诊断脚本: 逐类召回 / 混淆矩阵 / 置信度分布

只做推理, 不修改任何训练代码, 不写回 run 目录。

用法 (必须在 msr-edda 目录下执行):
    python tools/diagnose_run.py "runs/jnu_J0→J1_EDDA_s0_20261202_174333" --src 0 --tgt 1

输出三段 (src_val / src_test / tgt_test) × 两个证据头, 每段包含:
    样本数 / Acc / Macro-F1 / ECE / 平均置信度 / 平均不确定性 u
    逐类召回表 (样本数, 召回, 平均置信度, 平均 u)
    混淆矩阵 (行=真实, 列=预测)
    每类错判去向 (错判数量, 主要流向, 这些错判的平均置信度)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.jnu_loader import build_transfer_task
from src.metrics import expected_calibration_error, per_class_recall
from src.models.msr_edda import MSREDDA
from src.utils import load_checkpoint, load_config


def evaluate(model, dataset, head_idx, device, batch_size=64):
    """对单个数据集做推理, 返回 prob / label / u"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs, labels, uncs = [], [], []
    for x, y in loader:
        # BearingDataset 已自带通道维: (B, 1, window)
        out = model.predict(x.to(device), head_idx=head_idx)
        probs.append(out["prob"].cpu().numpy())
        uncs.append(out["u"].cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(uncs)


def report(tag, prob, y, u, num_classes, class_names):
    pred = prob.argmax(axis=1)
    conf = prob.max(axis=1)
    acc = float((pred == y).mean())
    f1 = f1_score(y, pred, average="macro", zero_division=0)
    recalls = per_class_recall(y, pred, num_classes)
    ece = expected_calibration_error(prob, y)

    print(f"\n===== {tag} =====")
    print(f"  样本数 {len(y)} | Acc {acc:.4f} | Macro-F1 {f1:.4f} | ECE {ece:.4f}")
    print(f"  平均置信度 {conf.mean():.4f} | 平均不确定性 u {u.mean():.4f}")

    print(f"  {'类别':<6}{'样本':>7}{'召回':>9}{'平均置信':>11}{'平均u':>9}")
    for c in range(num_classes):
        mask = y == c
        if mask.sum() == 0:
            continue
        print(f"  {class_names[c]:<6}{int(mask.sum()):>7}{recalls[c]:>9.4f}"
              f"{conf[mask].mean():>11.4f}{u[mask].mean():>9.4f}")

    cm = confusion_matrix(y, pred, labels=list(range(num_classes)))
    print("  混淆矩阵 (行=真实, 列=预测):")
    print("        " + "".join(f"{name:>8}" for name in class_names))
    for c in range(num_classes):
        print(f"  {class_names[c]:<6}" + "".join(f"{int(v):>8}" for v in cm[c]))

    for c in range(num_classes):
        mask = (y == c) & (pred != c)
        if mask.sum() == 0:
            continue
        wrong = np.bincount(pred[mask], minlength=num_classes)
        worst = int(wrong.argmax())
        print(f"  {class_names[c]} 错判 {int(mask.sum())} 个, "
              f"其中 {int(wrong[worst])} 个被判成 {class_names[worst]}, "
              f"这些错判的平均置信度 {conf[mask].mean():.4f}")


def main():
    parser = argparse.ArgumentParser(description="M3 逐类诊断")
    parser.add_argument("run_dir", type=str, help="run 目录, 需含 best.pt 与 config.yaml")
    parser.add_argument("--src", type=int, default=0, help="源域工况 0/1/2")
    parser.add_argument("--tgt", type=int, default=1, help="目标域工况 0/1/2")
    parser.add_argument("--ckpt", type=str, default="best.pt", help="权重文件名")
    parser.add_argument("--device", type=str, default=None, help="cpu / cuda, 默认自动")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not (run_dir / args.ckpt).exists():
        raise FileNotFoundError(f"找不到权重: {run_dir / args.ckpt}")

    cfg = load_config(run_dir / "config.yaml")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = cfg["model"]["num_classes"]
    class_names = cfg.get("data", {}).get("class_names") or [f"C{i}" for i in range(num_classes)]

    print(f"[诊断] run   = {run_dir.name}")
    print(f"[诊断] device= {device} | classes = {class_names}")

    model = MSREDDA(
        num_classes=num_classes,
        feature_dim=cfg["model"]["feature_dim"],
        head_hidden=cfg["model"]["head_hidden"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    epoch, _ = load_checkpoint(str(run_dir / args.ckpt), model, device=device)
    print(f"[诊断] 已加载 {args.ckpt} (epoch={epoch})")

    task = build_transfer_task(
        data_dir=cfg["data"]["root"],
        src_cond=args.src,
        tgt_cond=args.tgt,
        window=cfg["data"]["window"],
        stride=cfg["data"]["stride"],
        adapt_ratio=cfg["data"]["adapt_ratio"],
        normalize=cfg["data"]["norm"] == "per_window",
    )

    for split in ["src_val", "src_test", "tgt_test"]:
        dataset = task.get(split)
        if dataset is None or len(dataset) == 0:
            print(f"\n[跳过] {split} 为空")
            continue
        for head_idx in (0, 1):
            prob, y, u = evaluate(model, dataset, head_idx, device)
            report(f"{split} / head{head_idx + 1}", prob, y, u, num_classes, class_names)


if __name__ == "__main__":
    main()
