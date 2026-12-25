"""
tools/plot_metrics.py
从 runs/<run>/metrics.csv 绘制训练曲线 (损失分量 / 域对齐 / 证据与不确定性 / 指标)

用法:
    python tools/plot_metrics.py                       # 自动选择 runs/ 下最新一次
    python tools/plot_metrics.py runs/jnu_J0→J1_EDDA_s0_20261202_094534
    python tools/plot_metrics.py runs/<run>/metrics.csv --out curves.png
    python tools/plot_metrics.py runs/<run> --show      # 画完直接弹窗

默认把图保存到 <run 目录>/curves.png。
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"


def resolve_csv(target: str) -> Path:
    """把用户输入解析成 metrics.csv 的路径"""
    if target is None:
        candidates = sorted(
            (d for d in RUNS_DIR.iterdir() if (d / "metrics.csv").exists()),
            key=lambda d: d.name,
        ) if RUNS_DIR.exists() else []
        if not candidates:
            sys.exit(f"[plot] {RUNS_DIR} 下没有找到任何 metrics.csv")
        return candidates[-1] / "metrics.csv"

    p = Path(target)
    if not p.is_absolute():
        p = (Path.cwd() / p) if (Path.cwd() / p).exists() else (ROOT / p)
    if p.is_dir():
        p = p / "metrics.csv"
    if not p.exists():
        sys.exit(f"[plot] 文件不存在: {p}")
    return p


def _pick(df: pd.DataFrame, names: list) -> list:
    """只保留 DataFrame 中真实存在的列"""
    return [n for n in names if n in df.columns]


def _plot_panel(ax, df, cols, title, ylabel, logy=False):
    """在指定子图上画若干列"""
    x = df["epoch"] if "epoch" in df.columns else df.index
    if not cols:
        ax.text(0.5, 0.5, "no data", ha="center", va="center",
                transform=ax.transAxes, color="gray")
    for c in cols:
        ax.plot(x, df[c], label=c, linewidth=1.4)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    if logy and cols:
        ax.set_yscale("log")
    if cols:
        ax.legend(fontsize=8)


def make_plot(csv_path: Path, out_path: Path, show: bool = False) -> Path:
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(csv_path)
    if df.empty:
        sys.exit(f"[plot] {csv_path} 没有数据行")

    # 损失分量: loss_total 之外任何以 loss 开头的列都会自动画进来
    loss_cols = _pick(df, ["loss_total"] + [c for c in df.columns
                                            if c.startswith("loss") and c != "loss_total"])

    fig, axes = plt.subplots(3, 2, figsize=(13, 11))

    _plot_panel(axes[0][0], df, loss_cols, "Loss", "value")
    _plot_panel(axes[0][1], df, _pick(df, ["d_e"]), "Evidence discrepancy d_e", "d_e")

    _plot_panel(axes[1][0], df,
                _pick(df, ["mean_S_src", "mean_S_tgt"]),
                "Total evidence", "S")
    _plot_panel(axes[1][1], df,
                _pick(df, ["mean_u_src", "mean_u_tgt"]),
                "Uncertainty", "u")

    _plot_panel(axes[2][0], df,
                _pick(df, ["acc_src_head1", "acc_src_head2"]),
                "Source accuracy (train)", "acc")
    _plot_panel(axes[2][1], df,
                _pick(df, ["val_Acc", "val_Macro-F1", "val_ECE",
                           "val_ErrDet-AUROC", "val_AURC"]),
                "Validation metrics (val_*)", "value")

    # 学习率单独画在损失图上 (共用 x 轴, 右侧刻度)
    if "lr_G" in df.columns and loss_cols:
        ax_lr = axes[0][0].twinx()
        x = df["epoch"] if "epoch" in df.columns else df.index
        ax_lr.plot(x, df["lr_G"], color="gray", linestyle="--",
                   linewidth=1.0, label="lr_G")
        ax_lr.set_ylabel("lr_G")
        ax_lr.legend(fontsize=8, loc="upper right")

    fig.suptitle(f"{csv_path.parent.name}  ({len(df)} epochs)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)

    # 终端摘要
    last = df.iloc[-1]
    print(f"[plot] 数据: {csv_path}")
    print(f"[plot] 图已保存: {out_path}")
    print(f"[plot] 共 {len(df)} 个 epoch")
    if "loss_total" in df.columns:
        best_i = df["loss_total"].idxmin()
        print(f"[plot] loss_total: 首轮 {df['loss_total'].iloc[0]:.4f} -> "
              f"末轮 {last['loss_total']:.4f} (最低 {df['loss_total'].min():.4f} "
              f"@ epoch {df.loc[best_i, 'epoch'] if 'epoch' in df.columns else best_i})")
    if "val_Acc" in df.columns:
        best_acc = df["val_Acc"].idxmax()
        ep = df.loc[best_acc, "epoch"] if "epoch" in df.columns else best_acc
        print(f"[plot] val_Acc 最高 {df['val_Acc'].max():.4f} @ epoch {ep}")

    missing = [c for c in ["loss1_edl", "loss1_mmd", "loss1_cdan", "loss1_coral",
                           "loss1_agree", "loss2_adv", "loss3_disc",
                           "loss3_unc", "loss3_bal"] if c not in df.columns]
    if missing:
        print(f"[plot] 注意: 缺少损失分量列 {missing}, 损失图只画出了总损失。")
        print("[plot]       engine.fit 目前未把这些分量写入 CSV, 需要补 fieldnames。")

    return out_path


def main():
    parser = argparse.ArgumentParser(description="绘制 MSR-EDDA 训练曲线")
    parser.add_argument("target", nargs="?", default=None,
                        help="run 目录或 metrics.csv 路径 (默认取 runs/ 下最新一次)")
    parser.add_argument("--out", type=str, default=None,
                        help="输出图片路径 (默认 <run 目录>/curves.png)")
    parser.add_argument("--show", action="store_true",
                        help="保存后弹窗显示")
    args = parser.parse_args()

    csv_path = resolve_csv(args.target)
    out_path = Path(args.out) if args.out else csv_path.parent / "curves.png"
    make_plot(csv_path, out_path, args.show)


if __name__ == "__main__":
    main()
