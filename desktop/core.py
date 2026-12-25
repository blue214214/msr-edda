"""Offline data and inference. No dependency on the window or its current selection."""
import csv
import io
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent / "assets"
HOME = Path(sys.executable).parent if getattr(sys, "frozen", False) else ROOT
LABELS = ("正常", "内圈故障", "外圈故障", "滚动体故障")
CODES = ("NA", "IR", "OR", "BF")
WINDOW, STEP = 2048, 1024
RUN = "jnu_J0→J1_EDDA_s6_20261123_175219"
DEBUG_HASH = "3ed67e9303519f2ee039f08f205ef8ac31aaf823dbbe48141d2008a3f458b74a"


@dataclass(frozen=True)
class Signal:
    values: np.ndarray
    rate: float
    name: str
    source: str
    label: int | None = None
    offset: int = 0

    def __post_init__(self):
        if not np.isfinite(self.rate) or not 0 < self.rate <= 1e9:
            raise ValueError("请输入有效采样率（Hz）。")
        if len(self.values) < 4 or self.values.ndim != 1:
            raise ValueError("需要至少 4 个单通道数据点。")
        if not np.isfinite(self.values).all():
            raise ValueError("信号含有缺失值、NaN 或无穷大。")


def demo(index):
    with np.load(ASSETS / "jnu.npz", allow_pickle=False) as z:
        return Signal(z["data"][index], 50000, str(z["names"][index]),
                      "JNU · 800 r/min", index, int(z["offsets"][index]))


def hit_segment(path, segment, channel, rate):
    """Explicit channel selection for future HIT analysis, pending label mapping."""
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.ndim != 3 or not (0 <= segment < len(data) and 0 <= channel < data.shape[1]):
        raise ValueError("请核对 HIT 文件、片段和通道。")
    return Signal(data[segment, channel].astype(np.float32), rate, Path(path).name,
                  f"HIT · 片段 {segment} · 通道 {channel}")


def csv_preview(path):
    for enc in ("utf-8-sig", "gb18030"):
        try:
            with open(path, encoding=enc) as stream:
                line = next((s for s in stream if s.strip()), "")
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("请将 CSV 另存为 UTF-8 格式。")
    if not line:
        raise ValueError("文件为空。")
    sep = max(",;\t", key=line.count)
    fields = next(csv.reader([line], delimiter=sep))
    try:
        list(map(float, fields))
        header = False
    except ValueError:
        header = True
    return enc, sep, fields, header


def read_csv(path, rate, column=0, skip_header=None):
    enc, sep, fields, header = csv_preview(path)
    if not 0 <= column < len(fields):
        raise ValueError("所选列不存在。")
    skip = header if skip_header is None else skip_header
    with open(path, encoding=enc, newline="") as stream:
        if skip:
            for line in stream:
                if line.strip():
                    break
        try:
            values = np.loadtxt(stream, delimiter=sep, dtype=np.float32, usecols=column,
                                comments=None, quotechar='"', ndmin=1)
        except ValueError as exc:
            raise ValueError("该列含无效数据，请检查表头、列号或缺失值。\n" + str(exc)[:130]) from exc
    return Signal(values, rate, Path(path).name, f"本地 CSV · 第 {column+1} 列")


def spectrum(x, rate):
    x = x.astype(np.float64)
    weights = np.hanning(len(x))
    amp = np.abs(np.fft.rfft((x - x.mean()) * weights)) * (2 / weights.sum())
    amp[0] *= .5
    if len(x) % 2 == 0:
        amp[-1] *= .5
    return np.fft.rfftfreq(len(x), 1 / rate), amp


def envelope(x, y, limit=3000):
    """Keep both extrema in each bin in time order."""
    if len(y) <= limit:
        return x, y
    width = (len(y) * 2 + limit - 1) // limit
    n = len(y) // width
    blocks = y[:n*width].reshape(n, width)
    idx = np.arange(n) * width
    keep = np.sort(np.r_[idx + blocks.argmin(1), idx + blocks.argmax(1),
                         np.arange(n*width, len(y)), 0, len(y)-1])
    return x[keep], y[keep]


def load_network(path):
    import torch
    from src.models.msr_edda import MSREDDA
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    network = MSREDDA()
    state = ckpt.get("model_state", ckpt)
    # The archived JNU run predates 15ac886. Reuse today's residual block
    # with equal channel counts, retaining the original projection and keys.
    if "G.res_block_1.shortcut_norm.weight" in state or "G.res_block_1.shortcut.weight" in state:
        from src.models.backbone import MultiScaleResidualBlock
        from torch import nn
        network.G.stem = nn.Sequential(nn.Conv1d(1,64,31,2,15,bias=False),
                                       nn.GroupNorm(8,64),nn.GELU())
        for i in range(1,4):
            setattr(network.G,f"res_block_{i}",MultiScaleResidualBlock(64,64))
        network.G.proj = nn.Sequential(nn.Linear(64,256),nn.GELU())
        state = {k.replace(".shortcut_norm.", ".shortcut."):v for k,v in state.items()}
    network.load_state_dict(state, strict=True)
    if not all(torch.isfinite(t).all().item() for t in network.parameters()):
        raise ValueError("模型参数包含 NaN 或无穷大。")
    return network.eval(), ckpt.get("metrics", {})


class Engine:
    def __init__(self, path=None):
        external = HOME / "models" / "best.pt"
        self.path = Path(path) if path else (external if external.exists() else ASSETS / "best.pt")
        self.version = sha256(self.path.read_bytes()).hexdigest()
        self.debug = self.version == DEBUG_HASH
        self.status = "调试权重  ·  仅训练 1 轮" if self.debug else "外部权重  ·  未核验"
        self.model = None

    @classmethod
    def checked(cls, path):
        """Validate a candidate before the UI replaces the current engine."""
        try:
            candidate = cls(path)
            candidate.predict(demo(0), 0, WINDOW)
            return candidate
        except Exception as exc:
            raise ValueError(f"未切换模型，已保留当前权重。请检查四分类 MSR-EDDA 文件。\n{str(exc)[:260]}") from exc

    @staticmethod
    def windows(signal, start, stop):
        if signal.source.startswith("HIT"):
            raise ValueError("尚未接入匹配的 HIT 模型。")
        if not 0 <= start < stop <= len(signal.values) or stop-start < WINDOW:
            raise ValueError("请选择至少 2,048 个采样点进行诊断。")
        x = signal.values[start:stop]
        if x.min() == x.max():
            raise ValueError("所选区间为恒定信号，请重新选择。")
        from src.data.datasets import slice_signal, zscore_per_window
        return zscore_per_window(slice_signal(x, WINDOW, STEP))

    def predict(self, signal, start, stop, progress=None):
        windows = self.windows(signal,start,stop)
        return self.predict_windows(windows,start,stop,progress)

    def predict_windows(self, windows, start, stop, progress=None):
        import torch
        if self.model is None:
            data = self.path.read_bytes()
            if sha256(data).hexdigest() != self.version:
                raise ValueError("权重已变更，请重启软件。")
            self.model, _ = load_network(io.BytesIO(data))
        probs, uncertainty = [], []
        for i in range(0, len(windows), 32):
            batch = torch.from_numpy(windows[i:i+32, None, :])
            out = self.model.predict(batch, head_idx=0)
            if (tuple(out["prob"].shape) != (len(batch), 4) or out["u"].numel() != len(batch)
                or not torch.allclose(out["prob"].sum(dim=1), torch.ones(len(batch)))
                or not torch.all((out["prob"] >= 0) & (out["prob"] <= 1))
                or not torch.all((out["u"] >= 0) & (out["u"] <= 1))):
                raise ValueError("分类概率或不确定性无效。")
            probs.append(out["prob"].numpy())
            uncertainty.append(out["u"].numpy())
            if progress:
                progress(min(i+32, len(windows)), len(windows))
        p = np.concatenate(probs).mean(axis=0, dtype=np.float64)
        u = float(np.concatenate(uncertainty).mean(dtype=np.float64))
        if not np.isfinite(p).all() or not np.isclose(p.sum(), 1) or not 0 <= u <= 1:
            raise ValueError("模型输出异常，请检查输入与权重。")
        return dict(start=start, stop=stop, pred=int(p.argmax()), prob=p.tolist(), u=u,
                    windows=len(windows), time=datetime.now().astimezone().isoformat(timespec="seconds"),
                    version=self.version, status=self.status)


def experiment():
    return json.loads((ASSETS / "experiment.json").read_text(encoding="utf-8"))
