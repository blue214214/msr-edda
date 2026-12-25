"""Source-only spectral classifiers, fitted without 800 r/min samples."""
import numpy as np

from desktop.core import ROOT, ASSETS, WINDOW, STEP

FILE = ASSETS / "spectral.npz"
METHODS = ("FFT · 逻辑回归", "FFT · 5 近邻")


def features(windows):
    # 1,024 positive frequency bins grouped into 32 contiguous bands.
    z = np.fft.rfft(windows * np.hanning(WINDOW), axis=1)[:, 1:]
    energy = (np.abs(z)**2).reshape(len(z), 32, 32).sum(axis=2)
    return np.log(energy + 1e-9)


def softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def train():
    from src.data.datasets import slice_signal, zscore_per_window
    samples = []
    for filename in ("n600_3_2.csv", "ib600_2.csv", "ob600_2.csv", "tb600_2.csv"):
        raw = np.loadtxt(ROOT / "data" / "JNU" / filename, dtype=np.float32)
        # Same source training boundary as build_transfer_task at adapt_ratio=.7.
        x = raw[:int(len(raw)*.7*.9)]
        samples.append(features(zscore_per_window(slice_signal(x, WINDOW, STEP))))
    # Equalize class representation by uniform thinning, without shuffling.
    n = min(map(len, samples))
    x = np.vstack([v[np.linspace(0, len(v)-1, n, dtype=int)] for v in samples])
    mean, std = x.mean(0), np.maximum(x.std(0), 1e-8)
    x = (x-mean)/std
    labels = np.repeat(np.arange(4), n)
    y = np.eye(4)[labels]
    design = np.column_stack([x, np.ones(len(x))])
    weights = np.zeros((design.shape[1],4))
    for _ in range(400):
        grad = design.T @ (softmax(design @ weights)-y) / len(y)
        grad[:-1] += .01 * weights[:-1]
        weights -= .1 * grad
    ASSETS.mkdir(exist_ok=True)
    np.savez_compressed(FILE, mean=mean, std=std, x=x, labels=labels, weights=weights)
    print(f"JNU 600 r/min: {n} windows/class, {len(x)} total")


def predict(windows):
    with np.load(FILE, allow_pickle=False) as data:
        ref, labels = data["x"], data["labels"]
        z = (features(windows)-data["mean"])/data["std"]
        lr = softmax(np.column_stack([z, np.ones(len(z))]) @ data["weights"])
        ref_norm = (ref*ref).sum(1)
        votes = np.zeros(4)
        for i in range(0,len(z),128):
            distances = ref_norm - 2*z[i:i+128] @ ref.T
            near = np.argpartition(distances,4,axis=1)[:,:5]
            votes += np.bincount(labels[near].ravel(),minlength=4)
        return lr.mean(axis=0), votes/(5*len(z))


if __name__ == "__main__":
    train()
