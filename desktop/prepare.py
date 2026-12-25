"""Build a small, auditable resource set from the designated local training run."""
import csv
import hashlib
import json
from math import sin, cos, tau
import shutil

import numpy as np
from PIL import Image, ImageDraw
import torch

from desktop.core import ASSETS, ROOT, RUN, DEBUG_HASH, load_network
from desktop import baselines
from src.data.datasets import slice_signal, zscore_per_window


def bearing():
    im = Image.new("RGBA", (512, 512))
    pen = ImageDraw.Draw(im)
    def circle(x, y, radius, color):
        pen.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)
    for radius, color in [(252, "#53d7ff"), (222, "#0a263e"), (124, "#59bcff"), (93, "#102237")]:
        circle(256, 256, radius, color)
    for i in range(10):
        x = 256+172*cos(i*tau/10)
        y = 256+172*sin(i*tau/10)
        circle(x, y, 40, "#4b9def")
        circle(x-4, y-6, 33, "#97eaff")
    pen.line([(180,256),(224,256),(246,203),(274,310),(294,256),(333,256)], "#e0faff", 17)
    im.save(ASSETS / "app.ico", sizes=[(n,n) for n in (16,24,32,48,64,128,256)])
    im.resize((120,120), Image.Resampling.LANCZOS).save(ASSETS / "bearing.png")


def main():
    ASSETS.mkdir(exist_ok=True)
    run = ROOT / "runs" / RUN
    pt = run / "best.pt"
    if hashlib.sha256(pt.read_bytes()).hexdigest() != DEBUG_HASH:
        raise ValueError("调试权重与指定实验不一致")
    model, metrics = load_network(pt)
    with (run / "metrics.csv").open() as f:
        row, = csv.DictReader(f)
    for key, value in metrics.items():
        assert np.isclose(value, float(row["val_"+key]))
    names = ["n800_3_2.csv", "ib800_2.csv", "ob800_2.csv", "tb800_2.csv"]
    data, offsets = [], []
    cm = np.zeros((4,4), dtype=int)
    for i, name in enumerate(names):
        x = np.loadtxt(ROOT / "data" / "JNU" / name, dtype=np.float32)
        data.append(x[-16384:])
        offsets.append(len(x)-len(data[-1]))
        # Reproduce this run's test split, including the final tail window.
        w = slice_signal(x, 2048, 250000)
        batch = torch.from_numpy(zscore_per_window(w[int(.7*len(w)):])[:, None, :])
        pred = model.predict(batch)["pred"].numpy()
        cm[i] = np.bincount(pred, minlength=4)
    assert np.isclose(cm.trace()/cm.sum(), metrics["Acc"])
    print(cm, metrics)
    np.savez_compressed(ASSETS/"jnu.npz", names=names, data=data, offsets=offsets)
    payload = dict(run=RUN, metrics=metrics, confusion=cm.tolist())
    (ASSETS/"experiment.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    shutil.copyfile(pt, ASSETS/"best.pt")
    bearing()
    baselines.train()


if __name__ == "__main__":
    main()
