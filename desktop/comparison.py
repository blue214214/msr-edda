"""Comparison of predictions on the same ordered test set, independent of live inference."""
import json
from pathlib import Path
import tkinter as tk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from desktop.plots import BG, PANEL, FG, MUTED, EDGE, BLUE, GOLD, CYAN
from desktop.core import CODES


def evaluate(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return score(raw)


def score(raw):
    y = np.asarray(raw["y_true"])
    if y.ndim != 1 or len(y)<1 or y.dtype.kind not in "iu" or not np.isin(y, range(4)).all():
        raise ValueError("y_true 需要为 0 至 3 的一维整数数组。")
    if not isinstance(raw["models"], dict) or not 1 <= len(raw["models"]) <= 8:
        raise ValueError("models 需要包含 1 至 8 组预测。")
    rows = []
    for name, values in raw["models"].items():
        p = np.asarray(values, dtype=float)
        if not name.strip() or len(name)>30 or p.shape != (len(y),4) or not (
            np.all((0<=p)&(p<=1)) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
        ):
            raise ValueError(f"{name} 需要提供与标签对应的四列概率，每行之和为 1。")
        pred = p.argmax(axis=1)
        cm = np.zeros((4,4), dtype=int)
        np.add.at(cm,(y,pred),1)
        f1 = (2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)).mean()
        # Keep high-confidence samples first. Threshold ties are admitted together.
        confidence = p.max(1)
        order = np.argsort(-confidence)
        ends = np.r_[np.flatnonzero(np.diff(confidence[order])), len(y)-1]
        coverage = (ends+1)/len(y)
        risk = np.cumsum((y!=pred)[order])[ends]/(ends+1)
        rows.append((name,cm.trace()/len(y),f1,cm,coverage,risk))
    return rows


def show(root, path):
    show_rows(root,evaluate(path),Path(path).name)


def show_rows(root, rows, title):
    d = tk.Toplevel(root, bg=BG)
    d.title("模型评测对比  ·  "+title)
    d.geometry("920x580")
    d.minsize(760,470)
    tk.Label(d,text="外部评测    /    点击方法查看混淆矩阵     ·     风险曲线按最高类别概率降序保留样本",
             bg=PANEL,fg=FG,font=("Microsoft YaHei UI",-15),pady=10).pack(fill="x")
    fig = Figure(facecolor=BG,figsize=(8,3))
    canvas = FigureCanvasTkAgg(fig, master=d)
    palette = (BLUE,CYAN,GOLD,"#734fc6","#b72d5c","#297c43","#b54a25","#526673")
    def draw(index):
        fig.clear()
        left,right = fig.subplots(1,2)
        fig.subplots_adjust(bottom=.2,top=.88,wspace=.32,left=.09,right=.95)
        for ax in [left,right]:
            ax.set_facecolor(PANEL)
            ax.tick_params(colors=MUTED)
            for s in ax.spines.values():
                s.set_color(EDGE)
        name,_,_,cm,_,_=rows[index]
        left.imshow(cm,cmap="Blues",vmin=0)
        left.set_xticks(range(4),CODES)
        left.set_yticks(range(4),CODES)
        left.set_xlabel("Predicted",color=FG)
        left.set_ylabel("True",color=FG)
        left.set_title("Confusion matrix",color=FG)
        for (i,j),v in np.ndenumerate(cm):
            left.text(j,i,str(v),ha="center",va="center",color=PANEL if v>.55*cm.max() else FG)
        right.set(xlim=(0,1.01),ylim=(-.01,1.01))
        right.grid(color=EDGE)
        right.set_title("Risk / Coverage",color=FG)
        right.set_xlabel("Coverage", color=FG)
        right.set_ylabel("Error rate", color=FG)
        for i,(_,_,_,_,cov,risk) in enumerate(rows):
            right.plot(cov,risk,color=palette[i],marker="." if len(cov)<50 else None,
                       linewidth=2 if i==index else 1,alpha=1 if i==index else .65)
        canvas.draw_idle()
        for i,w in enumerate(buttons):
            w.config(bg=EDGE if i==index else PANEL)
    buttons=[]
    for i,(name,acc,f1,*_) in enumerate(rows):
        w=tk.Button(d,text=f"{name}      准确率 {acc:.2%}      Macro-F1 {f1:.4f}",
                    font=("Microsoft YaHei UI",-14),fg=palette[i],bg=PANEL,bd=0,anchor="w",
                    padx=20,cursor="hand2",command=lambda i=i:draw(i))
        w.pack(fill="x")
        buttons.append(w)
    canvas.get_tk_widget().pack(fill="both",expand=True)
    draw(0)
