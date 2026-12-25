"""Side-by-side predictions with shared preprocessing and optional ground truth."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from tkinter import filedialog

import numpy as np

from desktop import core, baselines, comparison
from desktop.widgets import (Button, Meter, card, label, row, box, line, PANEL, TINT,
                             SOFT, BLUE, FG, MUTED, BORDER, ACCENT)


def run(engine, paths, signal, start, stop, batch=False):
    engines = [engine]
    for path in paths:
        candidate = core.Engine.checked(path)
        if any(candidate.version==item.version for item in engines):
            raise ValueError("权重与已选模型重复，请选择不同文件。")
        engines.append(candidate)
    versions = {f"MSR-EDDA · {e.version[:8]}": e.version for e in engines}
    statuses = {name:e.status for name,e in zip(versions,engines)}
    spectral_id = sha256(baselines.FILE.read_bytes()).hexdigest()
    for name in baselines.METHODS:
        versions[name] = spectral_id
        statuses[name] = "JNU 600 r/min 源域基线"
    inputs = [(s,0,len(s.values)) for s in map(core.demo,range(4))] if batch else [(signal,start,stop)]
    report = dict(time=datetime.now().astimezone().isoformat(timespec="seconds"),
                  scope="demo" if batch else "selection", labels=core.LABELS, inputs=[],
                  versions=versions, status=statuses, models={k:[] for k in versions},
                  uncertainty={k:[] for k in versions}, window=core.WINDOW, stride=core.STEP,
                  note="仅供演示。模型训练协议不同，分数未经校准。传统模型无证据不确定性。")
    if batch:
        report["y_true"] = [s.label for s,_,_ in inputs]
    for s,a,b in inputs:
        windows = core.Engine.windows(s,a,b)
        report["inputs"].append(dict(file=s.name, source=s.source, rate=s.rate, start=a,
                                     stop=b, offset=s.offset, reference=s.label, windows=len(windows)))
        for name,model in zip(versions,engines):
            result = model.predict_windows(windows,a,b)
            report["models"][name].append(result["prob"])
            report["uncertainty"][name].append(result["u"])
        for name,p in zip(baselines.METHODS,baselines.predict(windows)):
            if not np.isfinite(p).all() or not np.isclose(p.sum(),1):
                raise ValueError("频谱模型输出无效，请检查输入。")
            report["models"][name].append(p.tolist())
            report["uncertainty"][name].append(None)
    if batch:
        report["metrics"] = {name:dict(accuracy=float(acc),macro_f1=float(f1),confusion=cm.tolist())
                             for name,acc,f1,cm,*_ in comparison.score(report)}
    return report


class ComparisonPage:
    def __init__(self, app, parent):
        self.app = app
        self.paths = ()
        self.result = None
        self.batch = False
        self.panel = card(parent)
        self.panel.pack(expand=True,fill="both")
        pad = app.gap
        header = row(self.panel,(pad,10),22)
        label(header,"模型对比",20,FG,True).pack(side="left",padx=(0,24))
        self.modes=[]
        for i,title in enumerate(("当前选区","JNU 四段样本")):
            btn=Button(header,title,lambda i=i:self.mode(bool(i)),SOFT,FG,14,bold=True)
            btn.pack(side="left",padx=3)
            self.modes.append(btn)
        self.go=Button(header,"运行对比",self.start,ACCENT,PANEL,14,icon="\ue768",width=143,bold=True)
        self.go.pack(side="right")
        self.export=Button(header,"导出 JSON",self.save,PANEL,BLUE,14,icon="\ue896",outline=BORDER)
        self.export.pack(side="right",padx=10)
        line(self.panel)
        context=card(self.panel,SOFT,14)
        context.pack(fill="x",padx=22,pady=(pad,8))
        self.add=Button(context,"选择额外权重",self.select,PANEL,BLUE,13,icon="\ue710",outline=BORDER)
        self.add.pack(side="right",padx=12)
        self.clear=Button(context,"清除",lambda:self.set_paths(()),SOFT,BLUE,13,width=60)
        self.clear.pack(side="right")
        self.source=label(context,"",15,FG,True)
        self.source.pack(anchor="w",padx=16,pady=(11,4))
        self.selection=label(context,"",13,MUTED)
        self.selection.pack(anchor="w",padx=16,pady=(0,11))
        self.summary=label(self.panel,"",14,BLUE,True)
        self.summary.pack(anchor="w",padx=25,pady=(5,9))
        self.table=box(self.panel)
        self.table.pack(fill="both",expand=True,padx=22)
        bottom=box(self.panel)
        bottom.pack(fill="x",side="bottom",padx=24,pady=pad)
        self.more=Button(bottom,"混淆矩阵与风险曲线",self.details,TINT,BLUE,13)
        self.more.pack(side="right")
        label(bottom,"频谱基线仅用 600 r/min 源域训练。各模型训练条件不同，结果仅供演示。",13,MUTED).pack(anchor="w")
        self.note=label(bottom,"",13,MUTED)
        self.note.pack(anchor="w",pady=(3,0))
        self.mode(False)

    def mode(self,batch):
        self.batch=batch
        for i,b in enumerate(self.modes):
            b.update_style(fill=TINT if bool(i)==batch else SOFT,ink=BLUE if bool(i)==batch else MUTED)
        self.reset()

    def select(self):
        paths=filedialog.askopenfilenames(title="选择 1 至 2 份 MSR-EDDA 权重",
                                         filetypes=[("PyTorch 权重","*.pt *.pth")])
        if paths:
            self.set_paths(paths)

    def set_paths(self,paths):
        if len(paths)>2:
            self.app.error("最多同时加入两份其他权重。")
            return
        self.paths=tuple(paths)
        self.reset()

    def reset(self):
        self.result=None
        self.draw()
        self.enable()

    def enable(self):
        for button in [*self.modes,self.add,self.go]:
            button.config(state="disabled" if self.app.busy else "normal")
        self.clear.config(state="normal" if self.paths and not self.app.busy else "disabled")
        self.export.config(state="normal" if self.result and not self.app.busy else "disabled")
        self.more.config(state="normal" if self.batch and self.result and not self.app.busy else "disabled")

    def start(self):
        app=self.app
        if app.busy:
            return
        if not self.batch and [w.get() for w in app.entries]!=[str(app.a),str(app.b)]:
            app.error("请先在工作台应用采样区间。")
            return
        self.reset()
        self.summary.config(text="正在使用相同的采样窗口逐个运行模型…")
        app.task(lambda:run(app.engine,self.paths,app.signal,app.a,app.b,self.batch),"正在对比模型…")

    def save(self,path=None):
        if not self.result or self.app.busy:
            return
        path=path or filedialog.asksaveasfilename(title="导出模型对比",defaultextension=".json",
                initialfile="MSR-EDDA_对比_"+datetime.now().strftime("%Y%m%d_%H%M%S"),
                filetypes=[("对比结果","*.json")])
        if path:
            try:
                Path(path).write_text(json.dumps(self.result,ensure_ascii=False,indent=2,allow_nan=False),
                                      encoding="utf-8")
                self.app.notice.config(text="对比结果已保存   "+str(path),fg=BLUE)
            except Exception as exc:
                self.app.error(exc)

    def details(self):
        comparison.show_rows(self.app.root,comparison.score(self.result),"JNU 四段样本")

    def draw(self):
        app,r=self.app,self.result
        for child in self.table.winfo_children():
            child.destroy()
        if self.batch:
            self.source.config(text="JNU   ·   800 r/min   /   每类一段，按整段预测计分")
            self.note.config(text="各列为该样本的预测类别。样本量仅为 4，不代表正式测试集性能。")
        elif app.signal:
            s=app.signal
            name=s.name if len(s.name)<=26 else s.name[:20]+"…"
            ref=core.LABELS[s.label] if s.label is not None else "未知"
            self.source.config(text=f"{name}   /   [{app.a:,}, {app.b:,})   ·   {s.rate:g} Hz   ·   样本标签  {ref}")
            self.note.config(text="采样率与训练数据不同，未重采样。" if s.rate!=50000 else
                             "近邻使用投票占比。各模型分数未校准，传统模型不输出证据不确定性。")
        names=[Path(p).name[:16] for p in self.paths]
        suffix="   +   "+"  /  ".join(names) if names else ""
        self.selection.config(text=f"当前权重 {app.engine.version[:8]}   +   频谱逻辑回归   +   频谱 5 近邻"+suffix)
        labels=(["模型","正常样本","内圈样本","外圈样本","滚动体样本","准确率","Macro-F1"] if self.batch
                else ["模型","正常","内圈故障","外圈故障","滚动体故障","预测类别","不确定性 u"])
        for i,title in enumerate(labels):
            self.table.columnconfigure(i,weight=4 if not i else 3,uniform="cols")
            label(self.table,title,14,MUTED,True).grid(row=0,column=i,pady=(4,9))
        for i in range(1,6):
            self.table.rowconfigure(i,weight=0)
        if r:
            models=list(r["models"])
            current=[np.argmax(p[0]) for p in r["models"].values()]
            detail="四段样本的逐段预测" if self.batch else (
                "各模型预测一致" if len(set(current))==1 else "各模型预测存在分歧")
            self.summary.config(text=f"{len(models)} 个模型   ·   {detail}   ·   {r['time'][11:19]}")
        else:
            models=["MSR-EDDA · "+app.engine.version[:8],*names,*baselines.METHODS]
            self.summary.config(text=f"已选 {len(models)} 个模型，点击右上角“运行对比”")
        for i,name in enumerate(models,1):
            self.table.rowconfigure(i,weight=1)
            for j in range(7):
                cell=box(self.table,SOFT if i%2 else PANEL)
                cell.grid(row=i,column=j,sticky="nsew")
                inner=box(cell,cell["bg"])
                inner.place(relx=.5,rely=.5,anchor="center",relwidth=.92)
                text,color="—",MUTED
                meter=None
                if j==0:
                    text,color=name.replace("MSR-EDDA · ","MSR-EDDA\n"),FG
                elif r:
                    p=r["models"][name]
                    if self.batch:
                        if j<=4:
                            k=int(np.argmax(p[j-1]))
                            text=core.LABELS[k]
                            color="#087966" if k==j-1 else "#ad531c"
                        else:
                            metrics=r["metrics"][name]
                            text=f"{metrics['accuracy']:.1%}" if j==5 else f"{metrics['macro_f1']:.4f}"
                            color=BLUE
                    elif j<=4:
                        meter=p[0][j-1]
                        text=f"{meter:.2%}"
                        color=BLUE if j-1==np.argmax(p[0]) else MUTED
                    elif j==5:
                        text,color=core.LABELS[np.argmax(p[0])],BLUE
                    else:
                        u=r["uncertainty"][name][0]
                        text="不适用" if u is None else f"{u:.2%}"
                label(inner,text,14 if j==0 else 15,color,j in (0,5,6) or color==BLUE).pack()
                if meter is not None:
                    bar=Meter(inner)
                    bar.configure(bg=cell["bg"])
                    bar.pack(fill="x",padx=8,pady=(5,0))
                    bar.set_value(meter,BLUE if color==BLUE else "#89aff0")
