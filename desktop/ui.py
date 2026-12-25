"""Native Windows instrument panel. All widget updates run on Tk's main thread."""
from datetime import datetime
from pathlib import Path
from queue import Queue, Empty
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from desktop import core
from desktop.benchmark import ComparisonPage
from desktop.plots import Chart, BG, PANEL, EDGE, MUTED, FG, BLUE, CYAN, GOLD
from desktop.report import write_report
from desktop.widgets import (FONT, TINT, SOFT, ACCENT, BORDER, box, label, row, line,
                             card, glyph, logo, Button, Source, Prediction, Meter)

TITLE = "MSR-EDDA 轴承智能故障诊断系统"


def heading(parent, title, icon, compact):
    head = row(parent, 8 if compact else 12, 20)
    glyph(head,icon,19).pack(side="left",padx=(0,10),pady=6)
    label(head,title,17,FG,True).pack(side="left")
    line(parent)
    return head


def small_card(parent, title, body, gap):
    frame = card(parent,SOFT,14)
    frame.pack(fill="x",padx=24,pady=(gap,0))
    label(frame,title,15,FG,True).pack(anchor="w",padx=18,pady=(10,4))
    label(frame,body,14,MUTED,justify="left").pack(anchor="w",padx=18,pady=(0,12))


class App:
    def __init__(self, root, testing=False):
        self.root = root
        self.testing = testing
        self.engine = core.Engine(core.ASSETS/"best.pt")
        self.busy = False
        self.errors = []
        self.jobs = Queue()
        self.result = self.signal = self.local = None
        root.title(TITLE)
        root.iconbitmap(str(core.ASSETS/"app.ico"))
        root.configure(bg=BG)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self.compact = testing or sh < 850 or sw < 1300
        self.gap = 10 if self.compact else 14
        self.side = 230 if self.compact else 264
        self.right = 288 if self.compact else 324
        root.minsize(1080 if self.compact else 1180, 650 if self.compact else 720)
        root.geometry(f"{min(1500,sw-30)}x{min(880,sh-80)}")
        if not testing:
            root.state("zoomed")
        root.bind("<F11>", lambda e:self.fullscreen())
        root.bind("<Escape>", lambda e:root.attributes("-fullscreen", False))
        root.bind("<Control-o>", lambda e:self.import_dialog())
        root.bind("<Control-s>", lambda e:self.benchmark.save() if self.active_page==3 else self.save())
        self.header()
        self.body = box(root,BG)
        self.body.pack(fill="both",expand=True,padx=self.gap)
        self.pages=[box(self.body,BG) for _ in range(4)]
        for page in self.pages:
            page.place(relwidth=1,relheight=1)
        self.dashboard(self.pages[0])
        self.experiments(self.pages[1])
        self.guide(self.pages[2])
        self.benchmark=ComparisonPage(self,self.pages[3])
        self.open_demo(0)
        self.refresh_model()
        root.after(70,self.poll)
        default=core.HOME/"models"/"best.pt"
        if default.is_file() and not testing:
            self.switch_model(default, startup=True)
        else:
            root.after(200,lambda: self.diagnose() if self.signal.label==0 and not self.result else None)

    def fullscreen(self):
        self.root.attributes("-fullscreen",not self.root.attributes("-fullscreen"))

    def header(self):
        bar = row(self.root, (8,10) if self.compact else (14,16))
        logo(bar).pack(side="left",padx=(20,9))
        label(bar,"MSR-EDDA",22,FG,True,"Segoe UI").pack(side="left")
        label(bar,"轴承智能故障诊断系统",16,FG).pack(side="left",padx=(12,10))
        Button(bar,"",self.fullscreen,PANEL,FG,icon="\ue740",width=38,height=38).pack(side="right",padx=(10,20))
        self.badge=Button(bar,"",lambda:self.page(2),"#fff1d8",GOLD,13,icon="\ue946",width=165,height=34)
        self.badge.pack(side="right")
        self.nav=[]
        nav=box(bar,BG)
        nav.pack(expand=True,fill="y")
        for i,title in enumerate(("诊断工作台","实验结果","模型管理","模型对比")):
            b=Button(nav,title,lambda i=i:self.page(i),BG,MUTED,15,bold=True,height=38)
            b.pack(side="left",padx=2)
            self.nav.append(b)
        foot=box(self.root,BG)
        foot.pack(side="bottom",fill="x",padx=22,pady=8 if self.compact else 11)
        glyph(foot,"\ue946",14,MUTED).pack(side="left",padx=(0,7))
        label(foot,"F11  全屏     ·     Ctrl+O  导入     ·     Ctrl+S  报告",12,MUTED).pack(side="right")
        self.notice=label(foot,"",13,MUTED)
        self.notice.pack(side="left")

    def page(self,index):
        self.active_page=index
        for i,b in enumerate(self.nav):
            b.update_style(fill="#dbe8ff" if i==index else BG,ink="#114ebb" if i==index else MUTED)
        self.pages[index].tkraise()

    def sidebar(self,parent):
        rail=card(parent,width=self.side)
        rail.pack(side="left",fill="y",padx=(0,self.gap))
        rail.pack_propagate(False)
        head=heading(rail,"信号来源","\ue8b7",self.compact)
        self.source_count=label(head,"4",14,MUTED,True,"Segoe UI")
        self.source_count.pack(side="right")
        self.importbtn=Button(rail,"导入 CSV 文件",self.import_dialog,PANEL,BLUE,14,
                              icon="\ue710",outline=BORDER,height=39,bold=True)
        self.importbtn.pack(fill="x",padx=16,pady=(self.gap+4,self.gap))
        desc=row(rail,(4,5),20)
        label(desc,"JNU 演示样本",14,FG,True).pack(side="left")
        label(desc,"800 r/min",12,MUTED).pack(side="right")
        self.samples=[]
        self.sample_height=56 if self.compact else 64
        for i,name in enumerate(core.LABELS):
            b=Source(rail,name+"  "+core.CODES[i],core.demo(i).name,
                     lambda i=i:self.open_demo(i),self.sample_height)
            b.pack(fill="x",padx=10,pady=2)
            self.samples.append(b)
        line(rail,18,self.gap)
        label(rail,"本地信号",14,FG,True).pack(anchor="w",padx=20)
        self.no_file=label(rail,"尚未导入文件",13,MUTED)
        self.no_file.pack(anchor="w",padx=20,pady=10)
        self.local_btn=Source(rail,"","",lambda:self.open_signal(self.local) if not self.busy else None,
                              52,local=True)
        self.engine_btn=Button(rail,"MS-ResCNN   ·   CPU",lambda:self.page(2),SOFT,FG,13,
                               icon="\ue950",height=40,radius=13)
        self.engine_btn.pack(side="bottom",fill="x",padx=14,pady=14)

    def dashboard(self,frame):
        self.sidebar(frame)
        g=self.gap
        right=card(frame,width=self.right)
        right.pack(side="right",fill="y",padx=(g,0))
        right.pack_propagate(False)
        self.results(right)
        mid=card(frame)
        mid.pack(fill="both",expand=True)
        head=heading(mid,"信号分析","\ue9d9",self.compact)
        self.filename=label(head,"",13,MUTED)
        self.filename.pack(side="right")
        self.stats=[]
        stats=card(mid,SOFT,14)
        stats.pack(fill="x",padx=17,pady=(g+3,5))
        for i,title in enumerate(("采样率 / Hz","数据长度 / 点","选区时长 / ms","均方根 RMS")):
            stats.columnconfigure(i,weight=1,uniform="stats")
            label(stats,title,13,MUTED).grid(row=0,column=i,pady=(g,1))
            v=label(stats,"",20,FG,True,"Segoe UI")
            v.grid(row=1,column=i,pady=(0,g))
            self.stats.append(v)
            if i:
                box(stats,"#dce5f3",width=1,height=30).grid(row=0,column=i,rowspan=2,sticky="w")
        controls=card(mid,SOFT,18)
        controls.pack(side="bottom",fill="x",padx=17,pady=(6,g+4))
        label(controls,"采样区间",14,FG,True).pack(side="left",padx=(15,9))
        self.entries=[]
        for i in range(2):
            e=tk.Entry(controls,width=8,font=("Segoe UI",-15),bg=PANEL,fg=FG,insertbackground=FG,
                       justify="center",relief="flat",highlightthickness=1,highlightbackground=BORDER,
                       highlightcolor=BLUE,disabledbackground=SOFT)
            e.pack(side="left",ipady=4,pady=10)
            e.bind("<Return>",lambda e:self.apply())
            self.entries.append(e)
            if not i:
                label(controls,"  至  ",13,MUTED).pack(side="left")
        Button(controls,"应用",self.apply,TINT,BLUE,width=56,height=33,bold=True).pack(side="left",padx=(10,4))
        Button(controls,"全段",lambda:self.interval(0,len(self.signal.values)),SOFT,BLUE,
               width=52,height=33).pack(side="left")
        self.count=label(controls,"",13,MUTED)
        self.count.pack(side="right",padx=14)
        plots=box(mid)
        plots.pack(fill="both",expand=True,padx=12)
        plots.columnconfigure(0,weight=1)
        self.charts=[]
        self.plot_info=[]
        for i,(title,col,unit) in enumerate([("原始振动波形","#2467e4","ms"),("FFT 频谱","#008daf","Hz")]):
            plots.rowconfigure(i,weight=1,uniform="charts")
            panel=box(plots)
            panel.grid(row=i,column=0,sticky="nsew")
            if i:
                line(panel,8)
            head=row(panel,(6,0),10)
            label(head,title,16,FG,True).pack(side="left")
            label(head,"   "+unit,13,MUTED).pack(side="left")
            Button(head,"复位",lambda i=i:self.charts[i].reset(),SOFT,BLUE,12,
                   icon="\ue72c",width=72,height=28).pack(side="right")
            info=label(head,"",13,MUTED)
            info.pack(side="right",padx=10)
            self.plot_info.append(info)
            self.charts.append(Chart(panel,col,unit,self.select if not i else None))

    def results(self,parent):
        head=heading(parent,"诊断结果","\ue9d2",self.compact)
        label(head,"C1  ·  CPU",13,MUTED).pack(side="right")
        g=10 if self.compact else 14
        self.savebtn=Button(parent,"导出诊断报告",self.save,PANEL,BLUE,15,icon="\ue896",outline=BORDER,height=39)
        self.savebtn.pack(side="bottom",fill="x",padx=17,pady=(8,g+4))
        self.runbtn=Button(parent,"开始诊断",self.diagnose,ACCENT,PANEL,15,icon="\ue768",height=43,bold=True)
        self.runbtn.pack(side="bottom",fill="x",padx=17)
        self.hero=Prediction(parent,82 if self.compact else 94)
        self.hero.pack(fill="x",padx=16,pady=(g+3,8))
        self.details=label(parent,"",13,MUTED)
        self.details.pack(anchor="w",padx=20)
        title=label(parent,"类别预测概率",15,FG,True)
        title.pack(anchor="w",padx=20,pady=(g,0))
        self.bars=[]
        rows=[]
        for name,code in zip(core.LABELS,core.CODES):
            r=row(parent,(g,4),20)
            rows.append(r)
            label(r,name,14).pack(side="left")
            label(r,"   "+code,12,MUTED).pack(side="left")
            p=label(r,"—",15,FG,True,"Segoe UI")
            p.pack(side="right")
            track=Meter(parent)
            track.pack(fill="x",padx=20)
            self.bars.append((p,track))
        confidence=card(parent,SOFT,14)
        confidence.pack(fill="x",padx=16,pady=g)
        r=row(confidence,(9,2),14)
        label(r,"证据不确定性  u",14,FG,True).pack(side="left")
        self.u=label(r,"—",18,BLUE,True,"Segoe UI")
        self.u.pack(side="right")
        label(confidence,"复核阈值尚未验证，提示已关闭",12,MUTED).pack(anchor="w",padx=14,pady=(0,10))
        def adapt(event):
            gap=min(28,max(3,(event.height-(504 if self.compact else 536))//7))
            for r in rows:
                r.pack_configure(pady=(gap,4))
            title.pack_configure(pady=(gap+6,0))
            confidence.pack_configure(pady=(gap+5,0))
            self.hero.pack_configure(pady=(gap+4,8))
        parent.bind("<Configure>",adapt)

    def render(self,result=None):
        self.result=result
        self.hero.answer=core.LABELS[result["pred"]] if result else None
        self.hero.paint()
        for i,(v,bar) in enumerate(self.bars):
            prob=result["prob"][i] if result else 0
            top=result and i==result["pred"]
            v.config(text=f"{prob:.2%}" if result else "—",fg=BLUE if top else FG)
            bar.set_value(prob,BLUE if top else "#86aff9")
        self.u.config(text=f"{result['u']:.2%}" if result else "—")
        self.details.config(text=f"{result['time'][11:19]}   ·   {result['windows']} 个窗口   ·   {self.engine.version[:8]}" if result else "当前区间尚未诊断")
        self.savebtn.config(state="normal" if result else "disabled")
        self.runbtn.config(text="重新诊断" if result else "开始诊断")

    def experiments(self, parent):
        shell=card(parent)
        shell.pack(fill="both",expand=True)
        parent=box(shell)
        parent.pack(fill="both",expand=True,padx=18,pady=16)
        data = core.experiment()
        g = self.gap
        banner = row(parent)
        Button(banner,"导入对比评测 JSON",self.compare,ACCENT,PANEL,icon="\ue898").pack(side="right",padx=15)
        label(banner,"实验结果    /    JNU   600 → 800 r/min",20,FG,True).pack(anchor="w", padx=22,pady=(g,6))
        label(banner,"历史调试记录   ·   1 轮训练   ·   seed 6   ·   目标域测试集参与选模，仅用于流程验证",14,GOLD).pack(anchor="w",padx=22,pady=(0,g))
        stats = card(parent,SOFT,16)
        stats.pack(fill='x',pady=(g,0),padx=18)
        for i,(key,title) in enumerate([("Acc","准确率"),("Macro-F1","Macro-F1"),("ECE","校准误差 ECE"),
                                         ("Brier","Brier"),("NLL","负对数似然 NLL"),("ErrDet-AUROC","错误检测 AUROC")]):
            stats.columnconfigure(i,weight=1,uniform="metrics")
            label(stats,title,13,MUTED).grid(row=0,column=i,pady=(g,0))
            value=data["metrics"][key]
            label(stats,f"{value:.2%}" if i==0 else f"{value:.4f}",24,BLUE,True,"Segoe UI").grid(row=1,column=i,pady=(4,g))
        panel = row(parent,(g,0))
        cm = np.array(data["confusion"])
        label(panel,f"混淆矩阵    /    {cm.sum()} 个测试窗口",17,FG,True).pack(anchor="w", padx=22,pady=g)
        table = row(panel,0,22)
        for j, title in enumerate(["真实 ↓    预测 →",*core.LABELS]):
            table.columnconfigure(j,weight=1,uniform="col")
            label(table,title,14,MUTED).grid(row=0,column=j,pady=4)
        for i,values in enumerate(cm):
            label(table,core.LABELS[i],14,FG).grid(row=i+1,column=0)
            for j,v in enumerate(values):
                w = label(table,str(v),17,PANEL if v else MUTED,True,"Consolas")
                w.configure(bg=("#1956c6" if i==j else "#5687d6") if v else SOFT,pady=g//2)
                w.grid(row=i+1,column=j+1,padx=2,pady=2,sticky="ew")
        label(panel,"按该实验的切窗与划分方式重新推理。测试样本少且类别不均衡，准确率不能代表泛化性能。",14,GOLD).pack(anchor="w",padx=22,pady=g)
        label(parent,"权重 "+core.DEBUG_HASH[:12]+"    ·    "+data["run"]+" / metrics.csv",13,MUTED).pack(anchor="w",padx=22,pady=(g,5))
        label(parent,"原实验风险排序待修正，暂不展示 AURC。导入逐样本预测后可查看基线对比和风险–覆盖率曲线。",14,MUTED).pack(anchor="w",padx=22)

    def compare(self):
        from desktop.comparison import show
        path=filedialog.askopenfilename(title="选择含真实标签和模型预测的 JSON",filetypes=[("评测文件","*.json")])
        if path:
            try:
                show(self.root,path)
            except Exception as exc:
                self.error("无法读取对比评测，请核对 y_true 和 models。\n"+str(exc))


    def guide(self,parent):
        panel=card(parent)
        panel.pack(fill="both",expand=True)
        head=heading(panel,"模型管理","\ue950",self.compact)
        Button(head,"返回诊断工作台",lambda:self.page(0),TINT,BLUE,13,height=32).pack(side="right")
        g=self.gap
        info=card(panel,"#e9f1ff",16)
        info.pack(fill="x",padx=24,pady=(g+4,0))
        self.name=label(info,"",19,BLUE,True)
        self.name.pack(anchor="w",padx=19,pady=(14,6))
        self.location=label(info,"",14,FG,justify="left",wraplength=940)
        self.location.pack(anchor="w",padx=19)
        self.digest=label(info,"",13,MUTED,face="Consolas")
        self.digest.pack(anchor="w",padx=19,pady=5)
        controls=row(info,(6,14),18)
        self.model_buttons=[
            Button(controls,"选择并校验权重",self.pick_model,ACCENT,PANEL,14,icon="\ue8e5",bold=True),
            Button(controls,"恢复内置模型",lambda:self.switch_model(core.ASSETS/"best.pt"),PANEL,BLUE),
        ]
        for b in self.model_buttons:
            b.pack(side="left",padx=(0,10))
        self.model_note=label(controls,"",13,MUTED)
        self.model_note.pack(side="left",padx=5)
        small_card(panel,"接入正式模型",
            "选择可信的 .pt 或 .pth 文件。支持仓库的 model_state 或纯 state_dict，须与 MSR-EDDA 四分类结构一致。\n"
            "类别顺序为正常、内圈、外圈、滚动体。校验包括结构检查和单窗试推理。类别顺序与实际性能需另行核实。\n"
            "手动切换仅本次有效。若需启动时自动加载，请将权重放在程序旁的 models\\best.pt。",g)
        small_card(panel,"信号与推理",
            "JNU 演示样本取自 800 r/min 文件末尾的 16,384 点。CSV 请选振动列并填写采样率，程序不重采样。\n"
            "拖选波形或输入采样区间（从 0 开始，不含终点）。滚轮缩放，双击复位。FFT 去均值并加 Hann 窗。\n"
            "单通道 50 kHz，窗长 2,048 点，步长 1,024 点，末窗与尾部对齐。逐窗标准化后使用 C1 证据头推理。",g)
        small_card(panel,"如何解读诊断结果",
            "预测取平均概率最高的类别。证据不确定性为各窗口 u = 4 / Σα 的均值，数值越大表示证据越少。\n"
            "复核阈值尚未验证，仅供研究演示。HIT 仍需核实通道、标签和配套权重，当前未启用。",g)

    def refresh_model(self):
        engine=self.engine
        self.badge.config(text="调试权重 · 1 轮" if engine.debug else "外部权重 · 未核验")
        self.name.config(text="MSR-EDDA    /    "+engine.status)
        path="内置 JNU 调试模型" if engine.path==core.ASSETS/"best.pt" else str(engine.path)
        self.location.config(text=path if len(path)<105 else path[:44]+"…"+path[-58:])
        self.digest.config(text="SHA-256    "+engine.version)
        self.model_note.config(text="结构与试推理通过" if engine.model is not None else "MS-ResCNN   ·   C1   ·   CPU",fg=BLUE)

    def pick_model(self):
        path=filedialog.askopenfilename(title="选择可信的 MSR-EDDA 权重",
                                         filetypes=[("PyTorch 权重","*.pt *.pth")])
        if path:
            self.switch_model(path)

    def switch_model(self,path,startup=False):
        if self.busy:
            return
        self.startup=startup
        self.model_note.config(text="正在校验权重…",fg=BLUE)
        self.task(lambda:core.Engine.checked(path),"正在校验权重…")

    def error(self, msg):
        self.errors.append(str(msg))
        self.notice.config(text=str(msg)[:80],fg=GOLD)
        if not self.testing:
            messagebox.showerror("操作未完成", str(msg)[:600],parent=self.root)

    def open_demo(self,index):
        if not self.busy:
            self.open_signal(core.demo(index))

    def open_signal(self,signal):
        self.signal=signal
        self.page(0)
        for i,b in enumerate(self.samples):
            b.select(i==signal.label)
        if signal.label is None:
            self.local=signal
            self.no_file.pack_forget()
            self.source_count.config(text="5")
            name=signal.name
            self.local_btn.config(text=name if len(name)<=12 else name[:7]+"…"+name[-4:])
            self.local_btn.update_style(subtitle=f"{signal.rate:g} Hz")
            self.local_btn.pack(fill="x",padx=10,pady=(3,0))
        self.local_btn.select(signal.label is None)
        name=signal.name
        if len(name)>22:
            name=name[:11]+"…"+name[-10:]
        self.filename.config(text=f"{signal.source}   /   {name}")
        self.stats[0].config(text=f"{signal.rate:,.6f}".rstrip("0").rstrip("."))
        self.stats[1].config(text=f"{len(signal.values):,}")
        self.interval(0,len(signal.values))

    def apply(self):
        try:
            self.interval(*(int(e.get()) for e in self.entries))
        except ValueError:
            self.error("请输入整数采样点。")

    def select(self,i,j):
        self.interval(self.a+i,self.a+j)

    def interval(self,a,b):
        if self.busy:
            return
        if not 0<=a<b<=len(self.signal.values) or b-a<4:
            self.error("选区应在信号范围内，且至少包含 4 点。")
            return
        self.a,self.b=a,b
        if not self.benchmark.batch:
            self.benchmark.reset()
        for e,value in zip(self.entries,(a,b)):
            e.delete(0,"end")
            e.insert(0,str(value))
        self.render()
        y=self.signal.values[a:b]
        fs=self.signal.rate
        self.count.config(text=f"{len(y):,} 点")
        self.stats[2].config(text=f"{len(y)*1000/fs:,.2f}")
        self.stats[3].config(text=f"{np.sqrt(np.mean(y.astype(float)**2)):.5g}")
        self.charts[0].set_data(np.arange(a,b)*1000/fs,y)
        f,amp=core.spectrum(y,fs)
        self.charts[1].set_data(f,amp)
        self.plot_info[0].config(text="拖选区间  ·  滚轮缩放")
        self.plot_info[1].config(text=f"峰值频率   {f[amp.argmax()]:,.2f} Hz")
        self.status()

    def status(self):
        if self.signal.rate!=50000:
            msg="采样率与训练数据 50 kHz 不同，未重采样，仅供演示。"
        elif self.b-self.a<core.WINDOW:
            msg="选区不足 2,048 点，可查看图表，请扩大区间后诊断。"
        elif self.engine.debug:
            msg="调试模型在 6 个测试窗口上均预测为正常，仅供流程演示。"
        else:
            msg="外部模型的适用范围和性能尚未核验。"
        self.notice.config(text=msg,fg=MUTED if self.engine.debug and self.signal.rate==50000 and self.b-self.a>=core.WINDOW else GOLD)

    def task(self,fn,msg):
        self.busy=True
        self.benchmark.enable()
        self.notice.config(text=msg,fg=CYAN)
        self.runbtn.config(state="disabled",text=msg)
        self.savebtn.config(state="disabled")
        for w in self.entries+self.samples+self.model_buttons+[self.importbtn,self.local_btn]:
            w.config(state="disabled")
        def work():
            try:
                self.jobs.put(fn())
            except Exception as exc:
                self.jobs.put(exc)
        Thread(target=work,daemon=True).start()

    def diagnose(self):
        if self.busy:
            return
        if [w.get() for w in self.entries]!=[str(self.a),str(self.b)]:
            self.error("请先应用修改后的区间。")
            return
        self.render()
        self.task(lambda:self.engine.predict(self.signal,self.a,self.b,
                    lambda i,n:self.jobs.put(f"正在诊断   {i} / {n}")),"正在诊断…")

    def poll(self):
        self.root.after(70,self.poll)
        while True:
            try:
                obj=self.jobs.get_nowait()
            except Empty:
                return
            if isinstance(obj,str):
                self.runbtn.config(text=obj)
                continue
            self.busy=False
            self.benchmark.enable()
            for w in self.entries+self.samples+self.model_buttons+[self.runbtn,self.importbtn,self.local_btn]:
                w.config(state="normal")
            if isinstance(obj,Exception):
                self.refresh_model()
                self.render(self.result)
                self.benchmark.draw()
                self.error(obj)
            elif isinstance(obj,core.Engine):
                self.engine=obj
                self.benchmark.set_paths(())
                self.refresh_model()
                self.render()
                if self.startup:
                    self.diagnose()
                else:
                    self.notice.config(text="权重已切换。返回诊断工作台后，请重新诊断当前区间。",fg=BLUE)
            elif isinstance(obj,core.Signal):
                self.open_signal(obj)
            elif "models" in obj:
                self.benchmark.result=obj
                self.benchmark.draw()
                self.benchmark.enable()
                self.render(self.result)
                self.status()
            else:
                self.render(obj)
                self.status()

    def import_dialog(self):
        if self.busy:
            return
        path=filedialog.askopenfilename(title="导入等间隔振动信号",filetypes=[("振动数据","*.csv *.txt")])
        if not path:
            return
        try:
            _,_,fields,header=core.csv_preview(path)
        except Exception as exc:
            self.error(exc)
            return
        d=tk.Toplevel(self.root,bg=PANEL)
        d.title("导入 CSV")
        d.transient(self.root)
        d.resizable(False,False)
        d.geometry(f"+{self.root.winfo_rootx()+270}+{self.root.winfo_rooty()+125}")
        d.grab_set()
        label(d,Path(path).name,16,FG,True,wraplength=370).pack(pady=14)
        label(d,"振动信号列   /   首行预览",14,MUTED).pack(anchor="w",padx=20)
        col=ttk.Combobox(d,values=[f"第 {i+1} 列     {s[:38]}" for i,s in enumerate(fields)],
                         state="readonly",width=35,font=(FONT,-14))
        col.current(0)
        col.pack(padx=20,pady=7)
        skip=tk.BooleanVar(value=header)
        tk.Checkbutton(d,text="首行为表头",variable=skip,bg=PANEL,fg=FG,activebackground=PANEL,
                       activeforeground=FG,selectcolor=EDGE,font=(FONT,-14)).pack(anchor="w",padx=17)
        label(d,"采样率 / Hz   ·   请核对，数据不会重采样",13,MUTED).pack(anchor="w",padx=20,pady=(12,4))
        rate=ttk.Entry(d,font=("Consolas",-16))
        rate.insert(0,"50000")
        rate.pack(fill="x",padx=20)
        def confirm():
            try:
                fs=float(rate.get())
                if not 0<fs<=1e9:
                    raise ValueError()
            except ValueError:
                messagebox.showerror("采样率错误","请输入有效的正数。",parent=d)
                return
            index,first=col.current(),skip.get()
            d.destroy()
            self.load_file(path,fs,index,first)
        Button(d,"导入信号",confirm,ACCENT,PANEL).pack(fill="x",padx=20,pady=18)

    def load_file(self,path,fs,index,first):
        self.task(lambda:core.read_csv(path,fs,index,first),"正在导入…")

    def save(self,path=None):
        if self.busy or not self.result:
            return
        if not path:
            path=filedialog.asksaveasfilename(title="保存诊断报告",defaultextension=".html",
                initialfile="MSR-EDDA_"+datetime.now().strftime("%Y%m%d_%H%M%S"),
                filetypes=[("可打印报告","*.html"),("结构化数据","*.json")])
        if path:
            try:
                write_report(path,self.signal,self.result)
                self.notice.config(text="已保存   "+str(path),fg=CYAN)
            except Exception as exc:
                self.error(exc)
