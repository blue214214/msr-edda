"""Embedded, horizontally zoomable time and frequency axes."""
import tkinter as tk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from desktop.core import envelope

BG, PANEL, NAV, EDGE = "#f1f5fb", "#ffffff", "#ffffff", "#e2e9f3"
FG, MUTED, CYAN, BLUE, GOLD = "#192944", "#596d87", "#087eae", "#185bdc", "#985709"


class Chart:
    def __init__(self, parent, color, unit, select=None):
        self.select, self.color, self.unit = select, color, unit
        self.fig = Figure(figsize=(4, 2), dpi=100, facecolor=PANEL)
        self.ax = self.fig.add_subplot()
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.widget = self.canvas.get_tk_widget()
        self.widget.configure(background=PANEL, cursor="crosshair", highlightthickness=0)
        self.widget.pack(fill="both", expand=True)
        self.x = None
        self.anchor = None
        self.tip = tk.Label(self.widget, fg=PANEL, bg="#26425f", padx=6, pady=3,
                            font=("Consolas", -13))
        for event, callback in (("scroll_event", self.zoom), ("button_press_event", self.down),
                                ("button_release_event", self.up), ("motion_notify_event", self.move),
                                ("axes_leave_event", lambda e: self.tip.place_forget()),
                                ("resize_event", self.resize)):
            self.canvas.mpl_connect(event, callback)

    def resize(self, event):
        self.fig.subplots_adjust(left=61/max(140,event.width), right=1-24/max(140,event.width),
                                 top=1-12/max(80,event.height), bottom=33/max(80,event.height))

    def set_data(self, x, y):
        self.x, self.y = x, y
        self.show(x[0], x[-1])

    def reset(self):
        if self.x is not None:
            self.show(self.x[0], self.x[-1])

    def show(self, left, right):
        i, j = np.searchsorted(self.x, [left, right])
        x = self.x[max(0,i-1):j+1]
        y = self.y[max(0,i-1):j+1]
        xx, yy = envelope(x, y, 3600)
        ax = self.ax
        ax.clear()
        ax.set_facecolor(PANEL)
        ax.set_xlim(left, right)
        ax.margins(y=.1)
        ax.grid(color=EDGE, linewidth=.65)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.3g}"))
        ax.xaxis.get_offset_text().set_color(MUTED)
        ax.plot(xx, yy, color=self.color, linewidth=.86, antialiased=True)
        if not self.select:
            ax.fill_between(xx, yy, color=self.color, alpha=.14)
            ax.set_ylim(bottom=0, top=max(float(y.max())*1.1, 1e-12))
        self.canvas.draw_idle()

    def zoom(self, e):
        if e.xdata is None or self.x is None:
            return
        left, right = self.ax.get_xlim()
        scale = .7 if e.step > 0 else 1/.7
        a = max(self.x[0], e.xdata - (e.xdata-left)*scale)
        b = min(self.x[-1], e.xdata + (right-e.xdata)*scale)
        if b-a >= (self.x[1]-self.x[0])*2:
            self.show(a, b)

    def down(self, e):
        if e.dblclick or e.button == 3:
            self.reset()
        elif e.button == 1 and e.xdata is not None and self.x is not None:
            self.anchor = (e.x, e.xdata)

    def move(self, e):
        if self.x is None or e.xdata is None:
            return
        if self.anchor:
            self.tip.place_forget()
            self.widget.delete("selection")
            self.widget.create_rectangle(self.anchor[0], 8, e.x, self.widget.winfo_height()-30,
                                         outline=self.color, fill=self.color, stipple="gray25", tags="selection")
            return
        k = min(len(self.x)-1, round((e.xdata-self.x[0])/(self.x[1]-self.x[0])))
        self.tip.config(text=f"{self.x[k]:.4f} {self.unit}  |  {self.y[k]:.5g}")
        self.tip.place(x=e.x+9 if e.x < self.widget.winfo_width()/2 else e.x-9,
                       y=5, anchor="nw" if e.x < self.widget.winfo_width()/2 else "ne")

    def up(self, e):
        if not self.anchor:
            return
        x, a = self.anchor
        self.anchor = None
        self.widget.delete("selection")
        if e.xdata is None or abs(e.x-x) < 6:
            return
        a, b = sorted((a, e.xdata))
        if self.select:
            i, j = np.searchsorted(self.x, [a,b])
            if j-i >= 4:
                self.select(int(i), int(j))
        else:
            self.show(a,b)
