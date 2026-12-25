"""Small native Tk controls for the blue and white workspace."""
from functools import lru_cache
import math
import tkinter as tk
from tkinter import font as tkfont

from PIL import Image, ImageDraw, ImageTk

from desktop.plots import BG, PANEL, BLUE, FG, MUTED, EDGE

FONT = "Microsoft YaHei UI"
ICON = "Segoe MDL2 Assets"
TINT = "#e6efff"
SOFT = "#f4f7fd"
ACCENT = "#205de0"
BORDER = "#cfdaeb"


def box(parent, bg=PANEL, **kw):
    return tk.Frame(parent, bg=bg, **kw)


def label(parent, text="", size=14, color=FG, bold=False, face=FONT, **kw):
    return tk.Label(parent, text=text, bg=parent["bg"], fg=color, bd=0, padx=0, pady=0,
                    font=(face,-size,"bold" if bold else "normal"), **kw)


def row(parent, gap=0, pad=0, bg=None):
    frame = box(parent, bg or parent["bg"])
    frame.pack(fill="x", padx=pad, pady=gap)
    return frame


def line(parent, pad=0, gap=0):
    row(parent,gap,pad,EDGE).configure(height=1)


def glyph(parent, code, size=18, color=BLUE):
    return label(parent,code,size,color,face=ICON)


@lru_cache(maxsize=100)
def rounded(w,h,r,fill,outline=None):
    # Supersample only the small controls and corner tiles.
    scale=3
    im=Image.new("RGBA",(w*scale,h*scale))
    ImageDraw.Draw(im).rounded_rectangle((0,0,im.width-1,im.height-1),
        radius=min(r,h/2,w/2)*scale, fill=fill,outline=outline,width=scale)
    return im.resize((w,h),Image.Resampling.LANCZOS)


def card(parent, color=PANEL, radius=20, **kw):
    """Solid frame with independently antialiased corners. Use with padded contents."""
    frame=box(parent,color,**kw)
    tile=rounded(radius*2,radius*2,radius,color)
    for i in range(4):
        x,y=i%2,i//2
        fragment=tile.crop((x*radius,y*radius,(x+1)*radius,(y+1)*radius))
        c=tk.Label(frame,bg=parent["bg"],bd=0,padx=0,pady=0)
        c.image=ImageTk.PhotoImage(fragment)
        c.configure(image=c.image)
        c.place(relx=x,rely=y,anchor=("nw","ne","sw","se")[i])
    return frame


def logo(parent):
    size=40
    image=Image.new("RGBA",(160,160))
    p=ImageDraw.Draw(image)
    for i,color in enumerate(["#91baff","#5795ff","#286cf0","#153fc7"]):
        # Nested wave crests
        coords=[]
        for x in range(5,156):
            t=(x-5)/150
            coords.append((x,65+i*17-34*math.sin(math.pi*t)**1.7*(1+.64*math.sin(2*math.pi*t+i*.65))))
        p.line(coords,color,width=10,joint="curve")
    w=label(parent)
    w.image=ImageTk.PhotoImage(image.resize((size,size),Image.Resampling.LANCZOS))
    w.configure(image=w.image)
    return w


class Button(tk.Canvas):
    """Pill button with keyboard activation, active section and disabled states."""
    def __init__(self,parent,text,command,bg=SOFT,fg=FG,size=14,*,icon="",width=None,
                 height=37,outline=None,radius=24,bold=False):
        self.font=tkfont.Font(family=FONT,size=-size,weight="bold" if bold else "normal")
        self.symbol=icon
        self.caption=text
        self.action=command
        self.fill,self.ink,self.border,self.radius=bg,fg,outline,radius
        self.hover=self.focused=self.disabled=False
        self.textwidth=self.font.measure(text)
        w=width or (self.textwidth+28+(24 if icon else 0))
        super().__init__(parent,bg=parent["bg"],highlightthickness=0,bd=0,
                         cursor="hand2",width=w,height=height,takefocus=1)
        self.bind("<Configure>",self.draw)
        for evt,key,value in [("Enter","hover",True),("Leave","hover",False),
                              ("FocusIn","focused",True),("FocusOut","focused",False)]:
            self.bind("<"+evt+">",lambda e,k=key,v=value:self.update_style(**{k:v}))
        self.bind("<ButtonRelease-1>",lambda e:self.invoke() if self.hover else None)
        self.bind("<Return>",lambda e:self.invoke())
        self.bind("<space>",lambda e:self.invoke())

    def invoke(self):
        if not self.disabled:
            return self.action()

    def update_style(self,**kw):
        for key,value in kw.items():
            setattr(self,key,value)
        self.draw()

    def config(self,**kw):
        if "state" in kw:
            self.disabled=kw.pop("state")=="disabled"
            self.configure(cursor="" if self.disabled else "hand2")
        if "text" in kw:
            self.caption=kw.pop("text")
            self.textwidth=self.font.measure(self.caption)
        if kw:
            super().config(**kw)
        self.draw()

    def draw(self,event=None):
        w,h=self.winfo_width(),self.winfo_height()
        if w<3 or h<3:
            return
        self.delete("all")
        fill,ink=self.fill,self.ink
        if self.disabled:
            fill,ink="#eff3fa","#8392aa"
        elif self.hover:
            fill="#144dc1" if self.fill==ACCENT else "#dae8ff"
        surface=Image.new("RGB",(w,h),self["bg"])
        mask=rounded(w,h,self.radius,fill,BLUE if self.focused else self.border)
        surface.paste(mask,mask=mask)
        self.bg_image=ImageTk.PhotoImage(surface)
        self.create_image(0,0,image=self.bg_image,anchor="nw")
        self.content(w,h,ink)

    def content(self,w,h,ink):
        dx=0
        if self.symbol:
            dx=12 if self.caption else 0
            self.create_text((w-self.textwidth)/2-(4 if dx else 0),h/2,
                             text=self.symbol,fill=ink,font=(ICON,-16))
        self.create_text(w/2+dx,h/2-1,text=self.caption,fill=ink,font=self.font)


class Source(Button):
    def __init__(self,parent,title,subtitle,fn,height,local=False):
        self.selected=False
        self.subtitle=subtitle
        self.local=local
        super().__init__(parent,title,fn,PANEL,FG,14,height=height,radius=13,width=180,bold=True)

    def select(self,active):
        self.update_style(selected=active,fill=TINT if active else PANEL,ink=BLUE if active else FG)

    def content(self,w,h,ink):
        mid=h//2
        shade=PANEL if self.selected else "#f0f5ff"
        self.create_oval(10,mid-17,44,mid+17,fill=shade,outline="")
        if self.local:
            self.create_text(27,mid,text="\ue8a5",font=(ICON,-16),fill=BLUE)
        else:
            for i,level in enumerate((3,6,10,5,8,3)):
                x=19+i*3
                self.create_line(x,mid-level,x,mid+level,fill=BLUE,width=2,capstyle="round")
        self.create_text(55,mid-10,text=self.caption,anchor="w",fill=ink,font=self.font)
        self.create_text(55,mid+11,text=self.subtitle,anchor="w",fill=MUTED,font=("Segoe UI",-13))
        if self.selected:
            self.create_oval(w-30,mid-9,w-12,mid+9,fill=BLUE,outline="")
            self.create_line(w-25,mid,w-22,mid+3,w-17,mid-3,width=2,fill="white")


class Prediction(tk.Canvas):
    """Linework inspired by the bearing's concentric races."""
    def __init__(self,parent,height):
        super().__init__(parent,bg=PANEL,highlightthickness=0,bd=0,width=180,height=height)
        self.answer=None
        self.bind("<Configure>",self.paint)

    def paint(self,event=None):
        w,h=self.winfo_width(),self.winfo_height()
        if w<20 or h<20:
            return
        self.delete("all")
        art=rounded(w,h,16,"#eaf2ff").copy()
        s=3
        layer=Image.new("RGBA",(w*s,h*s))
        pen=ImageDraw.Draw(layer)
        x,y=(w-56)*s,h*s/2
        for i in range(12):
            r=(20+i*3.4)*s
            pen.arc((x-r,y-r,x+r,y+r),-135+i*12,126+i*12,
                    fill=(37,99,224,215-i*15),width=5)
        for i in range(7):
            a=math.tau*i/7
            cx=x+12*s*math.cos(a)
            cy=y+12*s*math.sin(a)
            pen.ellipse((cx-8,cy-8,cx+8,cy+8),fill=BLUE)
        layer=layer.resize((w,h),Image.Resampling.LANCZOS)
        mask=art.getchannel("A")
        art.alpha_composite(layer)
        art.putalpha(mask)
        self.art=ImageTk.PhotoImage(art)
        self.create_image(0,0,image=self.art,anchor="nw")
        self.create_text(17,h/2-18,text="模型预测",fill="#49628b",anchor="w",font=(FONT,-13))
        self.create_text(16,h/2+10,text=self.answer or "等待诊断",fill="#164ebb",anchor="w",font=(FONT,-24,"bold"))


class Meter(tk.Canvas):
    def __init__(self,parent):
        super().__init__(parent,bg=PANEL,width=150,height=7,bd=0,highlightthickness=0)
        self.amount,self.color=0,BLUE
        self.bind("<Configure>",self.paint)

    def set_value(self,amount,color):
        self.amount,self.color=amount,color
        self.paint()

    def paint(self,event=None):
        self.delete("all")
        width=self.winfo_width()
        if width>8:
            self.create_line(4,3,width-4,3,fill="#eaf0fa",width=6,capstyle="round")
            if self.amount:
                self.create_line(4,3,max(5,width*self.amount-4),3,fill=self.color,width=6,capstyle="round")
