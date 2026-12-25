from html import escape
import json
from pathlib import Path

import numpy as np

from desktop.core import LABELS, CODES, envelope, spectrum


def plot(title, x, y):
    xx, yy = envelope(x, y, 1800)
    height = float(np.ptp(yy)) or 1
    points = " ".join(f"{a:.2f},{b:.2f}" for a,b in
                      zip((xx-x[0])*840/(x[-1]-x[0]), 112-(yy-yy.min())*108/height))
    return f"""<section><b>{title}</b>　幅值范围 {y.min():.5g} 至 {y.max():.5g}
    <svg viewBox="0 0 840 118" width="100%"><polyline stroke="#2263da" stroke-width="0.9"
    fill="none" points="{points}"/></svg><div class="line"><span>{x[0]:.5g}</span>
    <span>{x[-1]:.6g}</span></div></section>"""


def write_report(path, signal, result):
    r = result
    a, b = r["start"], r["stop"]
    y = signal.values[a:b].astype(float)
    f, amp = spectrum(y, signal.rate)
    truth = LABELS[signal.label] if signal.label is not None else "未知"
    record = dict(**r, file=signal.name, source=signal.source, rate=signal.rate,
                  samples=len(signal.values), offset=signal.offset, labels=LABELS, reference=truth)
    if Path(path).suffix.lower() == ".json":
        Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    bars = "".join(f'<td>{name} {CODES[i]}<h3>{p:.4%}</h3><div style="background:#2363de;height:5px;width:{100*p}%"></div></td>'
                   for i,(name,p) in enumerate(zip(LABELS, r["prob"])))
    mismatch = "采样率与训练数据不同，未重采样。" if signal.rate != 50000 else ""
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>MSR-EDDA 诊断报告</title>
    <style>body{{font:14px/1.65 "Microsoft YaHei",sans-serif;max-width:900px;color:#18334b;margin:24px auto;padding:0 18px}}
    header,.line{{display:flex;justify-content:space-between;align-items:center}}h1,h3{{margin:4px 0}}
    header{{border-bottom:3px solid #225ccc}}aside{{background:#fff1d8;color:#8a4b07;padding:10px;border-radius:10px}}
    section{{margin:12px 0;break-inside:avoid}}table{{width:100%;table-layout:fixed}}td{{background:#eff5ff;padding:10px;border-radius:10px}}
    svg{{display:block;background:#f6f9fc}}footer{{border-top:1px solid #cad6e0;padding-top:8px;font-size:12px}}
    @media print{{body{{margin:0;font-size:12px}}@page{{size:A4;margin:14mm}}}}</style>
    <header><h1>MSR-EDDA　轴承诊断报告</h1>{r["time"]}</header>
    <p>{escape(signal.name)}　|　{escape(signal.source)}　|　样本标签　{truth}<br>
    采样率 {signal.rate:g} Hz　·　全长 {len(signal.values):,} 点　·　选区 [{a}, {b})　·　时长 {(b-a)/signal.rate:.6g} s<br>
    原文件起点 {signal.offset+a:,}　·　均方根 {np.sqrt(np.mean(y*y)):.6g}　·　频谱峰值 {f[amp.argmax()]:.5g} Hz</p>
    <aside>{r["status"]}。仅供科研演示，复核阈值尚未验证，未启用自动提示。{mismatch}</aside>
    <div class="line"><h2>模型预测　{LABELS[r["pred"]]}</h2><b>证据不确定性 u　{r["u"]:.4%}</b></div>
    <table><tr>{bars}</tr></table>
    {plot("振动波形 / ms", np.arange(a,b)*1000/signal.rate, y)}
    {plot("单边 FFT / Hz　去均值 · Hann 窗", f, amp)}
    <footer>MS-ResCNN + C1　·　CPU　·　2,048 点窗 / 1,024 点步长，末尾补齐完整窗，逐窗标准化<br>
    {r["windows"]} 窗的类别概率和 u = 4 / Σα 分别取均值。u 表示证据不足程度，不等于误判概率。<br>
    MSR-EDDA　权重 SHA-256　{r["version"]}</footer></html>"""
    Path(path).write_text(html, encoding="utf-8")
