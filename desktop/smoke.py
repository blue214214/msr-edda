"""Run the actual GUI and threaded inference, with no interaction required."""
import json
from pathlib import Path
import time
from types import SimpleNamespace
import tkinter as tk
import numpy as np
from PIL import ImageGrab
from desktop import core


def check(app, folder):
    folder.mkdir(parents=True,exist_ok=True)
    root=app.root
    root.geometry("1280x720+0+0")
    root.report_callback_exception=lambda cls, exc, tb:app.errors.append(str(exc))

    def wait(seconds=.3, expected_failure=False):
        start=time.monotonic()
        while time.monotonic()-start<seconds or app.busy:
            root.update()
            time.sleep(.015)
            assert time.monotonic()-start<120, "timeout"
        root.update()
        if expected_failure:
            assert len(app.errors)==1 and "未切换模型" in app.errors[0],app.errors
            app.errors.clear()
        assert not app.errors, app.errors

    def capture(name):
        wait()
        im=ImageGrab.grab(window=int(root.wm_frame(),16))
        im.save(folder/(name+".png"))

    wait(1)
    assert app.result and app.signal.label==0
    results=[app.result]
    capture("dashboard")
    app.page(3)
    bench=app.benchmark
    bench.go.invoke()
    wait()
    assert len(bench.result["models"])==3 and app.result==results[0]
    np.testing.assert_allclose(next(iter(bench.result["models"].values()))[0],app.result["prob"])
    capture("models")
    bench.save(folder/"当前选区对比.json")
    bench.modes[1].invoke()
    bench.go.invoke()
    wait()
    assert len(bench.result["metrics"])==3
    bench.save(folder/"四段样本对比.json")
    capture("metrics")
    bench.modes[0].invoke()
    app.page(0)
    assert app.runbtn.winfo_height() >= 30
    for chart in app.charts:
        left, right=chart.ax.get_xlim()
        chart.zoom(SimpleNamespace(xdata=(left+right)/2,step=1))
        assert chart.ax.get_xlim()[1] < right
        chart.reset()
    app.page(1)
    capture("experiment")
    app.page(2)
    capture("guide")
    # Exercise the same weight switch used by the model page without a file picker.
    import tempfile
    import torch
    with tempfile.TemporaryDirectory() as temp:
        prev=app.engine
        bad=Path(temp)/"错误权重.pt"
        torch.save({"model_state":{}},bad)
        app.switch_model(bad)
        wait(expected_failure=True)
        assert app.engine is prev and app.result==results[0]
        external=Path(temp)/"调试模型导出的参数.pth"
        torch.save(prev.model.state_dict(),external)
        bench.set_paths((external,))
        bench.start()
        wait()
        assert len(bench.result["models"])==4 and app.engine is prev
        app.switch_model(external)
        wait()
        assert not bench.result and not bench.paths
        assert app.result is None and app.engine.path==external and app.savebtn.disabled
        app.diagnose()
        wait()
        np.testing.assert_allclose(app.result["prob"],results[0]["prob"])
        assert app.result["version"]!=prev.version
        app.model_buttons[1].invoke()
        wait()
        assert app.engine.debug and not app.result
    for i in (1,2,3):
        app.samples[i].invoke()
        app.runbtn.invoke()
        wait()
        assert app.result and app.signal.label==i
        results.append(app.result)
    from desktop.comparison import show
    predictions=folder/"演示样本预测.json"
    predictions.write_text(json.dumps({"y_true":list(range(4)),
        "models":{"MSR-EDDA":[r["prob"] for r in results]}}),encoding="utf-8")
    show(root,predictions)
    wait()
    for d in root.winfo_children():
        if isinstance(d,tk.Toplevel):
            ImageGrab.grab(window=int(d.wm_frame(),16)).save(folder/"comparison.png")
            d.destroy()
    data=core.demo(1).values
    csv=folder/"现场验证.csv"
    np.savetxt(csv,np.column_stack((np.arange(len(data)),data)),delimiter=",",header="序号,振动",comments="",encoding="utf-8")
    app.load_file(csv,50000,1,True)
    wait()
    assert np.array_equal(app.signal.values,data) and not app.result
    app.select(1024,9216)
    wait()
    app.runbtn.invoke()
    wait()
    assert app.result and app.result["windows"]==7
    assert len(app.charts[1].x)==4097
    assert all(c.ax.lines and c.widget.winfo_ismapped() for c in app.charts)
    app.save(folder/"诊断报告.html")
    app.save(folder/"诊断报告.json")
    assert app.engine.version in (folder/"诊断报告.html").read_text(encoding="utf-8")
    assert json.loads((folder/"诊断报告.json").read_text(encoding="utf-8"))["pred"]==app.result["pred"]
    results.append(app.result)
    capture("csv")
    root.destroy()
    (folder/"passed.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
