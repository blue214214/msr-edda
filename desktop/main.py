import multiprocessing
import os
from pathlib import Path
import sys
import traceback


def main():
    import tkinter as tk
    from desktop.ui import App
    root = tk.Tk()
    test = len(sys.argv)==3 and sys.argv[1]=="--self-test"
    app = App(root, test)
    if test:
        from desktop.smoke import check
        check(app, Path(sys.argv[2]))
    else:
        root.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    try:
        main()
    except Exception:
        path = Path(os.environ.get("TEMP", ".")) / "MSR-EDDA-error.log"
        path.write_text(traceback.format_exc(), encoding="utf-8")
        if sys.stderr:
            traceback.print_exc()
        elif "--self-test" not in sys.argv:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, f"运行失败，错误记录位于 {path}", "MSR-EDDA", 16)
        sys.exit(1)
