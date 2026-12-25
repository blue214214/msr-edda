"""Numerical and file regressions. Run after desktop.prepare."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
from desktop import core
from desktop import benchmark, baselines
from desktop.comparison import evaluate


class Tests(unittest.TestCase):
    def test_model_comparison(self):
        current=core.Engine(core.ASSETS/"best.pt")
        signal=core.demo(2)
        result=benchmark.run(current,(),signal,1024,9216)
        self.assertEqual(result["inputs"][0]["windows"],7)
        self.assertNotIn("metrics",result)
        self.assertEqual(len(result["models"]),3)
        for name in baselines.METHODS:
            self.assertEqual(result["uncertainty"][name],[None])
            np.testing.assert_allclose(np.sum(result["models"][name]),1)
        with self.assertRaisesRegex(ValueError,"重复"):
            benchmark.run(current,[current.path],signal,0,2048)
        batch=benchmark.run(current,(),signal,0,2048,True)
        self.assertEqual(batch["y_true"],[0,1,2,3])
        for name,ps in batch["models"].items():
            accuracy=np.mean(np.argmax(ps,axis=1)==np.arange(4))
            self.assertEqual(batch["metrics"][name]["accuracy"],accuracy)
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"对比.json"
            file.write_text(json.dumps(batch),encoding="utf-8")
            self.assertEqual(len(evaluate(file)),3)

    def test_current_architecture(self):
        import torch
        from src.models.msr_edda import MSREDDA
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"v2.pt"
            net=MSREDDA().eval()
            torch.save({"model_state":net.state_dict()},file)
            loaded=core.Engine.checked(file)
            x=torch.from_numpy(loaded.windows(core.demo(1),0,2048)[:,None,:])
            np.testing.assert_allclose(net.predict(x)["prob"],loaded.model.predict(x)["prob"])

    def test_csv(self):
        path=core.ROOT/"data"/"JNU"/"n800_3_2.csv"
        if path.exists():
            signal=core.read_csv(path,50000)
            self.assertTrue(np.array_equal(signal.values[-16384:],core.demo(0).values))
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"样本.csv"
            file.write_text("时间,加速度\n0,1\n1,2\n2,3\n3,4",encoding="gb18030")
            self.assertEqual(core.read_csv(file,4000,1).values.tolist(),[1,2,3,4])
            for invalid in ["", "1\n2", "1\n2\nNaN\n4","1\n2\nabc\n4"]:
                file.write_text(invalid)
                with self.assertRaises(ValueError):
                    core.read_csv(file,50000)

    def test_spectrum(self):
        x=4+2*np.sin(np.arange(50000)*2*np.pi*1560/50000)
        f,y=core.spectrum(x,50000)
        self.assertEqual(f[y.argmax()],1560)
        self.assertAlmostEqual(y.max(),2,places=5)
        xx,yy=core.envelope(f,y)
        self.assertEqual(yy.max(),y.max())
        self.assertTrue(np.all(np.diff(xx)>=0))

    def test_inference(self):
        import torch
        from src.data.datasets import BearingDataset
        engine=core.Engine(core.ASSETS/"best.pt")
        for i in range(4):
            signal=core.demo(i)
            result=engine.predict(signal,0,2048)
            x=BearingDataset(signal.values[None,:2048]).windows
            with torch.no_grad():
                ref=engine.model.C1(engine.model.G(torch.from_numpy(x)))
            np.testing.assert_allclose(ref["p"].numpy()[0], result["prob"])
            self.assertAlmostEqual(ref["u"].item(),result["u"])
        with self.assertRaises(ValueError):
            engine.predict(signal,0,2047)
        with self.assertRaises(ValueError):
            engine.predict(core.Signal(np.ones(2048),50000,"",""),0,2048)

    def test_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"predictions.json"
            p.write_text(json.dumps({"y_true":[0,1,2],"models":{"test":[[.9,.1,0,0],[.6,.4,0,0],[.6,0,.4,0]]}}))
            _,acc,_,cm,cov,risk=evaluate(p)[0]
            self.assertEqual(acc,1/3)
            np.testing.assert_allclose(cov,[1/3,1])
            np.testing.assert_allclose(risk,[0,2/3])
            self.assertEqual(cm.sum(),3)
            p.write_text('{"y_true":[0],"models":{"bad":[[1,1,0,0]]}}')
            with self.assertRaises(ValueError):
                evaluate(p)


if __name__=="__main__":
    unittest.main()
