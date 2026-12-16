"""Small procedural corpus for testing interfaces without any Speech Commands audio."""
from pathlib import Path
import numpy as np
from .bench import FS, Split


class Toy(Split):
    def read(self,name: str,length: int) -> np.ndarray:
        label,ident = name.split("/")
        i = int(ident)
        t = np.arange(length)/FS
        envelope = np.exp(-((t-.43)/.16)**2)
        freq = (375 if label=="go" else 900)+i%23
        return (.08*envelope*np.sin(2*np.pi*freq*t)).astype("f")


def fixtures(cfg: dict) -> dict:
    cfg["training"].update(go_views=2,others=48,background=16,epochs=2,batch=32,
                           steps_per_epoch=6,hard_count=8,mining_minutes=.25)
    cfg["fit_seeds"] = [cfg["seed"]]
    cfg["benchmark"].update(chunk_seconds=16,dev_words=4,cal_words=5,test_words=6,
                            calibration_hours=.01,final_hours=.01)
    parts = {}
    for i,role in enumerate(["train","dev","cal","test"]):
        words = [[f"go/{1000*i+j}" for j in range(8)],
                 [f"{'no' if j%2 else 'cat'}/{1000*i+j}" for j in range(60)]]
        bed = np.random.default_rng(i).normal(0,.01,FS*4).astype("f")
        parts[role] = Toy(Path("."),FS,words,{role:bed})
    return parts
