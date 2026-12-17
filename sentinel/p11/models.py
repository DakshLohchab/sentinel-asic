"""Comparable recognizers and frame features shared between offline and streaming code."""
import time
from pathlib import Path
import numpy as np
from scipy.fft import rfft
from scipy.special import softmax
import torch
from torch import nn
from sklearn.metrics import average_precision_score

from ..dsp import Bank
from ..learn import Model, mlp
from ..config import settings
from .bench import FRAME

BANK = Bank(settings()["audio"])
HANN = BANK.window.astype("f")
R0_PATH = next(Path("models/full").glob("*/model.npz"))


def filterbank() -> np.ndarray:
    """32 linear-in-Hz triangles with HTK Mel breakpoints and unit row areas."""
    edges = 700*(10**(np.linspace(0,2595*np.log10(1+8000/700),34)/2595)-1)
    f = np.fft.rfftfreq(FRAME, 1/16000)[None,:]
    left,center,right = (edges[i:i+32,None] for i in range(3))
    weights = np.maximum(0, np.minimum((f-left)/(center-left),(right-f)/(right-center)))
    return (weights/weights.sum(1,keepdims=True)).astype("f")


MEL = filterbank()


def frame_features(x: np.ndarray, family: str) -> np.ndarray:
    frames = x.reshape(-1,FRAME)
    if family=="goertzel":
        power = BANK.powers(frames)
    else:
        spectrum = rfft(frames*HANN,axis=1)
        power = (spectrum.real**2+spectrum.imag**2) @ MEL.T
    return np.log(power+1e-12).astype("f")


def family(name: str) -> str:
    return "goertzel" if name in ("R0","R1","R2") else "mel"


def view(x: np.ndarray,name: str) -> np.ndarray:
    """Batch of 64 frames to frequency-major group averages or full time series."""
    z = x.reshape(len(x),8,8,-1).mean(2) if name not in ("FINE","R4") else x
    z = z.transpose(0,2,1)
    return np.ascontiguousarray(z if name=="R4" else z.reshape(len(z),-1))


def network(name: str) -> nn.Module:
    if name=="R4":
        return nn.Sequential(nn.Conv1d(32,16,5,2,2),nn.ReLU(),nn.MaxPool1d(2),
                             nn.Conv1d(16,24,5,padding=2),nn.ReLU(),nn.AvgPool1d(4),
                             nn.Flatten(),nn.Linear(96,3))
    inputs = dict(R1=128,R2=128,R3=256,FINE=2048)
    return mlp(inputs[name],16 if name=="R1" else 32)


def macs(name: str) -> int:
    if name=="R4":
        return 32*16*32*5+16*24*16*5+96*3
    return dict(R0=2352,R1=131*16,R2=131*32,R3=259*32,FINE=2051*32)[name]


class Verifier:
    def __init__(self, name: str, net=None, mean=None, std=None):
        self.name,self.net,self.mean,self.std = name,net,mean,std
        self.family = family(name)
        if name=="R0":
            self.original = Model.load(R0_PATH)

    @property
    def params(self) -> int:
        return 2371 if self.name=="R0" else sum(x.numel() for x in self.net.parameters())

    def scores(self, frames: np.ndarray) -> np.ndarray:
        x = view(frames,self.name)
        if self.name=="R0":
            z = (x-self.original.mean.ravel())/self.original.std.ravel()
            return self.original.logits(np.c_[z,np.ones((len(z),16),np.float32)])
        with torch.inference_mode():
            return self.net(torch.from_numpy((x-self.mean)/self.std)).numpy()

    @classmethod
    def load(cls,path: Path):
        data = torch.load(path,weights_only=True,map_location="cpu")
        net = network(data["name"])
        net.load_state_dict(data["state"])
        return cls(data["name"],net.eval(),data["mean"].numpy(),data["std"].numpy())


def train(name: str, train_data: tuple, dev_data: tuple, config: dict, seed: int, path: Path,
          log: Path) -> Verifier:
    """Fixed steps per epoch. Keep development AP checkpoint and log progress."""
    if path.exists():
        return Verifier.load(path)
    start = time.perf_counter()
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,y = train_data
    vx,vy = dev_data
    x = view(x,name)
    mean = x.mean(0,dtype="d").astype("f")
    std = x.std(0,dtype="d").astype("f").clip(1e-4)
    features = torch.from_numpy((x-mean)/std)
    labels = torch.from_numpy(y)
    model = Verifier(name,network(name),mean,std)
    optim = torch.optim.AdamW(model.net.parameters(),lr=config["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    weights = torch.as_tensor(1./np.bincount(y)[y],dtype=torch.float32)
    best = -1
    temp = path.with_suffix(".best")
    for epoch in range(config["epochs"]):
        model.net.train()
        ids = torch.multinomial(weights,config["steps_per_epoch"]*config["batch"],replacement=True)
        total = 0
        for batch in ids.split(config["batch"]):
            optim.zero_grad(set_to_none=True)
            loss = loss_fn(model.net(features[batch]),labels[batch])
            loss.backward()
            optim.step()
            total += loss.item()
        model.net.eval()
        pred = softmax(model.scores(vx),axis=1)[:,0]
        ap = average_precision_score(vy==0,pred)
        if ap>best:
            best,at = ap,epoch+1
            torch.save(dict(name=name,state=model.net.state_dict(),
                            mean=torch.from_numpy(mean),std=torch.from_numpy(std)),temp)
        elapsed = time.perf_counter()-start
        with log.open("a") as f:
            print(f"{path.stem},{epoch+1},{total/config['steps_per_epoch']:.6f},{ap:.7f},{elapsed:.3f},{at}",file=f)
        print(f"{path.stem} epoch {epoch+1}, AP {ap:.4f}, elapsed {elapsed:.1f}s, best checkpoint {at}",flush=True)
    temp.replace(path)
    return Verifier.load(path)
