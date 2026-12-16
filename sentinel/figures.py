"""Twenty figures with numerical source tables, for smoke and full runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd

from .data import mix, pcm
from .dsp import ranking

INK, SEA, GOLD, RED, BLUE = "#192f45", "#007f79", "#C28015", "#BE4C3F", "#4669BE"
NAMES = ["A", "B", "C_BALANCED", "D_BALANCED"]
LABELS = ["A · Sliding", "B · Full", "C · Fixed", "D · NSSE"]
COLORS = [INK, BLUE, GOLD, SEA]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Pool event counts before computing rates. Negative benchmark remains separate."""
    s = df[df.condition != "negative"].groupby("name").sum(numeric_only=True)
    s["recall"] = s.tp/s.keywords
    s["precision"] = s.tp/(s.tp+s.fp).clip(lower=1)
    s["f1"] = 2*s.tp/(2*s.tp+s.fn+s.fp)
    s["false_per_hour"] = s.fp*3600/s.seconds
    s["rate"] = s.recurrences/s.seconds
    s["mean_bins"] = s.candidate_bins/s.candidates.clip(lower=1)
    s["ops_per_second"] = s.tracked_ops/s.seconds
    return s


def render(cfg: dict, out: Path, model) -> None:
    plt.rcParams.update({"font.size":10, "axes.spines.right":False, "axes.spines.top":False,
                         "axes.titleweight":"bold", "axes.labelcolor":INK, "text.color":INK,
                         "axes.edgecolor":"#A7B6C4", "xtick.color":INK,"ytick.color":INK,
                         "svg.fonttype":"none", "svg.hashsalt":"sentinel", "figure.dpi":110})
    directory, metrics = out/"figures", out/"metrics"
    a = cfg["audio"]
    bins = np.array(a["bins"])
    names = []
    def load(file):
        return pd.read_csv(metrics / (file+".csv"))
    def save(fig, name, title):
        names.append([name, title])
        fig.suptitle(title, x=.015, ha="left", fontsize=15, weight="bold")
        for ext in ("svg", "png"):
            fig.savefig(directory / f"{name}.{ext}", bbox_inches="tight", dpi=165,
                        metadata={"Date":None} if ext == "svg" else {})
        svg = directory / f"{name}.svg"
        lines = svg.read_text(encoding="utf8").splitlines()
        svg.write_text("\n".join(line.rstrip() for line in lines)+"\n", encoding="utf8")
        plt.close(fig)
    def one(y, x, size=(8,3.6)):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.set(xlabel=x, ylabel=y)
        ax.grid(axis="y", color="#DFE6EB", linewidth=.7)
        ax.set_axisbelow(True)
        return fig, ax
    def freqs(ax):
        ax.set_xticks(range(len(bins)), bins, rotation=45, ha="right")

    source = pd.read_csv(metrics/"annotations_10.csv.gz")
    row = source[source.label == 0].iloc[0]
    if not (Path("data/v2")/row.speech).exists() and (metrics/"waveforms.csv.gz").exists():
        wave = pd.read_csv(metrics/"waveforms.csv.gz")
        x, t = wave.clean.to_numpy(), wave.ms.to_numpy()
    else:
        x = pcm(Path("data/v2")/row.speech, a["rate"])
        x = np.pad(x[:a["rate"]], (0, max(0,a["rate"]-len(x))))
        path = Path("data/v2/_background_noise_") / row.source
        if not path.exists():
            path = next(Path(e["path"]) for e in cfg["external"] if Path(e["path"]).name == row.source)
        offset = int(row.offset) + cfg["detector"]["startup"]*a["frame"]
        noise = pcm(path,a["rate"])[offset:offset+len(x)]
        t = 1000*np.arange(len(x))/a["rate"]
        wave = pd.DataFrame(dict(ms=t, clean=x, frame=np.arange(len(x))//a["frame"]))
        for snr in cfg["evaluation"]["snrs"][1:]:
            wave[str(snr)] = mix(x, noise, snr)
        wave.to_csv(metrics/"waveforms.csv.gz", index=False)
        (metrics/"waveform_source.json").write_text(json.dumps(dict(
            speech=row.speech, noise=row.source, offset=offset),indent=2))
    fig, ax = one("Amplitude (FS)", "Time from clip start (ms)")
    ax.plot(t, x, color=SEA, lw=.7)
    ax.set_xlim(0, t[-1])
    save(fig,"01_waveform","Held-out GO recording")
    f = a["frame"]
    start = max(0,min(len(x)//f-6, np.argmax(abs(x))//f-2))*f
    fig, ax = one("Amplitude (FS)", "Time from clip start (ms)")
    for i in range(6):
        idx = slice(start+i*f, start+(i+1)*f)
        ax.axvspan(t[idx][0], t[idx][-1], color=[SEA,BLUE][i%2], alpha=.10)
        ax.plot(t[idx], x[idx], color=[SEA,BLUE][i%2], lw=1)
    ax.margins(x=0)
    save(fig,"02_frames",f"Six consecutive {f}-sample analysis frames")
    fig, axes = plt.subplots(5, 1, sharex=True, sharey=True, figsize=(8,6),layout="constrained")
    for ax, col in zip(axes, ["clean", "20","10","0","-5"]):
        ax.plot(t, wave[col], color=SEA if col=="clean" else BLUE, lw=.4)
        ax.set_ylabel("Clean" if col=="clean" else col+" dB", rotation=0, ha="right", va="center")
        ax.margins(x=0)
    ax.set_xlabel("Time (ms)   ·   Shared amplitude scale (FS)")
    save(fig,"03_mixtures","Identical speech and background excerpt across SNRs")
    tracking = load("tracking")
    seconds = tracking.frame * f/a["rate"]
    fig, ax = one("Mean absolute amplitude (FS)", "Monitored time (s)")
    for col,color in zip(["level","floor","threshold"], [INK,SEA,RED]):
        ax.plot(seconds, tracking[col], color=color, label=col.title(), lw=1.3)
    ax.legend(frameon=False, ncol=3)
    save(fig,"04_threshold","Detector tracking during the 10 dB stream")
    powers = tracking[list(map(str, bins))].to_numpy()
    fig, ax = one("Frequency (Hz)", "Monitored time (s)",(8.4,4.8))
    im = ax.imshow(10*np.log10(powers.T.clip(min=a["log_floor"])), aspect="auto", origin="lower",
                   extent=(0, seconds.max(), -.5,len(bins)-.5), cmap="viridis", interpolation="nearest")
    ax.set_yticks(range(len(bins)), bins)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Estimated power (dB re 1 FS²)")
    save(fig,"05_noise","Stored background spectrum with stale-bin fallback")
    importance = model.importance
    order = ranking(importance, powers, cfg["noise"])
    ranks = np.argsort(order, axis=1)+1
    df = pd.DataFrame(ranks, columns=bins)
    df.insert(0,"seconds",seconds)
    df.to_csv(metrics/"ranks.csv", index=False)
    pd.DataFrame(dict(hz=bins, fisher=importance)).to_csv(metrics/"importance.csv", index=False)
    fig, ax = one("Mean Fisher score", "Frequency (Hz)")
    ax.bar(range(len(bins)), importance, color=SEA)
    freqs(ax)
    save(fig,"06_importance","Discriminative importance learned from training data")
    fig, ax = one("Frequency (Hz)", "Monitored time (s)",(8.4,4.8))
    im = ax.imshow(ranks.T, aspect="auto", origin="lower", extent=(0, seconds.max(),-.5,len(bins)-.5),
                   cmap="viridis_r", interpolation="nearest", vmin=1, vmax=16)
    ax.set_yticks(range(len(bins)), bins)
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Rank (1 = first)", ticks=[1,4,8,12,16])
    save(fig,"07_ranking","Ranking implied by each stored noise snapshot")
    examples = json.loads((metrics/"examples.json").read_text())
    ex = [(condition, v["D_BALANCED"]) for condition,v in examples.items() if v["D_BALANCED"]]
    fig, ax = one("Probability or margin", "Cumulative frequency bins")
    if ex:
        cond, sample = max(ex, key=lambda item:len(item[1]["trace"]))
        y = np.array(sample["trace"])
        for i, name in enumerate(["P(GO)", "GO margin"]):
            ax.plot([4,8,16][:len(y)], y[:,i], "o-", color=[SEA,BLUE][i], label=name)
        ax.set_xticks([4,8,16])
        ax.legend(frameon=False)
        ax.set_ylim(-1.08,1.08)
        ax.set_title(f"{cond} stream  /  decision at {sample['end']/a['rate']:.3f} s", loc="left",fontsize=10)
    save(fig,"08_escalation","One BALANCED candidate through successive exits")
    history = load("history")
    for col, name, title in [("loss","09_loss","Cross-entropy loss"),
                             ("accuracy","10_performance","Class-balanced performance")]:
        fig, ax = one("Loss" if col=="loss" else "Accuracy", "Epoch")
        for prefix,label,color in [("","Training",INK),("val_","Validation",SEA)]:
            ax.plot(history.epoch, history[prefix+col], lw=2, color=color, label=label)
        ax.legend(frameon=False)
        save(fig,name,title)
    cm = load("confusion")
    fig, axes = plt.subplots(1,3,figsize=(10,3.6),layout="constrained")
    for ax,n in zip(axes,[4,8,16]):
        values = cm.loc[cm.bins==n].values[:,2:]
        norm = values/values.sum(1,keepdims=True)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i,j in np.ndindex(3,3):
            ax.text(j,i,str(values[i,j]),ha="center", va="center", color="white" if norm[i,j]>.55 else INK)
        ax.set_xticks(range(3),["GO","Other","BG"])
        ax.set_yticks(range(3),["GO","Other","BG"])
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"{n} bins")
    save(fig,"11_confusion","Clean clip counts · shading shows fraction of each true class")
    df = load("streams")
    s = aggregate(df)
    conds = list(map(str, cfg["evaluation"]["snrs"]))
    for col, name, title in [("recall","12_recall","End-to-end keyword recall"),
                             ("f1","13_f1","Event-level F1 score")]:
        fig, ax = one("Recall (%)" if col=="recall" else "F1 (%)", "Speech condition (SNR in dB)")
        for n,label,color,marker in zip(NAMES,LABELS,COLORS,["o","s","^","D"]):
            subset = df[df.name == n].set_index("condition").loc[conds]
            ax.plot(conds, 100*subset[col], marker=marker, color=color, label=label)
        ax.legend(frameon=False, ncol=4, loc="upper center",fontsize=9)
        ax.set_ylim(0,113)
        save(fig,name,title)
    neg = df[df.condition == "negative"].set_index("name").loc[NAMES]
    fig, ax = one("False wakes per hour", "Architecture")
    ax.bar(LABELS, neg.false_per_hour, color=COLORS,
           yerr=[neg.false_per_hour-neg.low95,neg.high95-neg.false_per_hour], capsize=5)
    save(fig,"14_false_wakes","Negative stream · nominal 95% Poisson intervals")
    fig, ax = one("Million recurrence steps per second", "Architecture")
    ax.bar(LABELS,s.loc[NAMES].rate/1e6,color=COLORS)
    save(fig,"15_work","Spectral workload including background refreshes")
    modes = list(cfg["modes"])
    fig, ax = one("Completed candidates (%)", "NSSE operating mode")
    bottom = np.zeros(len(modes))
    group = s.loc[["D_"+m for m in modes]]
    for n, color in zip([4,8,16], [SEA,BLUE,INK]):
        values = 100*group[f"exit_{n}"]/group.candidates.clip(lower=1)
        ax.bar(modes,values,bottom=bottom,label=f"{n} bins",color=color)
        bottom += values
    ax.set_ylim(0,117)
    ax.legend(frameon=False, ncol=3,loc="upper center")
    save(fig,"16_utilization","Where NSSE stops computing")
    latency = load("latency")
    fig, ax = one("Matched wakes", "Latency from clip start (ms)")
    edges = np.linspace(1000*cfg["evaluation"]["match_seconds"][0],
                        1000*cfg["evaluation"]["match_seconds"][1], 29)
    for n,label,color in zip(NAMES,LABELS,COLORS):
        ax.hist(latency[latency.name == n].ms, bins=edges, color=color, label=label, histtype="step", lw=2)
    ax.legend(frameon=False)
    save(fig,"17_latency","Time to a matched software interrupt")
    fig, ax = one("Recall (%)", "Million Goertzel recurrence steps per second")
    for kind, label, color, marker in zip("ABCD", LABELS, COLORS, ["o","s","^","D"]):
        ids = [kind] if kind in "AB" else [kind+"_"+mode for mode in modes]
        ax.scatter(s.loc[ids].rate/1e6, s.loc[ids].recall*100, s=64, color=color, marker=marker,
                   label=label, alpha=.86, edgecolors="white")
    ax.margins(.12,.3)
    ax.legend(frameon=False,loc="upper center", ncol=4,fontsize=9)
    save(fig,"18_tradeoff","Test recall and workload at frozen validation settings")
    selection = load("selection")
    sums = selection[(selection.name=="D_BALANCED") & (selection.condition!="negative")].groupby("hz").sum(numeric_only=True)
    fig, ax = one("Candidates selecting bin (%)", "Frequency (Hz)")
    for column, color, label in [("chosen",BLUE,"Any stage"),("first4",SEA,"First four")]:
        ax.bar(range(len(bins)),100*sums.loc[bins,column]/max(1,s.loc["D_BALANCED","candidates"]),
               color=color,label=label,width=.8 if column=="chosen" else .45)
    freqs(ax)
    ax.set_ylim(0,118)
    ax.legend(frameon=False,ncol=2,loc="upper right")
    save(fig,"19_selection","NSSE selection by frequency · BALANCED")
    fig, axes = plt.subplots(1,3,figsize=(9,3.6),layout="constrained")
    for ax,col,factor,title in zip(axes,["recall","false_per_hour","rate"],[100,1,1e-6],
                                  ["Recall (%)","False wakes / h","M steps / s"]):
        values = s.loc[["C_BALANCED","D_SHARED"],col]*factor
        bars = ax.bar(["Fixed","Dynamic"],values,color=[GOLD,SEA],width=.62)
        ax.set_title(title,fontsize=11)
        ax.bar_label(bars,fmt="%.2f",padding=3)
        ax.set_ylim(0,1.25*max(.01,max(values)))
    save(fig,"20_ablation","Isolating noise-aware ordering · identical exit thresholds")
    (metrics/"figures.json").write_text(json.dumps(names,indent=2))
