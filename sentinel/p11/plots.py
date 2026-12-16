"""Render plots and audit tables solely from saved measurements."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from .analysis import generate

INK,TEAL,RED,GOLD,BLUE="#15334a","#007c76","#b64336","#b87915","#3d66ad"


def draw(out: Path):
    cfg=json.loads((out/"m5/frozen.json").read_text())["config"]
    primary=str(cfg["seed"])
    stats=generate(out)
    metrics=pd.read_csv(out/"m6/metrics.csv")
    directory=out/"figures"
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,"text.color":INK,
                         "axes.labelcolor":INK,"axes.edgecolor":"#93a8b6","ytick.color":INK,
                         "xtick.color":INK,"font.size":10,"axes.titleweight":"bold","svg.fonttype":"none",
                         "svg.hashsalt":"sentinel-11"})
    def chart(title,x,y):
        fig,ax=plt.subplots(figsize=(8.6,4.2),layout="constrained")
        ax.set(xlabel=x,ylabel=y)
        ax.set_title(title,loc="left",fontsize=14,pad=13)
        ax.grid(axis="y",color="#dce3e8",lw=.7)
        ax.set_axisbelow(True)
        return fig,ax
    def save(fig,stem):
        for ext in ("png","svg"):
            path=directory/f"{stem}.{ext}"
            fig.savefig(path,dpi=160,metadata={"Date":None} if ext=="svg" else {})
            if ext=="svg":
                path.write_text("\n".join(s.rstrip() for s in path.read_text(encoding="utf8").splitlines())+"\n",encoding="utf8")
        plt.close(fig)
    fig,ax=chart("Aligned development windows","GO recall (%)","GO precision (%)")
    for name,c in zip(["R0","R1","R2","R3","FINE","R4"],[INK,"#8595a3",GOLD,BLUE,RED,TEAL]):
        df=pd.read_csv(out/f"m2/pr_{name}.csv.gz")
        ax.plot(100*df.recall,100*df.precision,color=c,label=name,lw=1.7)
    ax.legend(ncol=3,frameon=False,loc="lower left")
    save(fig,"01_recognizers")
    means=pd.read_csv(out/"m3/means.csv",index_col=0).loc[
        ["legacy","rolling","single128","retry64","retry128","retry256"]]
    fig,ax=chart("An opportunity to decide is only the first step","Capture schedule","Development GO events (%)")
    pos=np.arange(len(means))
    for j,(key,label,c) in enumerate([("opportunity","Timed opportunity",BLUE),
                           ("unique_opportunity","Unique assignment",TEAL),("recall","Recall at 0.41",INK)]):
        ax.bar(pos+(j-1)*.25,means[key]*100,width=.24,label=label,color=c)
    ax.set_xticks(pos,["Original","Rolling","128 ms\nsingle","64 ms\nretry","128 ms\nretry","256 ms\nretry"])
    ax.set_ylim(0,119)
    ax.legend(ncol=3,frameon=False,loc="upper center")
    save(fig,"02_capture")
    curve=pd.read_csv(out/f"m4/curve_{primary}.csv.gz")
    fig,ax=chart("Calibration at a fixed cooldown","False wakes per negative hour","GO recall (%)")
    for rule,confirm,label,color in [("probability",False,"Probability",INK),("odds",False,"Margin",GOLD),
                                     ("odds",True,"Margin + confirmation",TEAL)]:
        subset=curve[(curve.rule==rule)&(curve.confirmation==confirm)&curve.cooldown]
        frontier=subset.groupby("negative_h").recall.max().cummax()
        ax.step(frontier.index,frontier*100,where="post",label=label,color=color,lw=2)
    ax.set_xscale("symlog",linthresh=1)
    ax.axvline(1,color=RED,ls="--",label="1 wake/h")
    ax.set_ylim(-2,102)
    ax.legend(ncol=2,frameon=False,loc="upper left")
    save(fig,"03_calibration")
    conds=list(map(str,cfg["snrs"]))
    ci=pd.read_csv(out/"summary/intervals.csv")
    fig,ax=chart("Frozen verifier on the confirmation cohort","Speech condition (SNR in dB)","GO recall (%)")
    x=np.arange(len(conds))
    for j,(seed,c) in enumerate(zip(cfg["fit_seeds"],[TEAL,BLUE,GOLD])):
        table=ci[(ci.policy=="full_"+str(seed))&(ci.reference=="absolute")].set_index("condition").loc[conds]
        ax.errorbar(x+.07*(j-1),table.estimate*100,yerr=[(table.estimate-table.low).clip(lower=0)*100,
                    (table.high-table.estimate).clip(lower=0)*100],marker="o",capsize=4,label=f"Seed {seed}",color=c)
    ax.set_xticks(x,conds)
    ax.legend(frameon=False)
    save(fig,"04_confirmation")
    order=["B","C","D","E1","E4"]
    t=stats.loc[order]
    fig,ax=chart("Where the Goertzel work went","Shared thresholds · speech + negative timelines","Thousand recurrence steps / s")
    base=np.zeros(len(order))
    for key,label,c in [("total_valid","GO-overlap windows",TEAL),("total_unwanted","Other windows",BLUE),
                        ("total_idle","Idle refresh",GOLD),("total_incomplete","Incomplete scan",RED)]:
        y=t[key].to_numpy()/((t.hours+t.negative_hours).to_numpy()*3600000)
        ax.bar(order,y,bottom=base,color=c,label=label,width=.6)
        base+=y
    ax.set_ylim(0,max(base)*1.25+.1)
    ax.legend(ncol=2,loc="upper center",frameon=False,fontsize=9)
    save(fig,"05_work")
    be=pd.read_csv(out/"summary/break_even.csv")
    be=be[(be.control=="C")&(~be.removed)].groupby("policy").sum(numeric_only=True).loc[["D","E1","E4"]]
    fig,ax=chart("Do the avoided bins pay for noise estimation?","Relative to C · shared thresholds","Million recurrence steps")
    for offset,key,label,c in [(-.19,"candidate_saved","Candidate work avoided",TEAL),(.19,"overhead","Noise work added",GOLD)]:
        bars=ax.bar(np.arange(3)+offset,be[key]/1e6,width=.37,label=label,color=c)
        ax.bar_label(bars,fmt="%.2f",padding=3)
    ax.axhline(0,lw=.8,color=INK)
    ax.set_xticks(np.arange(3),["Periodic D","Guarded E1","Guarded E4"])
    ax.margins(y=.28)
    ax.legend(frameon=False,ncol=2,loc="upper center")
    save(fig,"06_break_even")
    selected=metrics[(metrics.policy.isin(["full_"+primary,"early_"+primary]))&(~metrics.removed)]
    fig,ax=chart("Prefix rejection against the same verifier","Speech condition and long negative run","FFT frames / monitored second")
    for i,(path,c) in enumerate([("full",BLUE),("early",TEAL)]):
        sub=selected[selected.policy==path+"_"+primary].set_index("condition").loc[conds+["negative"]]
        ax.bar(np.arange(len(sub))+(i-.5)*.38,sub.fft/(sub.hours*3600),width=.37,label=path.title(),color=c)
    ax.margins(y=.23)
    ax.set_xticks(np.arange(6),conds+["Negative"])
    ax.legend(ncol=2,frameon=False,loc="upper center")
    save(fig,"07_prefix")
