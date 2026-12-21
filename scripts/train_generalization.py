"""Train on one steel plant and German companies, validate and test on separate companies.

Run: OPENBLAS_NUM_THREADS=2 python -m scripts.train_generalization
Data source: Huber, Klempp, Becker, Weinhardt (2019), DOI 10.5445/IR/1000098027.
"""
from __future__ import annotations
import argparse, json, hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

from src.generalization import ROOT, MODEL_PATH, features

DATA = ROOT/"data/external/IndustrialElectricityConsumption.csv"
OUT = ROOT/"experiments/generalization"


def prepared_uci():
    """Preserve original chronological train, val and test boundaries exactly."""
    seq = np.load(ROOT/"outputs/prepared_sequences.npz")
    sc = np.load(ROOT/"outputs/scaler_parameters.npz")
    report = json.loads((ROOT/"outputs/preprocessing_report.json").read_text())
    mean,scale = float(sc["target_mean"].item()),float(sc["target_scale"].item())
    base = pd.Timestamp(report["date_min"])
    result={}
    offset=0
    for split,long_name in [("train","train"),("val","validation"),("test","test")]:
        stride=int(report["splits"][long_name]["stride"])
        take=4 if split=="train" else 1
        pos=np.arange(0,len(seq[f"X_{split}"]),take)
        p=np.maximum(seq[f"X_{split}"][pos,:,0]*scale+mean,0).astype(np.float32)
        y=np.maximum(seq[f"y_{split}"][pos]*scale+mean,0).astype(np.float32)
        starts=base + pd.to_timedelta((offset + pos*stride + 96)*15,unit="min")
        result[split]=(p,y,pd.DatetimeIndex(starts))
        offset+=int(report["split_rows"][long_name])
    return result


def company_windows(times, values, stride):
    """Keep only 192-step uninterrupted measured windows; no imputation."""
    s=pd.Series(values,index=times).sort_index()
    s=s[~s.index.duplicated(keep=False)]
    s=s[np.isfinite(s)&(s>=0)]
    s=s[s.index==s.index.floor("15min")]
    # split at true gaps, including missing and rejected observations
    loc=np.flatnonzero(s.index.to_series().diff().ne(pd.Timedelta(minutes=15)))
    ends=np.r_[loc[1:],len(s)]
    p,y,d=[],[],[]
    for a,b in zip(loc,ends):
        if b-a<192: continue
        seg=s.iloc[a:b]
        windows=np.lib.stride_tricks.sliding_window_view(seg.to_numpy(np.float32),192)[::stride]
        p.append(windows[:,:96]); y.append(windows[:,96:])
        d.append(seg.index[96:len(seg)-95:stride].to_numpy())
    if not p: raise ValueError("No complete observed windows")
    return np.concatenate(p),np.concatenate(y),pd.DatetimeIndex(np.concatenate(d))


def metrics(y,pred):
    err=np.abs(y-pred).astype(np.float64)
    den=float(y.sum(dtype=np.float64))
    return {"mae_kWh":float(err.mean()),"rmse_kWh":float(np.sqrt(np.mean(err**2))),
            "wape_pct":float(err.sum()/den*100) if den>0 else None,"windows":len(y)}


def score(groups, predicts):
    # Equal weight each meter, not each kWh or each window.
    return float(np.mean([metrics(y,pred)["wape_pct"] for (_,y,_),pred in zip(groups,predicts)]))


def decode(z,scale):
    return np.expm1(np.clip(z,0,np.log1p(20)))*scale[:,None]


def prepare():
    raw = pd.read_csv(DATA,sep=";",dtype=str)
    sites = list(raw.columns[2:])
    labels = dict(zip(sites,raw.iloc[0,2:]))
    raw=raw.iloc[1:].reset_index(drop=True)
    times=pd.DatetimeIndex(pd.to_datetime(raw.Datum+" "+raw.Uhrzeit,format="%Y-%m-%d %H:%M:%S"))
    perm=np.random.default_rng(42).permutation(sites).tolist()
    split={"train":sorted(perm[:17]),"val":sorted(perm[17:22]),"test":sorted(perm[22:])}
    sets={s:{} for s in ("train","val","test","seen_future")}
    uci=prepared_uci()
    for s in ("train","val","test"): sets[s]["UCI_steel"]=uci[s]
    inventory=[]
    for part,group in split.items():
        for name in group:
            raw_v=pd.to_numeric(raw[name],errors="coerce").to_numpy(float)
            v=raw_v/4 # The German dataset provides mean kW, not kWh.
            finite=np.isfinite(v)&(v>=0)
            measured=np.flatnonzero(finite)
            inventory.append({"site":name,"industry":labels[name],"group":part,
                              "valid_measurements":int(finite.sum()),"negative_excluded":int(np.sum(v<0)),
                              "first":str(times[measured[0]]),"last":str(times[measured[-1]])})
            if part=="train":
                # Reserve last 15% of each training company's time for temporal test.
                cut=measured[int(len(measured)*.85)]
                sets["train"][name]=company_windows(times[:cut],v[:cut],12)
                sets["seen_future"][name]=company_windows(times[cut:],v[cut:],96)
            else:
                sets[part][name]=company_windows(times,v,96)
    return sets,split,inventory


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=18)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);MODEL_PATH.parent.mkdir(parents=True,exist_ok=True)
    sets,split,inventory=prepare()
    p,y,d=zip(*sets["train"].values())
    past=np.concatenate(p); actual=np.concatenate(y); dates=pd.DatetimeIndex(np.concatenate(d))
    X,scale=features(past,dates)
    # Log target stabilizes extreme future/past ratios, with training-target cap.
    target=np.log1p(np.minimum(actual/scale[:,None],20)).astype(np.float32)
    val=list(sets["val"].values())
    val_feat=[features(p,d) for p,_,d in val]
    def preds(reg,group,feat):
        ans=[]
        for (p,_,_), (x,s) in zip(group,feat):
            pred=decode(reg.predict(x),s)
            pred[p.max(axis=1)==0]=0
            ans.append(pred)
        return ans
    def select(reg,kind,epoch):
        raw=preds(reg,val,val_feat)
        return min([(score(val,[alpha*q+(1-alpha)*p for q,(p,_,_) in zip(raw,val)]),alpha,kind,epoch)
                    for alpha in (.25,.50,.75,1.0)],key=lambda x:x[0])
    base=score(val,[p for p,_,_ in val])
    last=score(val,[np.repeat(p[:,-1:],96,axis=1) for p,_,_ in val])
    print(f"Train {len(X):,} windows, {len(sets['train'])} sites. Validation baseline yesterday {base:.3f}%, last {last:.3f}%",flush=True)
    ridge=Ridge(alpha=5).fit(X,target)
    r=select(ridge,"ridge",0);best=r
    best_params={"kind":"ridge","w0":ridge.coef_.T.copy(),"b0":ridge.intercept_.copy()}
    trials=[{"model":"ridge","epoch":0,"validation_macro_wape_pct":r[0],"blend":r[1]}]
    # Neural MLP is a lightweight shared model, independent of the specialized LSTMs.
    mlp=MLPRegressor(hidden_layer_sizes=(96,),activation="relu",solver="adam",alpha=.001,
                     batch_size=256,learning_rate_init=.002,random_state=42,max_iter=1,shuffle=True)
    for epoch in range(1,args.epochs+1):
        mlp.partial_fit(X,target)
        r=select(mlp,"mlp",epoch)
        trials.append({"model":"mlp","epoch":epoch,"validation_macro_wape_pct":r[0],"blend":r[1]})
        print(f"epoch {epoch:02} val macro WAPE {r[0]:.3f}% blend {r[1]:.2f}",flush=True)
        if r[0]<best[0]:
            best=r
            best_params={"kind":"mlp","w0":mlp.coefs_[0].copy(),"b0":mlp.intercepts_[0].copy(),
                         "w1":mlp.coefs_[1].copy(),"b1":mlp.intercepts_[1].copy()}
    # If persistence wins validation, leave model weights for audit but use zero learned blend.
    blend=best[1] if best[0] <= base else 0.
    np.savez_compressed(MODEL_PATH,**best_params,blend=blend)
    print("Frozen selection",best,"effective blend",blend,flush=True)
    from src.generalization import model_predict
    records=[]
    for part in ("val","test","seen_future"):
        for site,(p,y,d) in sets[part].items():
            models={"shared_general":model_predict(p,d),"yesterday":p,"last_value":np.repeat(p[:,-1:],96,axis=1)}
            for name, pred in models.items():
                records.append({"split":part,"site":site,"model":name,**metrics(y,pred)})
    scores=pd.DataFrame(records)
    scores.to_csv(OUT/"per_site_metrics.csv",index=False)
    pd.DataFrame(trials).to_csv(OUT/"validation_trials.csv",index=False)
    pd.DataFrame(inventory).to_csv(OUT/"site_inventory.csv",index=False)
    summaries=[]
    for name,part,sites in [("external_unseen","test",split["test"]),("UCI_heldout","test",["UCI_steel"]),
                            ("external_validation","val",split["val"]),("external_seen_future","seen_future",split["train"])]:
        rows=scores[(scores.split==part)&scores.site.isin(sites)]
        for model,g in rows.groupby("model"):
            summaries.append({"evaluation":name,"model":model,"sites":len(g),"windows":int(g.windows.sum()),
                              "macro_wape_pct":float(g.wape_pct.mean()),"macro_mae_kWh":float(g.mae_kWh.mean()),
                              "macro_rmse_kWh":float(g.rmse_kWh.mean())})
    summary=pd.DataFrame(summaries)
    summary.to_csv(OUT/"summary.csv",index=False)
    manifest={"source":{"UCI":"https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption",
                        "KIT":"https://doi.org/10.5445/IR/1000098027",
                        "kit_csv_sha256":hashlib.sha256(DATA.read_bytes()).hexdigest()},
              "site_split":split,"original_uci_split":"original chronological 70/15/15; training stride subsampled to four",
              "company_train":"first 85% valid chronology; final 15% held out",
              "external_eval":"six whole German companies held out, no shared company IDs with training",
              "train_windows":len(X),"train_sites":len(sets["train"]),"validation_sites":len(sets["val"]),
              "selection_metric":"macro per-site WAPE over UCI validation and five unseen German validation sites",
              "chosen_model":best_params["kind"],"epoch":best[3],"blend":blend,
              "validation_macro_wape_pct":min(best[0],base),"validation_yesterday_macro_wape_pct":base,
              "selection_frozen_before_test":True,"test_evaluation":summaries}
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(summary.to_string(index=False),flush=True)

if __name__=="__main__":
    main()
