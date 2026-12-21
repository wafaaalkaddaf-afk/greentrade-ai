"""Reproduce all held-out generalization metrics from frozen weights, without retraining."""
from pathlib import Path
import argparse
import json
import platform
import time
import numpy as np
import pandas as pd
from src.generalization import ROOT, MODEL_PATH, model_predict
from scripts.train_generalization import prepare, metrics

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare-demo", action="store_true",
                   help="Export held-out inputs and measured outcomes for discussion.")
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args()
    sets, split, _ = prepare()
    manifest = json.loads((ROOT/"experiments/generalization/manifest.json").read_text())
    assert manifest["site_split"] == split
    assert not set(split["train"]) & set(split["test"])
    expected = pd.read_csv(ROOT/"experiments/generalization/per_site_metrics.csv")
    records=[]
    for part in ("val","test","seen_future"):
        for site,(past,y,dates) in sets[part].items():
            estimates={"shared_general":model_predict(past,dates),
                       "yesterday":past,"last_value":np.repeat(past[:,-1:],96,axis=1)}
            for name,pred in estimates.items():
                records.append({"split":part,"site":site,"model":name,**metrics(y,pred)})
    got=pd.DataFrame(records).sort_values(["split","site","model"]).reset_index(drop=True)
    expected=expected.sort_values(["split","site","model"]).reset_index(drop=True)
    assert got[["split","site","model","windows"]].equals(expected[["split","site","model","windows"]])
    cols=["mae_kWh","rmse_kWh","wape_pct"]
    np.testing.assert_allclose(got[cols],expected[cols],rtol=1e-5,atol=1e-4)
    ext=got[(got.split=="test") & got.site.isin(split["test"])]
    print(ext.groupby("model")[cols].mean().to_string())
    print(f"PASS: {len(got)} frozen per-site/model rows reproduced")
    if args.prepare_demo:
        demo_dir=ROOT/"data/heldout_demo"; demo_dir.mkdir(exist_ok=True)
        info={}
        for label,site in [("unseen","UN_9"),("failure","UN_3")]:
            hist,y,dates=sets["test"][site]
            pred=model_predict(hist,dates)
            err=np.mean(np.abs(pred-y),axis=1); naive=np.mean(np.abs(hist-y),axis=1)
            # An illustrative fixed first window; choose failure only for demonstration, never optimization.
            idx=0 if label=="unseen" else int(np.argmax(err-naive))
            start=dates[idx]
            pd.DataFrame({"timestamp":pd.date_range(start-pd.Timedelta(hours=24),periods=96,freq="15min"),
                          "energy_kWh":hist[idx]}).to_csv(demo_dir/f"{label}_input.csv",index=False)
            pd.DataFrame({"timestamp":pd.date_range(start,periods=96,freq="15min"),
                          "actual_kWh":y[idx],"forecast_kWh":pred[idx],"yesterday_kWh":hist[idx]}).to_csv(demo_dir/f"{label}_actual.csv",index=False)
            info[label]={"site":site,"window_index":idx,"forecast_start":str(start),
                         "mae_kWh":float(err[idx]),"yesterday_mae_kWh":float(naive[idx]),
                         "total_forecast_kWh":float(pred[idx].sum()),"total_actual_kWh":float(y[idx].sum())}
        (demo_dir/"manifest.json").write_text(json.dumps(info,indent=2))
        print("Held-out demo:",json.dumps(info,indent=2))
    if args.benchmark:
        hist,y,dates=sets["test"]["UN_9"]
        x=hist[:1]; d=dates[:1]
        np.testing.assert_array_equal(model_predict(x,d),model_predict(x,d,cache=False))
        for _ in range(10): model_predict(x,d)
        measurements={True:[],False:[]}
        for i in range(200):
            for cache in ([True,False] if i%2==0 else [False,True]):
                t=time.perf_counter(); model_predict(x,d,cache=cache)
                measurements[cache].append((time.perf_counter()-t)*1000)
        uncached=float(np.median(measurements[False])); cached=float(np.median(measurements[True]))
        report={"platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,
                "scope":"single 96-step prediction including feature engineering, excluding CSV/UI; interleaved 200 calls per mode; warm cache",
                "artifact_bytes":MODEL_PATH.stat().st_size,"uncached_median_ms":uncached,"cached_median_ms":cached,
                "uncached_p95_ms":float(np.percentile(measurements[False],95)),"cached_p95_ms":float(np.percentile(measurements[True],95)),
                "speedup":uncached/cached,"exact_prediction_match":True}
        (ROOT/"experiments/generalization/inference_benchmark.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2))

if __name__=="__main__":main()
