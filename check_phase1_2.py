"""Verify GreenTrade AI Phase 1 (EDA/baselines) and Phase 2 (preprocessing).

Run from the repository root:
    python check_phase1_2.py

FAIL = something is wrong in the code or results (fix before Phase 3).
WARN = documentation / housekeeping item (fix before submission).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CSV = ROOT / "data" / "raw" / "Steel_industry_data.csv"
EXPECTED = {"Seasonal naive": 15.4546, "Last value": 31.0561, "Ridge": 12.5798}

results = []  #      (status, message)


def check(ok, msg, warn=False):
     """Record one check as PASS, or FAIL/WARN when it does not hold."""
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    results.append((status, msg))
    print(f"[{status}] {msg}")
    return ok


def section(title):
    print(f"\n--- {title} ---")


# ------------------------------------------------------------------ files
section("1. Required files")
for rel in ["configs/config.yaml", "src/data.py", "src/models.py", "src/evaluate.py",
            "src/run_baselines.py", "run_preprocessing.py", "tests/test_data_pipeline.py",
            "requirements.txt", "README.md", "notebooks/01_eda.ipynb"]:
    check((ROOT / rel).exists(), f"exists: {rel}")
if not check(CSV.exists(), f"dataset found at data/raw/Steel_industry_data.csv"):
    print("\nPut Steel_industry_data.csv in data/raw/ and run again.")
    sys.exit(1)

# ------------------------------------------------------------------ imports / config
section("2. Code imports and config")
try:
    from src import data as D
    from src.evaluate import all_metrics
    from src.models import LastValue, RidgeBaseline, SeasonalNaive
    if not check(hasattr(D, "build_datasets"), "src.data.build_datasets exists (was the ImportError)"):
        print("\nsrc/data.py is the OLD version. Replace it with the fixed data.py and run again.")
        sys.exit(1)
except Exception as e:  # noqa: BLE001
    check(False, f"imports work ({type(e).__name__}: {e})")
    sys.exit(1)

cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
bl = cfg.get("baselines", {})
check("baselines" in cfg, "config.yaml has a 'baselines' section")
check(bl.get("ridge_train_subsample") is None, "ridge_train_subsample is null (uses ALL training windows)")
check(cfg["forecast"]["train_fraction"] + cfg["forecast"]["validation_fraction"]
      + cfg["forecast"]["test_fraction"] == 1.0, "split fractions sum to 1")

rb_src = (ROOT / "src" / "run_baselines.py").read_text(encoding="utf-8")
check('setdefault("ridge_train_subsample", None)' in rb_src,
      "run_baselines.py default is None (old buggy default was 10000)")
check('data["test"]' not in rb_src and "X_test" not in rb_src,
      "run_baselines.py never touches the TEST set")

# ------------------------------------------------------------------ raw data
section("3. Raw data quality")
raw = pd.read_csv(CSV)
check(len(raw) == 35040, f"35,040 rows (found {len(raw):,})")
check(int(raw.isna().sum().sum()) == 0, "no missing cells")
check(int(raw.duplicated().sum()) == 0, "no duplicate rows")
ts_raw = pd.to_datetime(raw["date"], dayfirst=True)
# UCI quirk: 00:00 rows (NSM == 0) carry the date of the day that is ending -> add 1 day
ts_fixed = ts_raw.where(raw["NSM"] != 0, ts_raw + pd.Timedelta(days=1))
check(bool((ts_fixed.diff().dropna() == pd.Timedelta(minutes=15)).all()),
      "after the midnight fix the file order is already chronological, every step is exactly 15 minutes")
check(bool((ts_fixed.dt.hour * 3600 + ts_fixed.dt.minute * 60 == raw["NSM"]).all()),
      "corrected timestamps agree with the dataset's own NSM (seconds since midnight) column")
ts = ts_fixed.sort_values().reset_index(drop=True)

# ------------------------------------------------------------------ preprocessing
section("4. Preprocessing: shapes, no leakage, window alignment")
p = D.prepare_data(CSV)
check(p.X_train.shape == (24337, 96, 11), f"X_train shape {p.X_train.shape}")
check(p.X_val.shape == (53, 96, 11) and p.X_test.shape == (53, 96, 11),
      f"X_val {p.X_val.shape}, X_test {p.X_test.shape}")
check(p.y_train.shape == (24337, 96) and p.y_val.shape == (53, 96) and p.y_test.shape == (53, 96), "y shapes")
check("Load_Type" not in p.feature_names, "Load_Type is not a feature")
check(all(np.isfinite(a).all() for a in (p.X_train, p.X_val, p.X_test)), "no NaN/inf in inputs")

raw2 = raw.copy()
raw2["date"] = ts_fixed
raw2 = raw2.sort_values("date").reset_index(drop=True)
usage = raw2["Usage_kWh"].to_numpy()
n_tr, n_va = int(len(raw2) * 0.70), int(len(raw2) * 0.85)
check(np.isclose(p.target_scaler.mean_[0], usage[:n_tr].mean()), "target scaler mean == TRAIN-only mean (no leakage)")
check(not np.isclose(p.target_scaler.mean_[0], usage.mean()), "target scaler mean != all-data mean")

y = (usage - p.target_scaler.mean_[0]) / p.target_scaler.scale_[0]
check(np.allclose(p.X_train[0, :, 0], y[:96], atol=1e-5) and np.allclose(p.y_train[0], y[96:192], atol=1e-5),
      "first train window aligned with raw rows (input 0-95, target 96-191)")
check(np.allclose(p.X_val[0, :, 0], y[n_tr:n_tr + 96], atol=1e-5), "first val window starts at first val row")
check(np.allclose(p.X_test[0, :, 0], y[n_va:n_va + 96], atol=1e-5), "first test window starts at first test row")
last_val_end = n_tr + (len(p.X_val) - 1) * 96 + 192
check(last_val_end <= n_va, f"last val window ends at row {last_val_end} <= test start {n_va} (no boundary crossing)")
check(n_tr - 192 >= 0 and (24337 - 1) + 192 <= n_tr, "last train window stays inside train rows")

# ------------------------------------------------------------------ baselines
section("5. Baselines reproduce the expected numbers (validation)")
data = D.build_datasets(cfg)
Xtr, ytr = data["train"]
Xva, yva = data["val"]
models = {"Seasonal naive": SeasonalNaive(), "Last value": LastValue(96),
          "Ridge": RidgeBaseline(bl.get("ridge_alpha", 1.0), bl.get("ridge_train_subsample"))}
import warnings  # noqa: E402
warnings.filterwarnings("ignore")
first = {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    mae = all_metrics(yva, m.predict(Xva), data["target_mean"], data["target_std"])["MAE"]
    first[name] = mae
    check(abs(mae - EXPECTED[name]) < 1e-3, f"{name}: MAE={mae:.4f} (expected {EXPECTED[name]})")
check(first["Ridge"] < first["Seasonal naive"] < first["Last value"],
      "order makes sense: Ridge < Seasonal naive < Last value")

r = RidgeBaseline(1.0, None).fit(Xtr, ytr)
mae2 = all_metrics(yva, r.predict(Xva), data["target_mean"], data["target_std"])["MAE"]
check(abs(mae2 - first["Ridge"]) < 1e-9, "re-running gives the identical Ridge result (deterministic)")

# ------------------------------------------------------------------ docs / housekeeping (WARN only)
section("6. Housekeeping (WARN = do before submission)")
readme = (ROOT / "README.md").read_text(encoding="utf-8")
check("12.5798" in readme and "13.2675" not in readme, "README shows the corrected Ridge MAE (12.5798)")

nb = json.loads((ROOT / "notebooks" / "01_eda.ipynb").read_text(encoding="utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
with_out = sum(1 for c in code if c.get("outputs"))
check(with_out == len(code), f"EDA notebook has saved outputs ({with_out}/{len(code)} cells)", warn=True)
last_md = "".join(nb["cells"][-1]["source"]) if nb["cells"] else ""
check("Record conclusions after running" not in last_md,
      "EDA conclusions written (not the template text)", warn=True)

exp = ROOT / "experiments"
check(not (exp / "baseline_results_reproduced.csv").exists() or not (exp / "baseline_results.csv").exists(),
      "experiments/ has ONE baseline results file (not two duplicates)", warn=True)
log = exp / "experiment_log.csv"
if log.exists():
    df = pd.read_csv(log)
    tcol = "timestamp_utc" if "timestamp_utc" in df.columns else "timestamp"
    check(df["author"].astype(str).str.strip().replace("Member", "").ne("").all(),
          "experiment_log.csv: author column filled", warn=True)
    check(df[tcol].notna().all(), "experiment_log.csv: timestamp filled", warn=True)
    rid = df[df["model"].str.contains("Ridge", case=False)]["MAE_kWh"]
    check(len(rid) > 0 and (abs(rid - 12.5798) < 1e-3).all(),
          "experiment_log.csv: Ridge row has the corrected MAE (12.5798)", warn=True)
req = [l.strip() for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
       if l.strip() and not l.startswith("#")]
check(all("==" in l for l in req), "requirements.txt versions are pinned (==)", warn=True)
check(any(l.lower().startswith("tensorflow") for l in req), "tensorflow listed in requirements.txt", warn=True)

# ------------------------------------------------------------------ committed artifacts
section("7. Committed outputs and results match the corrected pipeline")
rep_path = ROOT / "outputs" / "preprocessing_report.json"
if rep_path.exists():
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    check(rep.get("date_min") == "2018-01-01 00:15:00" and rep.get("date_max") == "2019-01-01 00:00:00",
          "outputs/preprocessing_report.json has the corrected date range (00:15 -> 2019-01-01 00:00)")
    check(abs(rep.get("target_scaler_mean", 0.0) - float(p.target_scaler.mean_[0])) < 1e-6,
          "outputs/preprocessing_report.json scaler mean matches the current pipeline")
else:
    check(False, "outputs/preprocessing_report.json exists (run run_preprocessing.py)", warn=True)

for fname in ["baseline_results_reproduced.csv", "experiment_log_reproduced.csv"]:
    f = exp / fname
    if not f.exists():
        check(False, f"experiments/{fname} exists (run src.run_baselines)", warn=True)
        continue
    d = pd.read_csv(f)
    ok = True
    for name, key in [("Seasonal naive", "Seasonal"), ("Last value", "Last"), ("Ridge", "Ridge")]:
        vals = d[d["model"].str.contains(key, case=False)]["MAE_kWh"]
        ok = ok and len(vals) > 0 and bool((abs(vals - EXPECTED[name]) < 1e-3).all())
    check(ok, f"experiments/{fname} holds the corrected MAE values", warn=True)

fs_path = exp / "fixed_settings.md"
if fs_path.exists():
    fs = fs_path.read_text(encoding="utf-8")
    check("00:15 to 2019-01-01 00:00" in fs and "23:45" not in fs,
          "experiments/fixed_settings.md has the corrected date range", warn=True)

# ------------------------------------------------------------------ summary
fails = [m for s, m in results if s == "FAIL"]
warns = [m for s, m in results if s == "WARN"]
print("\n" + "=" * 60)
print(f"PASS: {sum(s == 'PASS' for s, _ in results)}   WARN: {len(warns)}   FAIL: {len(fails)}")
if fails:
    print("\nFIX THESE FIRST (code/results wrong):")
    for m in fails:
        print("  -", m)
    sys.exit(1)
print("\nPhase 1-2 CODE is correct: safe to start Phase 3.")
if warns:
    print("\nStill to do before submission:")
    for m in warns:
        print("  -", m)
