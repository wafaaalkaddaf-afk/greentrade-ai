"""Verify GreenTrade AI Phase 1 (EDA/baselines) and Phase 2 (preprocessing).

Run from the repository root:
    python check_phase1_2.py            # normal
    python check_phase1_2.py --strict   # WARN items also make the exit code 1

FAIL = something is wrong in the code or results (fix before Phase 3).
WARN = documentation / housekeeping item (fix before submission).
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

CSV = ROOT / "data" / "raw" / "Steel_industry_data.csv"
EXPECTED = {"Seasonal naive": 15.4546, "Last value": 31.0561, "Ridge": 12.5798}
TOL = 5e-3  # tolerates tiny scikit-learn version differences (Colab vs local)
STALE_NUMBERS = ["15.4552", "35.0723", "13.2578", "13.2675", "12.4330"]
STRICT = "--strict" in sys.argv

results = []  # (status, message)


def check(ok, msg, warn=False):
    """Record one check as PASS, or FAIL/WARN when it does not hold."""
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    results.append((status, msg))
    print(f"[{status}] {msg}")
    return ok


def section(title):
    """Print a section header."""
    print(f"\n--- {title} ---")


# ------------------------------------------------------------------ 1. files
section("1. Required files")
for rel in ["configs/config.yaml", "src/data.py", "src/models.py", "src/evaluate.py",
            "src/run_baselines.py", "run_preprocessing.py", "tests/test_data_pipeline.py",
            "requirements.txt", "README.md", "notebooks/01_eda.ipynb"]:
    check((ROOT / rel).exists(), f"exists: {rel}")
if not check(CSV.exists(), "dataset found at data/raw/Steel_industry_data.csv"):
    print("\nPut Steel_industry_data.csv in data/raw/ (or run: python data/download_data.py).")
    sys.exit(1)

# ------------------------------------------------------------------ 2. imports / config
section("2. Code imports and config")
try:
    from src import data as D
    from src.evaluate import all_metrics
    from src.models import LastValue, RidgeBaseline, SeasonalNaive
    if not check(hasattr(D, "build_datasets"), "src.data.build_datasets exists"):
        print("\nsrc/data.py is an OLD version. Pull the latest main and run again.")
        sys.exit(1)
except Exception as e:  # noqa: BLE001
    check(False, f"imports work ({type(e).__name__}: {e})")
    sys.exit(1)

cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
fc = cfg["forecast"]
bl = cfg.get("baselines", {})
INPUT_LEN, HORIZON = fc["input_length"], fc["horizon_length"]
check("baselines" in cfg, "config.yaml has a 'baselines' section")
check(bl.get("ridge_train_subsample") is None, "ridge_train_subsample is null (uses ALL training windows)")
check(np.isclose(fc["train_fraction"] + fc["validation_fraction"] + fc["test_fraction"], 1.0),
      "split fractions sum to 1")

rb_src = (ROOT / "src" / "run_baselines.py").read_text(encoding="utf-8")
check('setdefault("ridge_train_subsample", None)' in rb_src,
      "run_baselines.py default is None (old buggy default was 10000)")
check('data["test"]' not in rb_src and "X_test" not in rb_src,
      "run_baselines.py never touches the TEST set")

# ------------------------------------------------------------------ 3. raw data
section("3. Raw data quality")
raw = pd.read_csv(CSV)
check(len(raw) == cfg["data"]["expected_rows"], f"{cfg['data']['expected_rows']:,} rows (found {len(raw):,})")
check(int(raw.isna().sum().sum()) == 0, "no missing cells")
check(int(raw.duplicated().sum()) == 0, "no duplicate rows")
ts_raw = pd.to_datetime(raw["date"], dayfirst=True)
# UCI quirk: 00:00 rows (NSM == 0) carry the date of the day that is ending -> add 1 day
ts_fixed = ts_raw.where(raw["NSM"] != 0, ts_raw + pd.Timedelta(days=1))
check(bool((ts_fixed.diff().dropna() == pd.Timedelta(minutes=15)).all()),
      "after the midnight fix the file order is chronological, every step is exactly 15 minutes")
check(bool((ts_fixed.dt.hour * 3600 + ts_fixed.dt.minute * 60 == raw["NSM"]).all()),
      "corrected timestamps agree with the dataset's own NSM (seconds since midnight) column")

# ------------------------------------------------------------------ 4. preprocessing
section("4. Preprocessing: shapes, no leakage, window alignment")
p = D.prepare_data(CSV)
n_feat = len(p.feature_names)
n_train = len(p.X_train)
check(p.X_train.shape == (n_train, INPUT_LEN, n_feat) and n_train > 0, f"X_train shape {p.X_train.shape}")
check(p.X_val.shape == (53, INPUT_LEN, n_feat) and p.X_test.shape == (53, INPUT_LEN, n_feat),
      f"X_val {p.X_val.shape}, X_test {p.X_test.shape}")
check(p.y_train.shape == (n_train, HORIZON) and p.y_val.shape == (53, HORIZON)
      and p.y_test.shape == (53, HORIZON), "y shapes")
check(n_feat == 11, f"11 input features (found {n_feat})")
check("Load_Type" not in p.feature_names, "Load_Type is not a feature")
check(all(np.isfinite(a).all() for a in (p.X_train, p.X_val, p.X_test)), "no NaN/inf in inputs")

raw2 = raw.copy()
raw2["date"] = ts_fixed
raw2 = raw2.sort_values("date").reset_index(drop=True)
usage = raw2["Usage_kWh"].to_numpy()
n_tr = int(len(raw2) * fc["train_fraction"])
n_va = int(len(raw2) * (fc["train_fraction"] + fc["validation_fraction"]))
check(np.isclose(p.target_scaler.mean_[0], usage[:n_tr].mean()), "target scaler mean == TRAIN-only mean (no leakage)")
check(not np.isclose(p.target_scaler.mean_[0], usage.mean()), "target scaler mean != all-data mean")

y = (usage - p.target_scaler.mean_[0]) / p.target_scaler.scale_[0]
check(np.allclose(p.X_train[0, :, 0], y[:INPUT_LEN], atol=1e-5)
      and np.allclose(p.y_train[0], y[INPUT_LEN:INPUT_LEN + HORIZON], atol=1e-5),
      "first train window aligned with raw rows (input then target)")
check(np.allclose(p.X_val[0, :, 0], y[n_tr:n_tr + INPUT_LEN], atol=1e-5), "first val window starts at first val row")
check(np.allclose(p.X_test[0, :, 0], y[n_va:n_va + INPUT_LEN], atol=1e-5), "first test window starts at first test row")
w = INPUT_LEN + HORIZON
last_val_end = n_tr + (len(p.X_val) - 1) * fc["evaluation_stride"] + w
check(last_val_end <= n_va, f"last val window ends at row {last_val_end} <= test start {n_va} (no boundary crossing)")
last_train_end = (n_train - 1) * fc["train_stride"] + w
check(last_train_end <= n_tr, f"last train window ends at row {last_train_end} <= train end {n_tr}")

# ------------------------------------------------------------------ 5. baselines
section("5. Baselines reproduce the expected numbers (validation)")
data = D.build_datasets(cfg)
Xtr, ytr = data["train"]
Xva, yva = data["val"]
models = {"Seasonal naive": SeasonalNaive(), "Last value": LastValue(HORIZON),
          "Ridge": RidgeBaseline(bl.get("ridge_alpha", 1.0), bl.get("ridge_train_subsample"))}
first = {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    mae = all_metrics(yva, m.predict(Xva), data["target_mean"], data["target_std"])["MAE"]
    first[name] = mae
    check(abs(mae - EXPECTED[name]) < TOL, f"{name}: MAE={mae:.4f} (expected {EXPECTED[name]})")
check(first["Ridge"] < first["Seasonal naive"] < first["Last value"],
      "order makes sense: Ridge < Seasonal naive < Last value")

r = RidgeBaseline(bl.get("ridge_alpha", 1.0), None).fit(Xtr, ytr)
mae2 = all_metrics(yva, r.predict(Xva), data["target_mean"], data["target_std"])["MAE"]
check(abs(mae2 - first["Ridge"]) < 1e-9, "re-running gives the identical Ridge result (deterministic)")

# ------------------------------------------------------------------ 6. housekeeping
section("6. Housekeeping (WARN = do before submission)")
readme = (ROOT / "README.md").read_text(encoding="utf-8")
check(all(str(EXPECTED[k]) in readme for k in EXPECTED),
      "README shows all three corrected baseline MAE values", warn=True)

doc_files = (list(ROOT.glob("*.md")) + list((ROOT / "experiments").glob("*.md"))
             + list((ROOT / "docs").glob("*.md")))
stale_in = sorted({f.name for f in doc_files
                   if any(s in f.read_text(encoding="utf-8") for s in STALE_NUMBERS)})
check(not stale_in, f"no stale (pre-midnight-fix) baseline numbers in .md files (found in: {stale_in})", warn=True)

nb = json.loads((ROOT / "notebooks" / "01_eda.ipynb").read_text(encoding="utf-8"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
with_out = sum(1 for c in code if c.get("outputs"))
check(with_out == len(code), f"EDA notebook has saved outputs ({with_out}/{len(code)} cells)", warn=True)
last_md = "".join(nb["cells"][-1]["source"]) if nb["cells"] else ""
check("Record conclusions after running" not in last_md, "EDA conclusions written (not the template text)", warn=True)

exp = ROOT / "experiments"
check(not ((exp / "baseline_results_reproduced.csv").exists() and (exp / "baseline_results.csv").exists()),
      "experiments/ has ONE baseline results file (not two duplicates)", warn=True)
log = next((p_ for p_ in (exp / "experiment_log.csv", exp / "experiment_log_reproduced.csv") if p_.exists()), None)
if log is None:
    check(False, "an experiment log CSV exists in experiments/", warn=True)
else:
    df = pd.read_csv(log)
    tcol = "timestamp_utc" if "timestamp_utc" in df.columns else "timestamp"
    check(df["author"].astype(str).str.strip().ne("").all() and df["author"].notna().all(),
          f"{log.name}: author column filled", warn=True)
    check(tcol in df.columns and df[tcol].notna().all(), f"{log.name}: timestamp filled", warn=True)
    rid = df[df["model"].str.contains("Ridge", case=False)]["MAE_kWh"]
    check(len(rid) > 0 and (abs(rid - EXPECTED["Ridge"]) < TOL).all(),
          f"{log.name}: Ridge row has the corrected MAE ({EXPECTED['Ridge']})", warn=True)
req = [l.strip() for l in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
       if l.strip() and not l.startswith("#")]
check(all("==" in l for l in req), "requirements.txt versions are pinned (==)", warn=True)
check(any(l.lower().startswith("tensorflow") for l in req), "tensorflow listed in requirements.txt", warn=True)

# ------------------------------------------------------------------ 7. committed artifacts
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

npz_path = ROOT / "outputs" / "prepared_sequences.npz"
if npz_path.exists():
    z = np.load(npz_path)
    same = all(np.allclose(z[k], getattr(p, k)) for k in ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"])
    check(same, "outputs/prepared_sequences.npz equals what the current pipeline produces")
else:
    check(False, "outputs/prepared_sequences.npz exists (run run_preprocessing.py)", warn=True)

for fname in ["baseline_results_reproduced.csv", "experiment_log_reproduced.csv"]:
    f = exp / fname
    if not f.exists():
        check(False, f"experiments/{fname} exists (run src.run_baselines)", warn=True)
        continue
    d = pd.read_csv(f)
    ok = True
    for name, key in [("Seasonal naive", "Seasonal"), ("Last value", "Last"), ("Ridge", "Ridge")]:
        vals = d[d["model"].str.contains(key, case=False)]["MAE_kWh"]
        ok = ok and len(vals) > 0 and bool((abs(vals - EXPECTED[name]) < TOL).all())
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
    if STRICT:
        sys.exit(1)
