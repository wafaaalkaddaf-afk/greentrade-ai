"""Checks on the Phase 4 experiment plan (no TensorFlow needed)."""
from src.run_experiments import best_settings, load_plan, tuning_runs


def test_tuning_changes_one_factor_only():
    plan = load_plan()
    ref = plan["reference"]
    for run_id, study, settings in tuning_runs(plan):
        if study.startswith("tune_"):
            changed = [k for k in ref if settings[k] != ref[k]]
            assert changed == [study.removeprefix("tune_")], run_id


def test_run_ids_are_unique_and_four_ablations_exist():
    plan = load_plan()
    ids = [run_id for run_id, _, _ in tuning_runs(plan)]
    assert len(ids) == len(set(ids))
    assert len(plan["ablations"]) >= 4


def test_best_settings_uses_lowest_validation_mae():
    plan = load_plan()
    rows = [{"run_id": run_id, "val_mae_kwh": "10"} for run_id, _, _ in tuning_runs(plan)]
    next(r for r in rows if r["run_id"] == "tune_batch_size_32")["val_mae_kwh"] = "9"
    best = best_settings(plan, rows)
    assert best["batch_size"] == 32
    assert best["learning_rate"] == plan["reference"]["learning_rate"]
