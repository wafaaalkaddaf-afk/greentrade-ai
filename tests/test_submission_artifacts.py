import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_test_evaluation_artifacts_exist():
    results = json.loads((ROOT / "experiments" / "test_results.json").read_text(encoding="utf-8"))
    assert len(results["baselines_and_final"]) == 7
    assert len(results["worst_20_windows"]) == 20
    assert results["test_summary"]["seed_count"] == 3

    worst = pd.read_csv(ROOT / "experiments" / "test_worst_20.csv")
    assert len(worst) == 20
    assert "failure_category" in worst.columns


def test_final_models_and_submission_documents_exist():
    for seed in (42, 43, 44):
        model = ROOT / "models" / f"final_seed{seed}.keras"
        assert model.exists()
        assert model.stat().st_size > 1_000_000

    assert (ROOT / "report" / "technical_report.pdf").exists()
    assert (ROOT / "report" / "slides.pptx").exists()
    assert (ROOT / "experiments" / "deployment_metrics.json").exists()
