import json

from src.train_neural import load_cached_results


def _write_completed_run(output_dir, settings):
    run_name = "lstm_adam"
    (output_dir / f"{run_name}.keras").write_bytes(b"model")
    (output_dir / f"{run_name}_history.csv").write_text("epoch,loss\n1,0.5\n", encoding="utf-8")
    (output_dir / f"{run_name}_learning_curve.png").write_bytes(b"plot")
    results = {"training_config": settings, "model": "lstm", "epochs_trained": 1}
    (output_dir / f"{run_name}_results.json").write_text(
        json.dumps(results), encoding="utf-8"
    )
    return run_name, results


def test_completed_matching_run_is_reused(tmp_path):
    settings = {"model": "lstm", "learning_rate": 0.001}
    run_name, expected = _write_completed_run(tmp_path, settings)

    cached = load_cached_results(run_name, settings, output_dir=tmp_path)

    assert cached == expected


def test_changed_settings_or_force_disables_cache(tmp_path):
    settings = {"model": "lstm", "learning_rate": 0.001}
    run_name, _ = _write_completed_run(tmp_path, settings)

    assert load_cached_results(
        run_name, {"model": "lstm", "learning_rate": 0.003}, output_dir=tmp_path
    ) is None
    assert load_cached_results(
        run_name, settings, output_dir=tmp_path, force=True
    ) is None


def test_incomplete_run_is_not_reused(tmp_path):
    settings = {"model": "lstm", "learning_rate": 0.001}
    run_name, _ = _write_completed_run(tmp_path, settings)
    (tmp_path / f"{run_name}.incomplete").write_text("interrupted", encoding="utf-8")

    assert load_cached_results(run_name, settings, output_dir=tmp_path) is None
