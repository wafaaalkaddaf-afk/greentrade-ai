"""Tests of the dashboard's data/business logic without Streamlit/TensorFlow."""
import unittest
import numpy as np
import pandas as pd

from app import core


class ConstantModel:
    def __init__(self, scaled_value):
        self.value = scaled_value
        self.last_input = None

    def predict(self, X, verbose=0):
        self.last_input = X.copy()
        return np.full((len(X), 96), self.value, dtype=np.float32)


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = core.load_sequences()
        cls.ef = core.emission_factor(cls.data)
        cls.stamps = core.day_stamps(pd.Timestamp("2018-12-03"))
        cls.values = np.arange(1, 97, dtype=float)

    def test_three_seed_rule_and_floor(self):
        X = np.zeros((1, 96, 11), dtype=np.float32)
        models = {42: ConstantModel(-10), 43: ConstantModel(1), 44: ConstantModel(3)}
        np.testing.assert_allclose(core.forecast_kwh(models, X, 0, 1), 0)
        with self.assertRaises(ValueError):
            core.forecast_kwh({42: models[42]}, X, 0, 1)

    def test_example_uses_frozen_scaler_and_future_dates(self):
        models = {seed: ConstantModel(0) for seed in core.SEEDS}
        raw = (core.REPO_ROOT / "data/demo_window.csv").read_bytes()
        result = core.forecast_uploaded_csv(raw, models, "normal")
        np.testing.assert_allclose(models[42].last_input[0], self.data["X_train"][0], atol=2e-5)
        np.testing.assert_allclose(result["forecast"], self.data["target_mean"], atol=1e-5)
        self.assertEqual(result["rows_read"], 96)
        self.assertEqual(len(result["stamps"]), 96)
        self.assertEqual(result["stamps"][0], pd.Timestamp("2018-01-02 00:15"))
        with self.assertRaises(ValueError):
            core.forecast_uploaded_csv(b"date,Usage_kWh\n2018-01-01,1\n", models)

    def test_unique_emissions(self):
        self.assertEqual(self.ef["unique_rows"], len(self.data["X_train"]) + 95)
        self.assertGreater(self.ef["kg_per_kwh"], 0)
        self.assertLess(self.ef["kg_per_kwh"], 1)

    def test_shift_conserves_energy_and_cap(self):
        for mode in ["spread", "concentrated"]:
            table, _ = core.scenario_table(self.values, self.stamps, self.ef["kg_per_kwh"], share=1, mode=mode)
            np.testing.assert_allclose(table["Daily energy (kWh)"], self.values.sum())
            self.assertTrue((table["Peak (kW)"] <= self.values.max() * 4 + 1e-6).all())
            self.assertTrue((table["Saving (KRW)"] >= -1e-6).all())
            np.testing.assert_allclose(table["CO2 (kg)"], self.values.sum() * self.ef["kg_per_kwh"])
        with self.assertRaises(ValueError):
            core.shift_load(self.values, self.stamps, 1.5)

    def test_sunday_and_zero_load(self):
        sunday = core.day_stamps(pd.Timestamp("2018-12-02"))
        table, context = core.scenario_table(self.values, sunday, self.ef["kg_per_kwh"], share=.5)
        self.assertIsNone(context["busiest_peak_hour"])
        np.testing.assert_allclose(table["Moved (kWh)"], 0)
        zeros, _ = core.scenario_table(np.zeros(96), self.stamps, self.ef["kg_per_kwh"], share=.5)
        np.testing.assert_allclose(zeros["Saving (%)"], 0)

    def test_renewable_and_carbon_scenarios(self):
        r = core.renewable_scenario(self.values, self.stamps, self.ef["kg_per_kwh"], 200, .3, .8)
        self.assertLessEqual(r["peak_generation_kw"], 200 + 1e-8)
        self.assertAlmostEqual(r["generation_kwh"], r["self_consumed_kwh"] + r["exported_kwh"])
        self.assertTrue((r["offset"] <= self.values).all())
        c = core.cbam_estimate(100000, .5, 80, self.ef["kg_per_kwh"])
        self.assertAlmostEqual(c["total_eur"], c["total_tco2"] * 80)

    def test_model_comparison_matches_artifacts(self):
        table = core.comparison_table()
        self.assertEqual(len(table), 6)
        self.assertEqual(set(table.iloc[:3]["Source"]), {"P3-006", "P3-007", "P3-008"})


if __name__ == "__main__":
    unittest.main()
