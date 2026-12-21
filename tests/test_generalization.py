import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.generalization import ROOT, features, model_predict, prepare_meter, predict_general

class GeneralizationTests(unittest.TestCase):
    def fixture(self, minutes=15, n=None):
        n=n or 1440//minutes
        return pd.DataFrame({"timestamp":pd.date_range("2024-02-01 00:00",periods=n,freq=f"{minutes}min"),
                             "load":np.full(n, 12.)})
    def test_energy_and_power_units(self):
        f=self.fixture()
        a=prepare_meter(f,"timestamp","load","kW",timestamp_label="start")[0]
        f["load"]/=4
        b=prepare_meter(f,"timestamp","load",timestamp_label="start")[0]
        np.testing.assert_allclose(a,b)
        self.assertEqual(a.sum(),288)
    def test_finer_and_coarser_cadences(self):
        for mins in [1,3,5,30,60]:
            f=self.fixture(mins)
            s,n,_=prepare_meter(f,"timestamp","load","kW","start")
            self.assertAlmostEqual(s.sum(),288,places=6)
            out=predict_general(f,"timestamp","load","kW","start")
            self.assertEqual(len(out["forecast_kWh"]),1440//max(15,mins))
            self.assertTrue(np.isfinite(out["forecast_kWh"]).all())
    def test_invalid_inputs(self):
        f=self.fixture()
        with self.assertRaises(ValueError): prepare_meter(f.iloc[:-1],"timestamp","load")
        with self.assertRaises(ValueError): prepare_meter(f.drop(index=4),"timestamp","load")
        f.loc[4,"load"]=-1
        with self.assertRaises(ValueError):prepare_meter(f,"timestamp","load")
    def test_scaling_and_nonnegative(self):
        f=self.fixture()
        r=predict_general(f,"timestamp","load")
        f["load"]*=100
        big=predict_general(f,"timestamp","load")
        np.testing.assert_allclose(big["forecast_kWh"],r["forecast_kWh"]*100,rtol=1e-5)
        f["load"]=0
        idle=predict_general(f,"timestamp","load")
        self.assertTrue((idle["forecast_kWh"]==0).all())
    def test_uci_midnight_format(self):
        f=self.fixture().copy()
        f["timestamp"]+=pd.Timedelta(minutes=15)
        utc=f.timestamp.copy()
        f["timestamp"]=f.timestamp.mask(f.timestamp.dt.hour.eq(0)&f.timestamp.dt.minute.eq(0),f.timestamp-pd.Timedelta(days=1))
        f["timestamp"]=f.timestamp.dt.strftime("%d/%m/%Y %H:%M")
        r=prepare_meter(f,"timestamp","load",uci_midnight=True)[0]
        self.assertEqual(r.index[-1],utc.iloc[-1])
    def test_holdout_disjoint(self):
        d=json.loads((ROOT/"experiments/generalization/manifest.json").read_text())["site_split"]
        self.assertEqual(len(set(d["train"])|set(d["val"])|set(d["test"])),28)
        self.assertFalse(set(d["train"])&set(d["test"]))
        self.assertFalse(set(d["val"])&set(d["test"]))
    def test_cached_weights_match_uncached(self):
        x=np.arange(1.,97.).reshape(1,96)
        d=[pd.Timestamp("2024-02-02")]
        np.testing.assert_array_equal(model_predict(x,d),model_predict(x,d,cache=False))

    def test_empirical_band(self):
        f=self.fixture()
        r=predict_general(f,"timestamp","load")
        self.assertTrue(np.all(r["empirical_lower_kWh"] <= r["forecast_kWh"]))
        self.assertTrue(np.all(r["empirical_upper_kWh"] >= r["forecast_kWh"]))
        self.assertIn("Not calibrated",r["confidence"])
        self.assertNotIn("empirical_lower_kWh",predict_general(self.fixture(30),"timestamp","load"))

    def test_example(self):
        f=pd.read_csv(ROOT/"data/general_demo.csv")
        result=predict_general(f,"timestamp","energy_kWh")
        self.assertEqual(len(result["forecast_kWh"]),96)
        self.assertAlmostEqual(result["total_kWh"],1015.4971172502,places=3)

if __name__=="__main__":unittest.main()
