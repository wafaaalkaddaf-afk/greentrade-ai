from app import core
import numpy as np
from pathlib import Path

weights = np.fromfile("web_demo/model.bin", dtype="<f4")
ptr = 0
def take(shape):
 global ptr
 n=np.prod(shape); ans=weights[ptr:ptr+n].reshape(shape); ptr+=n; return ans
class Model:
 def __init__(self):
  self.k=take((11,512));self.r=take((128,512));self.b=take((512,));self.w=take((128,96));self.db=take((96,))
 def predict(self,X,verbose=0):
  h=np.zeros((len(X),128),np.float32); c=h.copy()
  for x in X.transpose(1,0,2):
   z=x@self.k+h@self.r+self.b
   i,f,g,o=np.split(z,4,axis=1)
   sig=lambda a:1/(1+np.exp(-np.clip(a,-80,80)))
   c=sig(f)*c+sig(i)*np.tanh(g)
   h=sig(o)*np.tanh(c)
  return h@self.w+self.db
models={seed:Model() for seed in core.SEEDS}
assert ptr==len(weights)
data=core.load_sequences()
bundle=core.build_forecast_bundle(models,data)
assert abs(bundle["mae"]-11.22003555)<.0001, bundle["mae"]
assert abs(bundle["rmse"]-18.10957909)<.0001, bundle["rmse"]
assert bundle["negative_steps_clipped"]==3
ef=core.emission_factor(data)
index=bundle["demo_index"]; day=core.daily_business_layer(bundle["forecast"][index],bundle["demo_stamps"],ef["kg_per_kwh"])
table,ctx=core.scenario_table(bundle["forecast"][index],bundle["demo_stamps"],ef["kg_per_kwh"],.5)
print("Held-out served MAE",bundle["mae"],"raw MAE",bundle["raw_mae"],"RMSE",bundle["rmse"],"clipped",bundle["negative_steps_clipped"])
print("Individual seeds",bundle["seed_metrics"])
print("Emission factor",ef)
print("Demo date",bundle["demo_stamps"][0],"energy",day["total_kwh"],"cost",day["cost_krw"],"CO2",day["kg_co2"])
print(table.to_string(index=False))
raw=Path("data/demo_window.csv").read_bytes()
result=core.forecast_uploaded_csv(raw,models)
assert len(result["forecast"])==96 and (result["forecast"]>=0).all()
report=core.build_report_text(bundle,ef,table,.5,"spread")
assert "11.2200" in report and "11.2207" in report
print("Sample forecast: total",result["forecast"].sum(),"peak",result["forecast"].max(),"first future",result["stamps"][0])
print("PASS: held-out dashboard bundle, business calculations, uploaded example, report")
