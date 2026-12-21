"""Run real frozen-model inference on an entirely held-out site and compare after prediction."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from src.generalization import ROOT,predict_general

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('unseen','failure'),default='unseen')
    p.add_argument('--output',type=Path,default=None)
    args=p.parse_args()
    base=ROOT/'data/heldout_demo'
    info=json.loads((base/'manifest.json').read_text())[args.case]
    path=base/(args.case+'_input.csv')
    f=pd.read_csv(path)
    print(f"Model: Shared cross-company MLP (frozen)\nUnseen site: {info['site']}\nInput: data/heldout_demo/{path.name}\nObserved rows: {len(f)}")
    result=predict_general(f,'timestamp','energy_kWh')
    print(f"Forecast intervals: {len(result['forecast_kWh'])}\nForecast total: {result['total_kWh']:.2f} kWh\nPeak average demand: {result['peak_average_kW']:.2f} kW")
    # True future values are opened only after generation; they never enter prediction.
    actual=pd.read_csv(base/(args.case+'_actual.csv'))
    y=actual.actual_kWh.to_numpy()
    pred=result['forecast_kWh']
    print(f"Actual total (measured): {y.sum():.2f} kWh\nModel MAE: {np.mean(np.abs(y-pred)):.2f} kWh\nYesterday MAE: {np.mean(np.abs(y-actual.yesterday_kWh)):.2f} kWh")
    if args.output:
        pd.DataFrame({'timestamp':result['timestamps'],'forecast_kWh':pred,'actual_kWh':y,'yesterday_kWh':actual.yesterday_kWh}).to_csv(args.output,index=False)
        print('Comparison CSV saved.')
if __name__=='__main__':main()
