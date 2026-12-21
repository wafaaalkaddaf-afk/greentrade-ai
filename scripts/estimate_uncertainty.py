"""Build an empirical diagnostic error band using validation only; not conformal calibration."""
import json
import numpy as np
from src.generalization import ROOT, MODEL_PATH, model_predict, features
from scripts.train_generalization import prepare

def main():
    sets,split,_=prepare()
    errs=[]
    for site,(p,y,d) in sets['val'].items():
        _,scale=features(p,d)
        errs.append((np.abs(y-model_predict(p,d))/scale[:,None]).ravel())
    all_err=np.concatenate(errs)
    q=float(np.quantile(all_err,.9))
    # Fix q before examining the held-out coverage. Coverage is descriptive, not a selection rule.
    coverage={}
    for site in split['test']:
        p,y,d=sets['test'][site];_,scale=features(p,d)
        pred=model_predict(p,d)
        dev=q*scale[:,None]
        coverage[site]=float(np.mean((y>=np.maximum(0,pred-dev))&(y<=pred+dev)))
    result={'method':'90th percentile of absolute error divided by history-only scale on six validation sites',
            'quantile':.9,'normalized_absolute_error':q,'validation_points':len(all_err),
            'unseen_test_coverage_per_site':coverage,'unseen_test_macro_coverage':float(np.mean(list(coverage.values()))),
            'caveat':'Validation was also used for model selection. The band is an empirical diagnostic, not a calibrated probability or guaranteed coverage. Only evaluated at 15-minute cadence.',
            'artifact_sha256':__import__('hashlib').sha256(MODEL_PATH.read_bytes()).hexdigest()}
    (ROOT/'models/generalization/error_band.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
