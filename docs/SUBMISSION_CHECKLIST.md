# AIE231 submission checklist

| Rubric item | Evidence | Status / caveat |
|---|---|---|
| 1 problem, primary metric, EDA | report §1–3, notebooks/01_eda.ipynb | Documented; EDA saved results |
| 2 split, leakage, cleaning, baselines | report §4, data pipeline, preprocessing report | Chronological splits, training-only scaling; separate KIT companies |
| 3 Keras architectures / shapes / parameter counts / activation / regularization | report §5; model summaries, saved weights | Three models, hand formulas, layer diagram |
| 3 GradientTape | src/gradient_tape_demo.py, outputs/neural/gradient_tape_results.json | Saved loss decreased 1.923288 to 1.893785 |
| 4 tuning, ablations, experiments, 3 seeds | report §6–7; experiments/experiment_inventory.csv; original logs/curves | Historical logs retained; some source fields missing |
| 5 regression test and 20 failures | report §7, test_results.json, test_worst_20.csv, test plot, generalization holdout | Frozen results reproduced; failure fixture ready |
| 6 modular code and reproducibility | src/, scripts/, README, requirements, CI | Lightweight path checked; full dependencies / TensorFlow and remote CI pending |
| 6 Git / reviewed PRs | historical GitHub repo | Team verifies actual account contributions; no fake commits |
| 6 inference and confidence | src/predict.py, src/generalization.py, frozen models/scalers | Empirical validation-residual diagnostic band and seed dispersion; no calibrated confidence interval |
| 7 report | report/technical_report.pdf | 10 body pages + one references page; figures/table captions, member table, AI use |
| 8 live pitch / video | report/slides.pptx, discussion guide, heldout_demo | JS engine parity verified against Python; live GUI not tested here. Video excluded at user request. |
| Bonus public demo | README public URL | Previously published compact browser demo; offline folder included |
| Bonus second dataset | data/external, experiments/generalization | 28 companies, six unseen |
| Bonus CI | .github/workflows/ci.yml | Workflow prepared, hosted run unverified |
| Bonus speed | experiments/generalization/inference_benchmark.json | Measured warm-weight-cache improvement, exact forecast match |

## Owner-only checks

- [ ] Team members independently review the AI-assisted additions and verify contribution table.
- [ ] Merge a reviewed PR into the actual existing repository (do not replace .git).
- [ ] Verify the repository URL from another account and the fresh-clone instructions on a second laptop or Colab.
- [ ] Confirm both Actions jobs pass; test full Streamlit dashboard with installed dependencies.
- [ ] Tag the final merged commit v1.0, then push tag.
- [ ] Record/upload demo to Canvas if required (video excluded at user request).
- [ ] Rehearse every speaker, max 10 minutes including demo; bring unseen inputs and fallback offline browser.
- [ ] All team members understand all phases and can answer individual questions.
