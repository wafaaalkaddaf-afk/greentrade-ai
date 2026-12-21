# Discussion plan (10-minute pitch + 5-minute Q&A)

Suggested allocation; the team must confirm the speaking order.

| Time | Speaker | Explain/show |
|---|---|---|
| 0:00–1:45 | Wafaa | Problem, user, error costs, primary metric, baseline numbers and EDA |
| 1:45–3:00 | Mariam | Cleaning (midnight), 96/96 sequence shapes, chronological split, train-only scaler, KIT group split |
| 3:00–4:45 | Donia | SimpleRNN/LSTM/GRU hand counts, tanh and linear output, MSE, gates, GradientTape, dropout and clipnorm |
| 4:45–6:15 | Menna | One-factor tuning, six ablations, learning curves, independent validation selection, three seeds |
| 6:15–10:00 | Rodina | Test results, failure categories, external results, demo with unseen CSV and failure case, lessons |

At start on second laptop or Colab: run the fresh-clone commands in README. Keep report, repository, experiment inventory, slides, and demo open.

### Demo (roughly 90 seconds)
1. Open offline browser app from `python -m http.server 8000 --directory web_demo` or public demo in README.
2. Upload `data/heldout_demo/unseen_input.csv`, use energy_kWh and timestamp, unit kWh, interval end. Generate forecast. Show 96 forecast values, total 1294.29 kWh and export.
3. Show measured future values in unseen_actual.csv separately; window MAE 1.97 kWh vs yesterday 1.62. This particular window is a harder example despite improvements averaged over the six unseen sites.
4. Upload failure_input.csv; show large overprediction for UN_3, window 32. Compare measured future file: model MAE 8.79 vs yesterday 1.02. Never feed future actual values to the model.
5. State shared model improves five of six sites but WAPE barely changes overall. Steel-specific model still wins on the original plant.

### Individual Q&A (each member studies all topics)

- Why 96 input and output? 96 × 15 min = one day; daily seasonality and planning, direct forecast.
- Why chronological split? Avoid leakage via future observations; scalers fitted on training only. Windows do not cross boundaries.
- Why naive and ridge? Naive tests persistence; ridge tells whether simple learned linear mapping is sufficient.
- SimpleRNN vs LSTM vs GRU? RNN has plain hidden recurrence; LSTM adds memory cell/gates; GRU uses update/reset gates, fewer parameters. Show report §5.
- Hand counts? I=11, H=64, O=96. RNN H(I+H+1)=4,864; LSTM 4H(I+H+1)=19,456; reset-after GRU 3H(I+H+2)=14,784. Dense H×O+O=6,240.
- Why tanh, linear, MSE? Bounded recurrent state, continuous output; MSE penalizes large errors. MAE kWh interpretable.
- What does GradientTape do? Records forward loss; differentiates each trainable variable; Adam applies gradients; same batch inference loss decreased.
- How avoid exploding/vanishing gradients? Clipnorm=1 limits exploding gradient; gates support long-term memory. Dropout and early stopping limit overfit.
- Why not choose 128 units/lr=.001 after test? This individual validation run was better, but historically frozen combined config was selected before held-out evaluation; do not reselect after viewing test.
- How measure 3 seeds? Same frozen setup, seeds 42/43/44. Validation 10.1529 ± .3098; test 11.4080 ± .3853 MAE. Ensemble average MAE 11.2207.
- Biggest failure? 14/20 worst steel windows are peak underpredictions. Try weekly history, peak-transition training sampling and a new holdout.
- How generalize? Timestamp + energy, per-history scale, 106 features, MLP with 96 outputs, 50% yesterday blend selected by validation. 17 external training, 5 validation, 6 wholly unseen sites. No site ID in inputs.
- What does WAPE mean? Sum absolute errors divided by total actual; macro per-site mean gives each company equal weight. Cross-site MAE decreases 15.73%, WAPE only 0.05 percentage points.
- Why separate specialist? UCI specialist retains lower MAE than shared model (11.22 vs 12.68).
- Confidence? No calibrated probability/interval; do not call point forecasts guaranteed. Display limitations and errors.
- What improved speed? Cached immutable NPZ weights, exact forecasts unchanged; local 3.46× benchmark, no claim about full ensemble latency.
- Where was AI used? See report §10. Understand the AI-assisted code and verify the work personally.
