# Release verification

The review used the available Python 3.12.16 runtime (NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0 and matplotlib 3.10.8), not a newly installed virtual environment.

- 16 lightweight unit tests: 9 generalization and 7 dashboard-core tests.
- Independently recomputed all 90 frozen model/site evaluation rows from included inputs and model artifacts, without retraining.
- Steel ensemble test forecast reconstructed from exported weights: served MAE 11.2200 kWh, RMSE 18.1096 kWh, three negative values clipped; raw MAE 11.2207 kWh.
- Browser inference engine compared using Node against Python for both held-out examples; all 96 points in each case matched within numerical tolerance (maximum absolute errors 3.5e-6 and 9.3e-6 kWh).
- Cached weights benchmark (200 interleaved calls per condition): 1.034 ms uncached, 0.299 ms cached, 3.46× speed-up; forecasts exactly unchanged; measured on this review host only.
- Empirical validation-residual diagnostic band: observed macro holdout coverage 88.3%; not a calibrated prediction interval. The validation set also informed model selection.
- Final report has 10 content pages plus one references page; the presentation contains 12 slides.

The full TensorFlow and Streamlit test paths and a fresh dependency installation were not executed in this available runtime. CI is configured but has not run on GitHub. Browser engine parity is not a visual GUI test. The previously published demo was not updated in this release. GitHub PR review and v1.0 tag require the team's real repository, and Canvas submission requires the university account. A demo video is not included by user request.
