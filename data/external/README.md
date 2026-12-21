# External data used for generalization

**Electricity consumption of 28 German companies in 15-min resolution.** Julian Huber, Nikolai Klempp, Jens Becker, Christof Weinhardt (2019), KITopen, DOI: [10.5445/IR/1000098027](https://doi.org/10.5445/IR/1000098027). Repository mirror: https://radar.kit.edu/radar/en/dataset/sAUaDGthjCeSYlHO (RADAR DOI 10.35097/1192). Dataset file: IndustrialElectricityConsumption.csv. License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. Unmodified source CSV included, with original column and sector identifiers. The 15-min values are mean kW, converted to kWh by multiplying by 0.25 by the training adapter. Invalid/negative observations, missing values, gaps and duplicate timestamps do not enter windows. No imputation performed.

The included two-column `data/general_demo.csv` is a 96-reading extract from held-out meter UN_26, transformed into interval kWh with ISO timestamps. The browser demo uses these same data.

A second candidate dataset "Load profile data of 50 industrial plants in Germany for one year", Fritz Braeuer (2020), https://doi.org/10.5281/zenodo.3899018, was identified but its downloads returned HTTP 403 in the execution environment. It was not used for training or test claims. It is a candidate for a future external validation, after checking potential overlap in sites.
