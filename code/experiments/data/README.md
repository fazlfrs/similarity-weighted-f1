# Data

The scripts read public data sets. Most are downloaded automatically on first use; three need a manual download.

| Data | Used by | How to obtain |
|---|---|---|
| OpenML sets: diabetes (37), spambase (44), phoneme (1489), MAGIC (1120), qsar-biodeg (1494), kc1 (1067), ozone-level-8hr (1487), blood-transfusion (1464), kc2 (1063), breast-w (15), jm1 (1053), mc1 (1056) | E2, E2b, C0, H2-H5a, N1, N2 | automatic (`sklearn.datasets.fetch_openml`, cached in `data/openml/`) |
| Breast cancer (Wisconsin diagnostic), Iris, Wine, digits | E2, C0, IC, IC2, Pilot | included in scikit-learn |
| KDD Cup 99 (10%) | E5 | automatic (`sklearn.datasets.fetch_kddcup99`, cached in `data/kdd/`) |
| ACS 2018 1-year person data | E3a, E3b | automatic (`folktables`, cached in `data/acs/`) |
| Diabetes 130-US Hospitals 1999-2008 | E3b (readmission), E5 | manual: UCI data set 296; put `diabetic_data.csv` in `data/uci_diabetes/` |
| BRFSS 2015 (CDC) | E3b (hypertension) | manual: download `LLCP2015.XPT` into `data/brfss/`, then run `python3 make_brfss_subset.py` |
| Heart disease, four hospitals | E2, C0, Pilot | manual: see `../pilot_tabular/data/README.md` |
| CIFAR-10, CIFAR-10.1, CIFAR-10.2, Waterbirds, CelebA | E2c, E3e, E3g, H2-H4, H5b | downloaded inside the Colab notebooks in `notebooks/` |
