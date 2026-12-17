
# Detecting Biosignature Gases Across Exoplanets

**Team:** Nathan Yandell, Liam Randell, Kaira Nair

## Scientific Question

Can machine learning identify spectral patterns associated with specified biosignature gases in noisy exoplanet atmospheric spectra?

This project investigates detecting signatures of target gases across the exoplanet types represented in our data, rather than restricting the search to Earth-like planets or atmospheres. The current binary target is the presence of at least one of SO2, CH4, or CO in a spectrum. Detecting these gases is not, by itself, evidence of life; the project evaluates gas-signature detection, not a planet's habitability or whether it hosts life.

## Data

We will use atmospheric spectroscopy data from the NASA Exoplanet Archive. The data comes from published, peer-reviewed studies and includes measurements of wavelength, flux or transit depth, and associated uncertainties.

Dataset: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/atmospheres/nph-firefly?atmospheres

**Provenance for the initial downloaded batch:** NASA Exoplanet Archive Atmospheric Spectroscopy Table, downloaded/reviewed 2026-11-06 using `scripts/data_download.py`; 149 spectra totaling approximately 92 MB in `ExoData/raw/`. The working archive has 57 planets represented by one or more spectra.

**Citation:** NASA Exoplanet Archive, Atmospheric Spectroscopy Table: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/atmospheres/nph-firefly?atmospheres. Follow the Archive's cited publications for the originating studies in any analysis or publication.

**License/data terms:** consult the NASA Exoplanet Archive data-access and redistribution terms before distributing a raw release. Public archive access used by this project does not require a username, password, API token, or committed credential. Synthetic spectra are generated for supervised training and evaluation, with noise included in the model-ready dataset.

The observational archive supplies spectra from multiple planets, studies, and instruments. Archive entries do not have target-gas labels, so they can be scored for inference but not used to calculate archive classification accuracy. Labeled synthetic spectra provide the supervised training and evaluation data and include terrestrial and gas-giant planet types.

### Downloading the Data

1. Open the NASA Exoplanet Archive link above.
2. Select relevant atmospheric spectra, focusing initially on transmission spectroscopy.
3. Download the archive's wget/curl command list, or use its temporary spectra manifest with the default downloader source.
4. Run `pixi run python scripts/data_download.py` to write `.tbl` files to `ExoData/raw/` without overwriting existing nonempty files.
5. Run `pixi run python scripts/cleaner.py` to write normalized copies to `ExoData/processed/`.

## Machine Learning Approach

We use labeled synthetic spectra to train models to distinguish spectra with and without the target-gas group. Models are evaluated on held-out synthetic spectra and applied to eligible archival transmission spectra.

The project compares standardized, L2-regularized Logistic Regression and Random Forest baselines with a 1D Convolutional Neural Network (CNN). Models learn from spectral measurements, and the synthetic dataset includes both terrestrial and gas-giant examples.

Training focuses on selected wavelength bands relevant to the available spectra. Spectra must cover the model's wavelength grid to be scored; incompatible coverage is reported rather than silently filled.

Synthetic spectra are partitioned into train, validation, and independent test sets. The validation set supports model development, while the independent test set is reserved for final evaluation.

## Evaluation

We evaluate held-out synthetic predictions with accuracy, balanced accuracy, precision, recall, F1, ROC AUC, and calibration metrics including the Brier score. Archive predictions are unlabeled inference, not archive performance metrics or proof of gas detection.

## Project Timeline

- **November 2:** Further literature review and making the dataset AI-ready.
- **November 9:** Choose ML methods and prepare test data.
- **November 16:** Train the ML model.
- **November 23:** Run the model on the processed data.
- **November 30:** Write the final report.
- **December 7:** Prepare and practice the final presentation.

## Reproducibility

This repository uses Pixi to manage the Python environment and dependencies.

To install the environment:

```bash
pixi install
```

To run the smoke test:

```bash
pixi run smoke-test
```

The smoke test checks that the Python environment and basic ML packages work correctly.

### Synthetic Spectra

The synthetic generator and `notebooks/SyntheticPlanets.ipynb` use seed `42`.
Synthetic spectra, metadata, partition manifests, model results, calibration
plots, and checkpoints include a seed-derived `S{seed}` filename suffix
(currently `S42`). For example, the notebook writes
`ExoSyn/spectra_S42.npz`, `ExoSyn/spectra_params_S42.csv`, and
`ExoSyn/synthetic_classification_data_S42.npz`; the partition manifest is
`notebooks/synthetic_rf_partition_manifest_S42.csv`. Recreate it after
generating the model-ready spectra with
`pixi run python scripts/create_synthetic_partition_manifest.py`. The script
uses the seed to stratify a 70/15/15 train/validation/test split by planet type
and biosignature label. If changing the seed, update `SEED` in the generator
and notebook and `SYNTHETIC_SEED` in the training scripts to the same value.

### Synthetic logistic-regression baseline

Run `pixi run python scripts/train_LR.py` to fit a standardized,
L2-regularized logistic regression. The scaler is fit on training data only for
validation, then refit on train plus validation for final test evaluation and
inference. Synthetic scores and the model are written to
`ExoSyn/synthetic_lr_results_S42.csv` and
`ExoSyn/synthetic_lr_model_S42.joblib`. A reliability diagram and Brier score
are calculated from the independent synthetic test partition; the plot is saved
to `ExoSyn/synthetic_lr_calibration_S42.png`.

### Synthetic Random Forest baseline

Run `pixi run python scripts/train_RF.py` after generating the model-ready
`ExoSyn/synthetic_classification_data_S42.npz` with
`notebooks/SyntheticPlanets.ipynb`. The RF uses the notebook's binned, noisy
0.5-5.5 um spectra from terrestrial and gas-giant planets. It predicts the
binary `biosignature_label` (presence of at least one of SO2, CH4, or CO); this
synthetic label is not evidence of life on real planets. Synthetic scores and
the model are written to `ExoSyn/synthetic_rf_results_S42.csv` and
`ExoSyn/synthetic_rf_model_S42.joblib`.

### Synthetic 1-D CNN

Run `pixi run python scripts/train_CNN.py` to train the 1-D CNN on the same
seeded synthetic spectra and evaluate it on held-out partitions. Synthetic
scores and the model are written to `ExoSyn/synthetic_cnn_results_S42.csv` and
`ExoSyn/synthetic_cnn_model_S42.pt`.

The trainers also write per-spectrum archival predictions to
`ExoData/archival_lr_results.csv`, `ExoData/archival_rf_results.csv`, and
`ExoData/archival_cnn_results.csv`, respectively. These predictions are unlabeled
inference rather than archive performance metrics.

### Repository Files

- `pixi.toml` — Project environment and dependencies.
- `pixi.lock` — Locked dependency versions.
- `AGENTS.md` — Project instructions.
- `scripts/smoke_test.py` — Basic environment smoke test.
- `scripts/data_download.py` — Downloads NASA atmospheric spectra into the raw-data directory.
- `scripts/cleaner.py` — Removes unusable and duplicate records and normalizes modeled dependent values.
- `scripts/create_synthetic_partition_manifest.py` — Recreates the seeded synthetic train/validation/test manifest.
- `scripts/train_RF.py` — Fits and evaluates the synthetic-spectra Random Forest baseline.
- `scripts/train_LR.py` — Fits and evaluates the synthetic-spectra Logistic Regression baseline.
- `scripts/train_CNN.py` — Fits and evaluates the synthetic-spectra 1-D CNN.

## Reflection

**1. What did we learn?**
Our spectra had very different numbers of data points and covered different wavelength ranges, which made it difficult to compare them directly. We also learned why it is important to split the data carefully. Since some planets had multiple spectra, we had to make sure the same planet did not appear in both the training and test sets.

**2. What did we learn from using AI or chatbots?**
We used AI to help write some of the Python code, understand the rubric, and figure out how to analyze the dataset. However, we also learned that AI suggestions do not always work perfectly with real data. For example, our initial PCA approach assumed that all spectra shared a common wavelength range, which turned out not to be true. We had to check the results and adjust our approach.

**3. What would we improve about this assignment?**
We think it would be helpful to have more examples of how to prepare datasets that are not already in a consistent format. Our spectra came from different instruments and had different wavelength ranges, so some parts of the assignment were harder to apply directly. An example using this kind of scientific data would make it easier to understand how to handle these differences.