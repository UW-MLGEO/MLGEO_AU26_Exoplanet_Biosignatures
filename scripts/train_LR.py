#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Protocol

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from joblib import dump
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_SEED = 42
SEED_TAG = f"S{SYNTHETIC_SEED}"
SYNTHETIC_DIRECTORY = PROJECT_ROOT / "ExoSyn"
SYNTHETIC_DATA = SYNTHETIC_DIRECTORY / f"synthetic_classification_data_{SEED_TAG}.npz"
SYNTHETIC_PARAMETERS = SYNTHETIC_DIRECTORY / f"spectra_params_{SEED_TAG}.csv"
SYNTHETIC_MANIFEST = (
    PROJECT_ROOT / "notebooks" / f"synthetic_rf_partition_manifest_{SEED_TAG}.csv"
)
ARCHIVE_PARTITIONS = PROJECT_ROOT / "data" / "ai_ready" / "partitions.csv"
ARCHIVE_DIRECTORY = PROJECT_ROOT / "ExoData" / "processed"
DEFAULT_LOWER_MICRON = 2.8843
DEFAULT_UPPER_MICRON = 5.0725
LABEL_NAMES = ["no target gases", "target gas present"]
PARTITIONS = ("train", "validation", "test")


class ProbabilisticClassifier(Protocol):
    classes_: np.ndarray

    def predict_proba(self, features: np.ndarray) -> np.ndarray: "Return each feature row's class probabilities."; ...


def read_csv_with_trimmed_headers(path: Path) -> pd.DataFrame:
    "Read a CSV file and strip surrounding whitespace from its column names."
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV file not found: {path}")
    frame = pd.read_csv(path, skipinitialspace=True)
    frame.columns = frame.columns.str.strip()
    return frame


def load_synthetic(path: Path, parameters_path: Path):
    """Load notebook spectra, filtering invalid rows without imputing values."""
    with np.load(path) as data:
        required = {"spectra_ppm", "wavelength_um", "labels", "row_ids"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{path} is missing required arrays: {sorted(missing)}")
        spectra_ppm = np.asarray(data["spectra_ppm"], dtype=float)
        wavelength_um = np.asarray(data["wavelength_um"], dtype=float)
        labels = np.asarray(data["labels"])
        row_ids = np.asarray(data["row_ids"])

    if spectra_ppm.ndim != 2 or spectra_ppm.shape[1] != wavelength_um.size:
        raise ValueError("Synthetic spectra must be 2D with one column per wavelength")
    sample_count = spectra_ppm.shape[0]
    if any(values.size != sample_count for values in (labels, row_ids)):
        raise ValueError("Synthetic spectra, labels, and row IDs are not row-aligned")
    if not sample_count or not np.isfinite(wavelength_um).all():
        raise ValueError("Synthetic spectra or wavelength grid is empty/invalid")
    if np.any(np.diff(wavelength_um) <= 0):
        raise ValueError("Synthetic wavelength bins must be strictly increasing")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("biosignature_label must contain only 0 and 1")
    if np.unique(row_ids).size != sample_count:
        raise ValueError("Synthetic source row IDs must be unique")

    parameters = read_csv_with_trimmed_headers(parameters_path)
    if not {"id", "planet_type", "biosignature_label"}.issubset(parameters.columns):
        raise ValueError(
            f"{parameters_path} must contain id, planet_type, and biosignature_label"
        )
    parameters = parameters.set_index("id")
    if not parameters.index.is_unique:
        raise ValueError(f"{parameters_path} contains duplicate source row IDs")
    if not np.isin(row_ids, parameters.index).all():
        raise ValueError("Synthetic NPZ row IDs are missing from the parameter table")

    planet_types = (
        parameters.loc[row_ids, "planet_type"].astype(str).str.strip().to_numpy()
    )
    parameter_labels = pd.to_numeric(
        parameters.loc[row_ids, "biosignature_label"], errors="raise"
    ).to_numpy(dtype=np.int8)
    labels = labels.astype(np.int8)
    if not np.array_equal(parameter_labels, labels):
        raise ValueError("Synthetic NPZ labels do not match the parameter table")
    if not np.isin(planet_types, ["terrestrial", "gas_giant"]).all():
        raise ValueError("Unexpected planet type in synthetic parameter table")

    finite_rows = np.isfinite(spectra_ppm).all(axis=1)
    stats = {
        "npz_rows": sample_count,
        "npz_nonfinite_rows": int((~finite_rows).sum()),
        "parameter_rows": len(parameters),
        "parameter_valid_rows": None,
    }
    if "spectrum_valid" in parameters.columns:
        valid_flags = (
            parameters["spectrum_valid"].astype(str).str.strip().str.lower()
            .isin(["true", "1"])
        )
        stats["parameter_valid_rows"] = int(valid_flags.sum())

    return (
        spectra_ppm[finite_rows],
        labels[finite_rows],
        row_ids[finite_rows],
        planet_types[finite_rows],
        wavelength_um,
        stats,
    )


def load_synthetic_partitions(
    manifest_path: Path,
    row_ids: np.ndarray,
    labels: np.ndarray,
    planet_types: np.ndarray,
):
    """Use the committed per-spectrum manifest as the source of split IDs."""
    manifest = read_csv_with_trimmed_headers(manifest_path)
    required = {"sample_id", "planet_type", "biosignature_label", "partition"}
    if not required.issubset(manifest.columns):
        raise ValueError(
            f"{manifest_path} must contain these columns: {sorted(required)}"
        )
    manifest["sample_id"] = pd.to_numeric(manifest["sample_id"], errors="raise")
    if manifest["sample_id"].duplicated().any():
        raise ValueError(f"{manifest_path} contains duplicate sample IDs")
    manifest["partition"] = manifest["partition"].astype(str).str.strip().str.lower()
    if not set(manifest["partition"]).issubset(PARTITIONS):
        raise ValueError(f"{manifest_path} contains an unknown partition name")

    indexed = manifest.set_index("sample_id")
    if not np.isin(row_ids, indexed.index).all():
        raise ValueError("Some usable synthetic spectra have no manifest assignment")
    aligned = indexed.loc[row_ids]
    manifest_types = aligned["planet_type"].astype(str).str.strip().to_numpy()
    manifest_labels = pd.to_numeric(
        aligned["biosignature_label"], errors="raise"
    ).to_numpy(dtype=np.int8)
    if not np.array_equal(manifest_types, planet_types):
        raise ValueError("Synthetic manifest planet types do not match source metadata")
    if not np.array_equal(manifest_labels, labels):
        raise ValueError("Synthetic manifest labels do not match source labels")

    assigned = aligned["partition"].to_numpy()
    indexes = {name: np.flatnonzero(assigned == name) for name in PARTITIONS}
    if any(indexes[name].size == 0 for name in PARTITIONS):
        raise ValueError("Each synthetic partition must contain usable spectra")
    if any(np.unique(labels[indexes[name]]).size != 2 for name in PARTITIONS):
        raise ValueError("Each synthetic partition must contain both label classes")
    return manifest, indexes


def prepare_synthetic_features(
    spectra_ppm: np.ndarray,
    wavelength_um: np.ndarray,
    lower_micron: float,
    upper_micron: float,
):
    "Select the requested wavelength band, normalize each spectrum to its median, and flag unusable rows."
    band = (wavelength_um >= lower_micron) & (wavelength_um <= upper_micron)
    common_grid_um = wavelength_um[band]
    if common_grid_um.size < 2:
        raise ValueError("Selected wavelength band contains fewer than two bins")

    band_spectra = spectra_ppm[:, band]
    baselines = np.median(band_spectra, axis=1)
    valid = (
        np.isfinite(band_spectra).all(axis=1)
        & np.isfinite(baselines)
        & (baselines != 0)
    )
    features = band_spectra[valid] / baselines[valid, np.newaxis] - 1.0
    return features, common_grid_um, valid


def positive_class_probabilities(
    model: ProbabilisticClassifier, features: np.ndarray
) -> np.ndarray:
    "Return probabilities for the positive class, requiring a unique positive-label class."
    positive_indexes = np.flatnonzero(model.classes_ == 1)
    if positive_indexes.size != 1:
        raise ValueError("Fitted classifier has no unique positive-label class")
    return model.predict_proba(features)[:, positive_indexes[0]]


def report_metrics(
    title: str,
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    "Print accuracy, balanced accuracy, macro-precision/recall/F1, ROC AUC, and classification reports."
    print(f"\n{title} (n={labels.size})")
    print(f"Accuracy:          {accuracy_score(labels, predictions):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(labels, predictions):.4f}")
    print(
        "Precision (macro): "
        f"{precision_score(labels, predictions, average='macro', zero_division=0):.4f}"
    )
    print(
        "Recall (macro):    "
        f"{recall_score(labels, predictions, average='macro', zero_division=0):.4f}"
    )
    print(
        f"F1 (macro):        "
        f"{f1_score(labels, predictions, average='macro', zero_division=0):.4f}"
    )
    print(f"ROC AUC:           {roc_auc_score(labels, probabilities):.4f}")
    print("Confusion matrix [true rows, predicted columns], labels=[0, 1]:")
    print(confusion_matrix(labels, predictions, labels=[0, 1]))
    print(classification_report(
        labels,
        predictions,
        labels=[0, 1],
        target_names=LABEL_NAMES,
        zero_division=0,
    ))


def plot_calibration(
    labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
) -> float:
    """Save a reliability diagram for held-out biosignature predictions and return its Brier score."""
    fraction_positive, mean_predicted = calibration_curve(
        labels, probabilities, n_bins=10, strategy="quantile"
    )
    brier_score = brier_score_loss(labels, probabilities)

    figure, axis = plt.subplots(figsize=(5, 5))
    axis.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    axis.plot(
        mean_predicted,
        fraction_positive,
        "o-",
        label="logistic regression",
    )
    axis.set(
        xlabel="Mean predicted probability of target gas presence",
        ylabel="Observed fraction with target gas",
        title="Synthetic test-set calibration",
    )
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Brier score (independent synthetic test): {brier_score:.4f}")
    print(f"Saved biosignature calibration plot: {output_path}")
    return float(brier_score)


def column_boundaries(header_line: str) -> list[tuple[int, int]]:
    "Find each fixed-width spectrum column's start and end indices from the header separators."
    separators = [i for i, character in enumerate(header_line) if character == "|"]
    return list(zip(separators, separators[1:]))


def interpolate_spectrum(
    wavelength_um: np.ndarray,
    signal: np.ndarray,
    common_grid_um: np.ndarray,
) -> np.ndarray:
    "Interpolate a spectrum onto a common wavelength grid and normalize it to its continuum."
    if (
        common_grid_um[0] < wavelength_um[0]
        or common_grid_um[-1] > wavelength_um[-1]
    ):
        raise ValueError(
            f"wavelength coverage {wavelength_um[0]:.4f}-"
            f"{wavelength_um[-1]:.4f} um does not cover selected band "
            f"{common_grid_um[0]:.4f}-{common_grid_um[-1]:.4f} um"
        )
    interpolated = np.interp(common_grid_um, wavelength_um, signal)
    baseline = np.median(interpolated)
    if not np.isfinite(baseline) or baseline == 0:
        raise ValueError("Spectrum has no usable continuum baseline in selected band")
    return interpolated / baseline - 1.0


def read_transmission_spectrum(
    path: Path, common_grid_um: np.ndarray
) -> tuple[np.ndarray, str]:
    "Parse an IPAC transmission spectrum, interpolate its transit depths to the common grid, and return its planet name."
    lines = path.read_text().splitlines()
    metadata = {
        line[1:].split("=", 1)[0].strip(): line[1:].split("=", 1)[1].strip()
        for line in lines if line.startswith("\\") and "=" in line
    }
    header_index = next(
        i for i, line in enumerate(lines)
        if line.startswith("|") and "CENTRALWAVELNG" in line and "PL_TRANDEP" in line
    )
    boundaries = column_boundaries(lines[header_index])
    names = [lines[header_index][start + 1:end].strip() for start, end in boundaries]
    wavelength_index = names.index("CENTRALWAVELNG")
    measurement_index = names.index("PL_TRANDEP")

    wavelength_um = []
    signal = []
    for line in lines[header_index + 1:]:
        if not line or line.startswith(("\\", "|")):
            continue
        wavelength_start, wavelength_end = boundaries[wavelength_index]
        measurement_start, measurement_end = boundaries[measurement_index]
        try:
            wavelength = float(line[wavelength_start + 1:wavelength_end].strip())
            measurement = float(line[measurement_start + 1:measurement_end].strip())
        except ValueError:
            continue
        if np.isfinite(wavelength) and np.isfinite(measurement):
            wavelength_um.append(wavelength)
            signal.append(measurement)

    if not wavelength_um:
        raise ValueError("No numeric wavelength/transit-depth pairs")
    wavelength_um = np.asarray(wavelength_um)
    signal = np.asarray(signal)
    order = np.argsort(wavelength_um)
    wavelength_um = wavelength_um[order]
    signal = signal[order]
    if np.any(np.diff(wavelength_um) <= 0):
        raise ValueError("Archive spectrum has duplicate or unordered wavelengths")

    features = interpolate_spectrum(wavelength_um, signal, common_grid_um)
    return features, metadata.get("PL_NAME", path.stem)


def load_archive_partitions(path: Path) -> pd.DataFrame:
    "Load and validate archive partition metadata, normalize its fields, and return the assignments."
    frame = read_csv_with_trimmed_headers(path)
    required = {"filename", "planet", "type", "instrument", "split"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} must contain columns: {sorted(required)}")
    for column in required:
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    if frame["filename"].duplicated().any():
        raise ValueError(f"{path} contains duplicate filenames")
    expected_splits = {*PARTITIONS, "excluded"}
    if not set(frame["split"].str.lower()).issubset(expected_splits):
        raise ValueError(f"{path} contains unknown split assignments")
    frame["split"] = frame["split"].str.lower()
    return frame


def score_archive(
    model: ProbabilisticClassifier,
    partitions_path: Path,
    archive_directory: Path,
    common_grid_um: np.ndarray,
    output_path: Path,
    model_name: str = "logistic_regression",
) -> pd.DataFrame:
    "Predict biosignature probabilities for eligible archive spectra, save per-file results, and return the result table."
    assignments = load_archive_partitions(partitions_path)
    results = []
    features = []
    feature_record_indexes = []

    for row in assignments.to_dict(orient="records"):
        result = {
            "dataset": "archive",
            "model": model_name,
            "filename": row["filename"],
            "sample_id": "",
            "planet": row["planet"],
            "planet_type": "",
            "spectrum_type": row["type"],
            "instrument": row["instrument"],
            "partition": row["split"],
            "status": "",
            "failure_reason": "",
            "true_biosignature_label": np.nan,
            "biosignature_probability": np.nan,
            "biosignature_prediction": np.nan,
            "prediction_scope": "",
            "model_training_partitions": "synthetic train+validation",
            "evaluation_eligible": False,
            "correct": np.nan,
        }
        results.append(result)
        if row["split"] == "excluded":
            result["status"] = "excluded"
            result["failure_reason"] = "marked excluded in partitions.csv"
            continue
        if row["type"].lower() != "transmission":
            result["status"] = "failed"
            result["failure_reason"] = "unsupported spectrum type"
            continue

        path = archive_directory / row["filename"]
        if not path.is_file():
            result["status"] = "failed"
            result["failure_reason"] = "archive spectrum file not found"
            continue
        try:
            feature, _ = read_transmission_spectrum(path, common_grid_um)
        except (OSError, StopIteration, ValueError, IndexError) as error:
            result["status"] = "failed"
            result["failure_reason"] = str(error)
            continue

        result["status"] = "ready"
        features.append(feature)
        feature_record_indexes.append(len(results) - 1)

    if features:
        probabilities = positive_class_probabilities(model, np.asarray(features))
        predictions = (probabilities >= 0.5).astype(np.int8)
        for record_index, probability, prediction in zip(
            feature_record_indexes, probabilities, predictions
        ):
            results[record_index]["status"] = "predicted"
            results[record_index]["biosignature_probability"] = float(probability)
            results[record_index]["biosignature_prediction"] = int(prediction)
            results[record_index]["prediction_scope"] = "archive inference; unlabeled"

    output = pd.DataFrame(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False)
    return output


def write_synthetic_results(
    output_path: Path,
    row_ids: np.ndarray,
    planet_types: np.ndarray,
    labels: np.ndarray,
    indexes: dict[str, np.ndarray],
    probabilities_by_partition: dict[str, np.ndarray],
    wavelength_um: np.ndarray,
    model_name: str = "logistic_regression",
) -> pd.DataFrame:
    """Save comparable per-spectrum scores while flagging in-sample predictions."""
    partitions = np.empty(labels.size, dtype=object)
    probabilities = np.empty(labels.size, dtype=float)
    predictions = np.empty(labels.size, dtype=np.int8)
    scopes = np.empty(labels.size, dtype=object)
    training_partitions = np.empty(labels.size, dtype=object)
    evaluation_eligible = np.zeros(labels.size, dtype=bool)

    prediction_sets = (
        ("train", "training_in_sample", "train", False),
        ("validation", "validation_holdout", "train", True),
        ("test", "independent_test", "train+validation", True),
    )
    for name, scope, fit_partitions, is_evaluation in prediction_sets:
        selected = indexes[name]
        partitions[selected] = name
        probabilities[selected] = probabilities_by_partition[name]
        predictions[selected] = (probabilities[selected] >= 0.5).astype(np.int8)
        scopes[selected] = scope
        training_partitions[selected] = fit_partitions
        evaluation_eligible[selected] = is_evaluation

    correct = [
        bool(label == prediction) if eligible else None
        for label, prediction, eligible in zip(labels, predictions, evaluation_eligible)
    ]
    results = pd.DataFrame({
        "dataset": "synthetic",
        "model": model_name,
        "filename": "",
        "sample_id": row_ids,
        "planet": "",
        "planet_type": planet_types,
        "spectrum_type": "Synthetic transmission",
        "instrument": "petitRADTRANS",
        "partition": partitions,
        "status": "scored",
        "failure_reason": "",
        "true_biosignature_label": labels,
        "biosignature_probability": probabilities,
        "biosignature_prediction": predictions,
        "prediction_scope": scopes,
        "model_training_partitions": training_partitions,
        "evaluation_eligible": evaluation_eligible,
        "correct": correct,
        "wavelength_min_um": wavelength_um[0],
        "wavelength_max_um": wavelength_um[-1],
        "wavelength_bin_count": wavelength_um.size,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    return results


def print_comparison_statistics(
    synthetic_results: pd.DataFrame, archive_results: pd.DataFrame
) -> None:
    "Compare held-out synthetic and unlabeled archive score distributions without presenting them as archive accuracy."
    print("\n=== Synthetic vs. archival score comparison ===")
    synthetic_holdout = synthetic_results.loc[
        synthetic_results["evaluation_eligible"]
    ]
    archive_scored = archive_results.loc[archive_results["status"] == "predicted"]
    for title, frame in (
        ("Synthetic held-out (validation + test)", synthetic_holdout),
        ("Archive scored (unlabeled)", archive_scored),
    ):
        if frame.empty:
            print(f"{title}: no scores")
            continue
        print(
            f"{title}: n={len(frame)}, mean probability="
            f"{frame['biosignature_probability'].mean():.3f}, "
            f"median={frame['biosignature_probability'].median():.3f}, "
            f"predicted positive rate="
            f"{frame['biosignature_prediction'].mean():.3f}"
        )
    print(
        "This is a score-distribution comparison, not an archive performance "
        "evaluation: archival target labels are unavailable."
    )


def print_synthetic_statistics(
    stats: dict,
    labels: np.ndarray,
    row_ids: np.ndarray,
    manifest: pd.DataFrame,
    indexes: dict[str, np.ndarray],
) -> None:
    "Report synthetic-data validity, class balance, and usable samples in each manifest partition."
    print("\n=== Synthetic data ===")
    print(f"Parameter rows: {stats['parameter_rows']}")
    if stats["parameter_valid_rows"] is not None:
        print(
            "Generator marked valid/failed: "
            f"{stats['parameter_valid_rows']}/"
            f"{stats['parameter_rows'] - stats['parameter_valid_rows']}"
        )
    print(
        f"Model-ready NPZ rows: {stats['npz_rows']} "
        f"(finite success={stats['npz_rows'] - stats['npz_nonfinite_rows']}, "
        f"non-finite failure={stats['npz_nonfinite_rows']})"
    )
    print(f"Selected-band normalization failures: {stats['band_invalid_rows']}")
    print(f"Usable for fitting in selected band: {len(row_ids)}")
    print(f"Class counts: {dict(zip(*np.unique(labels, return_counts=True)))}")
    print(f"Manifest rows: {len(manifest)}")
    manifest_counts = (
        manifest["partition"].value_counts().reindex(PARTITIONS, fill_value=0)
    )
    print("Manifest assignments:")
    print(manifest_counts.to_string())
    print("Usable samples by split:")
    for name in PARTITIONS:
        split_labels = labels[indexes[name]]
        class_counts = dict(zip(*np.unique(split_labels, return_counts=True)))
        print(f"  {name}: {len(indexes[name])} usable; class counts={class_counts}")


def print_archive_statistics(results: pd.DataFrame) -> None:
    "Report archive prediction, failure, and exclusion counts and summarize predicted probabilities by partition."
    print("\n=== Archival inference ===")
    excluded = int((results["status"] == "excluded").sum())
    success = int((results["status"] == "predicted").sum())
    failure = int((results["status"] == "failed").sum())
    print(f"Partition-table rows: {len(results)}")
    print(f"Predicted successfully: {success}")
    print(f"Processing/inference failures: {failure}")
    print(f"Excluded by partition table: {excluded}")
    print("Per-partition results:")
    for name in (*PARTITIONS, "excluded"):
        subset = results.loc[results["partition"] == name]
        predicted = subset.loc[subset["status"] == "predicted"]
        positive = int((predicted["biosignature_prediction"] == 1).sum())
        negative = int((predicted["biosignature_prediction"] == 0).sum())
        if len(predicted):
            probability_stats = predicted["biosignature_probability"].agg(
                ["mean", "median", "min", "max"]
            )
            summary = (
                f"probability mean/median/min/max="
                f"{probability_stats['mean']:.3f}/"
                f"{probability_stats['median']:.3f}/"
                f"{probability_stats['min']:.3f}/"
                f"{probability_stats['max']:.3f}"
            )
        else:
            summary = "no predicted samples"
        print(
            f"  {name}: assigned={len(subset)}, predicted={len(predicted)}, "
            f"failed={int((subset['status'] == 'failed').sum())}, "
            f"positive={positive}, negative={negative}; {summary}"
        )
    print(
        "Archive accuracy/precision/recall: unavailable; "
        "partitions.csv contains no target labels."
    )
    if failure:
        print("Failure details:")
        for row in results.loc[results["status"] == "failed"].itertuples():
            print(f"  {row.partition} {row.filename}: {row.failure_reason}")


def make_model() -> Pipeline:
    "Create a standardized logistic-regression classifier with the configured random seed."
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(random_state=0)),
    ])


def report_coefficients(model: Pipeline, wavelength_um: np.ndarray) -> None:
    "Print the ten wavelength bins with the largest absolute standardized logistic-regression coefficients."
    classifier = model.named_steps["logistic_regression"]
    coefficients = classifier.coef_[0]
    top_indexes = np.argsort(np.abs(coefficients))[::-1][:10]

    print("\nTop standardized logistic-regression coefficients")
    print("Positive coefficient: higher feature increases target-gas log-odds.")
    for index in top_indexes:
        print(f"  {wavelength_um[index]:.4f} um: {coefficients[index]:+.4f}")
    print(f"Intercept: {classifier.intercept_[0]:+.4f}")


def main() -> None:
    "Train and evaluate the logistic-regression model on synthetic spectra, score archive spectra, and write result tables."
    parser = argparse.ArgumentParser(
        description="Evaluate logistic regression on synthetic and archive spectra."
    )
    parser.add_argument("--data", type=Path, default=SYNTHETIC_DATA)
    parser.add_argument("--parameters", type=Path, default=SYNTHETIC_PARAMETERS)
    parser.add_argument("--manifest", type=Path, default=SYNTHETIC_MANIFEST)
    parser.add_argument("--partitions", type=Path, default=ARCHIVE_PARTITIONS)
    parser.add_argument("--archive-dir", type=Path, default=ARCHIVE_DIRECTORY)
    parser.add_argument("--lower-micron", type=float, default=DEFAULT_LOWER_MICRON)
    parser.add_argument("--upper-micron", type=float, default=DEFAULT_UPPER_MICRON)
    parser.add_argument(
        "--synthetic-output",
        type=Path,
        default=SYNTHETIC_DIRECTORY / f"synthetic_lr_results_{SEED_TAG}.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "ExoData" / "archival_lr_results.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=SYNTHETIC_DIRECTORY / f"synthetic_lr_model_{SEED_TAG}.joblib",
    )
    parser.add_argument(
        "--calibration-plot",
        type=Path,
        default=SYNTHETIC_DIRECTORY / f"synthetic_lr_calibration_{SEED_TAG}.png",
    )
    args = parser.parse_args()
    if args.lower_micron >= args.upper_micron:
        parser.error("--lower-micron must be less than --upper-micron")

    spectra_ppm, labels, row_ids, planet_types, wavelength_um, data_stats = (
        load_synthetic(args.data, args.parameters)
    )
    features, common_grid_um, valid_band = prepare_synthetic_features(
        spectra_ppm, wavelength_um, args.lower_micron, args.upper_micron
    )
    data_stats["band_invalid_rows"] = int((~valid_band).sum())
    labels = labels[valid_band]
    row_ids = row_ids[valid_band]
    planet_types = planet_types[valid_band]
    manifest, indexes = load_synthetic_partitions(
        args.manifest, row_ids, labels, planet_types
    )

    print_synthetic_statistics(data_stats, labels, row_ids, manifest, indexes)
    print(
        f"Model wavelength band: {common_grid_um[0]:.4f}-"
        f"{common_grid_um[-1]:.4f} um ({common_grid_um.size} bins)"
    )

    validation_model = make_model()
    validation_model.fit(features[indexes["train"]], labels[indexes["train"]])
    train_probabilities = positive_class_probabilities(
        validation_model, features[indexes["train"]]
    )
    validation_probabilities = positive_class_probabilities(
        validation_model, features[indexes["validation"]]
    )
    validation_predictions = (validation_probabilities >= 0.5).astype(np.int8)
    report_metrics(
        "Synthetic validation metrics (LR fit on train)",
        labels[indexes["validation"]],
        validation_predictions,
        validation_probabilities,
    )

    final_fit_indexes = np.concatenate((indexes["train"], indexes["validation"]))
    final_model = make_model()
    final_model.fit(features[final_fit_indexes], labels[final_fit_indexes])
    test_probabilities = positive_class_probabilities(
        final_model, features[indexes["test"]]
    )
    test_predictions = (test_probabilities >= 0.5).astype(np.int8)
    report_metrics(
        "Independent synthetic test metrics (LR fit on train + validation)",
        labels[indexes["test"]],
        test_predictions,
        test_probabilities,
    )
    plot_calibration(
        labels[indexes["test"]],
        test_probabilities,
        args.calibration_plot,
    )
    report_coefficients(final_model, common_grid_um)

    synthetic_results = write_synthetic_results(
        args.synthetic_output,
        row_ids,
        planet_types,
        labels,
        indexes,
        {
            "train": train_probabilities,
            "validation": validation_probabilities,
            "test": test_probabilities,
        },
        common_grid_um,
        model_name="logistic_regression",
    )
    print(
        f"Saved {len(synthetic_results)} synthetic per-spectrum results "
        f"({int(synthetic_results['evaluation_eligible'].sum())} held-out, "
        f"{int((~synthetic_results['evaluation_eligible']).sum())} training/in-sample) "
        f"to {args.synthetic_output}"
    )

    args.model.parent.mkdir(parents=True, exist_ok=True)
    dump(final_model, args.model)
    print(f"Saved final synthetic-trained LR pipeline: {args.model}")

    archive_results = score_archive(
        final_model,
        args.partitions,
        args.archive_dir,
        common_grid_um,
        args.output,
        model_name="logistic_regression",
    )
    print_archive_statistics(archive_results)
    print(f"Saved per-spectrum archival LR results: {args.output}")
    print_comparison_statistics(synthetic_results, archive_results)


if __name__ == "__main__":
    main()
