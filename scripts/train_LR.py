#!/usr/bin/env python3
"""Fit notebook-style logistic regression and score the partitioned archive.

The notebook fits StandardScaler on training data only, then trains sklearn's
L2-regularized LogisticRegression. This script applies that workflow to the
project's fixed synthetic manifest and reports archive inference by the
partition assignments. Archive records have no target labels, so no archive
accuracy is claimed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_RF import (
    ARCHIVE_DIRECTORY,
    ARCHIVE_PARTITIONS,
    DEFAULT_LOWER_MICRON,
    DEFAULT_UPPER_MICRON,
    PROJECT_ROOT,
    SYNTHETIC_DATA,
    SYNTHETIC_MANIFEST,
    SYNTHETIC_PARAMETERS,
    load_synthetic,
    load_synthetic_partitions,
    positive_class_probabilities,
    prepare_synthetic_features,
    print_archive_statistics,
    print_comparison_statistics,
    print_synthetic_statistics,
    report_metrics,
    score_archive,
    write_synthetic_results,
)


def make_model() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logistic_regression", LogisticRegression(random_state=0)),
    ])


def report_coefficients(model: Pipeline, wavelength_um: np.ndarray) -> None:
    classifier = model.named_steps["logistic_regression"]
    coefficients = classifier.coef_[0]
    top_indexes = np.argsort(np.abs(coefficients))[::-1][:10]

    print("\nTop standardized logistic-regression coefficients")
    print("Positive coefficient: higher feature increases target-gas log-odds.")
    for index in top_indexes:
        print(f"  {wavelength_um[index]:.4f} um: {coefficients[index]:+.4f}")
    print(f"Intercept: {classifier.intercept_[0]:+.4f}")


def main() -> None:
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
        default=PROJECT_ROOT / "notebooks" / "synthetic_lr_results.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "ExoData" / "archival_lr_results.csv",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "synthetic_lr_model.joblib",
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
