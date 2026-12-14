#!/usr/bin/env python3
"""Preliminary synthetic-to-NASA random forest for molecular presence."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MOLECULES = ["O2", "O3", "CH4", "CO2", "H2O", "SO2", "CO", "H2S"] #possibly remove H2S, it's just so undetectable.


def relative_spectrum(wavelength_um: np.ndarray, signal: np.ndarray) -> np.ndarray:
    """Remove the continuum scale before fitting wavelength-shape features."""
    finite = np.isfinite(wavelength_um) & np.isfinite(signal)
    wavelength_um = wavelength_um[finite]
    signal = signal[finite]

    if signal.size < 2:
        raise ValueError("Spectrum has fewer than two usable points")

    order = np.argsort(wavelength_um)
    wavelength_um = wavelength_um[order]
    signal = signal[order]

    baseline = np.median(signal)
    if not np.isfinite(baseline) or baseline == 0:
        raise ValueError("Spectrum has no usable continuum baseline")

    return wavelength_um, (signal / baseline) - 1.0


def interpolate_spectrum(
    wavelength_um: np.ndarray,
    relative_signal: np.ndarray,
    common_grid_um: np.ndarray,
) -> np.ndarray:
    if wavelength_um[-1] <= wavelength_um[0]:
        raise ValueError("Spectrum wavelengths are not ordered")

    interpolated = np.interp(
        common_grid_um,
        wavelength_um,
        relative_signal,
        left=np.nan,
        right=np.nan,
    )
    if np.isnan(interpolated).any():
        raise ValueError("Spectrum does not cover the common wavelength grid")
    return interpolated


def column_boundaries(header_line: str) -> list[tuple[int, int]]:
    separators = [i for i, character in enumerate(header_line) if character == "|"]
    return list(zip(separators, separators[1:]))


def column_names(header_line: str) -> list[str]:
    return [
        header_line[start + 1:end].strip()
        for start, end in column_boundaries(header_line)
    ]


def numeric(value: str) -> float | None:
    try:
        number = float(value.strip())
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def read_transmission_spectrum(
    path: Path,
    common_grid_um: np.ndarray,
) -> tuple[np.ndarray, str]:
    lines = path.read_text().splitlines()
    metadata = {line[1:].split("=", 1)[0].strip(): line[1:].split("=", 1)[1].strip()
                for line in lines if line.startswith("\\") and "=" in line}

    header_index = next(
        i for i, line in enumerate(lines)
        if line.startswith("|") and "CENTRALWAVELNG" in line and "PL_TRANDEP" in line
    )
    names = column_names(lines[header_index])
    boundaries = column_boundaries(lines[header_index])
    wavelength_index = names.index("CENTRALWAVELNG")
    measurement_index = names.index("PL_TRANDEP")

    wavelength_um = []
    signal = []
    for line in lines[header_index + 1:]:
        if not line or line.startswith(("\\", "|")):
            continue

        wavelength_start, wavelength_end = boundaries[wavelength_index]
        measurement_start, measurement_end = boundaries[measurement_index]
        wavelength = numeric(line[wavelength_start + 1:wavelength_end])
        measurement = numeric(line[measurement_start + 1:measurement_end])
        if wavelength is None or measurement is None:
            continue
        wavelength_um.append(wavelength)
        signal.append(measurement)

    if not wavelength_um:
        raise ValueError("No numeric wavelength/transit-depth pairs")

    wavelength_um_array = np.asarray(wavelength_um)
    signal_array = np.asarray(signal)
    wavelength_um_array, relative_signal = relative_spectrum(wavelength_um_array, signal_array)
    features = interpolate_spectrum(wavelength_um_array, relative_signal, common_grid_um)
    planet = metadata.get("PL_NAME", path.stem)
    return features, planet


def load_synthetic(project_root: Path, common_grid_um: np.ndarray):
    params = pd.read_csv(project_root / "spectra_params.csv")
    spectra = np.load(project_root / "spectra.npz")

    synthetic_wavelength_um = np.asarray(spectra["wavelength_cm"]) * 1e4
    synthetic_spectra_ppm = np.asarray(spectra["spectra_ppm"])

    if synthetic_spectra_ppm.shape[0] != len(params):
        raise ValueError("Synthetic parameter and spectrum row counts differ")

    features = []
    valid_rows = []
    for index, spectrum_ppm in enumerate(synthetic_spectra_ppm):
        if not np.isfinite(spectrum_ppm).all():
            continue
        wavelength_um, relative_signal = relative_spectrum(
            synthetic_wavelength_um, spectrum_ppm
        )
        features.append(interpolate_spectrum(wavelength_um, relative_signal, common_grid_um))
        valid_rows.append(index)

    features = np.asarray(features)
    params = params.iloc[valid_rows].reset_index(drop=True)
    labels = params[[f"present_{molecule}" for molecule in MOLECULES]].to_numpy(dtype=int)
    return features, labels


def load_archive(processed_directory: Path, common_grid_um: np.ndarray):
    features = []
    metadata = []

    for path in sorted(processed_directory.glob("*.tbl")):
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue

        spec_type = next(
            (line.split("=", 1)[1].strip() for line in lines
             if line.startswith("\\SPEC_TYPE")),
            None,
        )
        if spec_type != "Transmission":
            continue

        try:
            feature, planet = read_transmission_spectrum(path, common_grid_um)
        except (StopIteration, ValueError):
            continue

        features.append(feature)
        metadata.append({"file": path.name, "planet": planet})

    if not features:
        raise ValueError("No usable archive transmission spectra found")

    return np.asarray(features), pd.DataFrame(metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-points", type=int, default=100)
    parser.add_argument("--lower-micron", type=float, default=2.8843)
    parser.add_argument("--upper-micron", type=float, default=5.0725)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "synthetic_rf_predictions.csv")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "synthetic_rf_model.joblib")
    args = parser.parse_args()

    common_grid_um = np.linspace(args.lower_micron, args.upper_micron, args.grid_points)

    synthetic_features, synthetic_labels = load_synthetic(PROJECT_ROOT, common_grid_um)
    train_features, test_features, train_labels, test_labels = train_test_split(
        synthetic_features,
        synthetic_labels,
        test_size=0.20,
        random_state=42,
    )

    model = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=500,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
            min_samples_leaf=2,
        )
    )
    model.fit(train_features, train_labels)
    test_predictions = model.predict(test_features)

    print("Synthetic holdout validation")
    print(classification_report(
        test_labels,
        test_predictions,
        target_names=MOLECULES,
        zero_division=0,
    ))

    model.fit(synthetic_features, synthetic_labels)
    archive_features, archive_metadata = load_archive(
        PROJECT_ROOT / "ExoData" / "processed",
        common_grid_um,
    )
    probabilities = np.column_stack([
        (
            estimator.predict_proba(archive_features)[:, 1]
            if estimator.classes_.shape[0] == 2
            else np.ones(archive_features.shape[0], dtype=float)
            if estimator.classes_[0] == 1
            else np.zeros(archive_features.shape[0], dtype=float)
        )
        for estimator in model.estimators_
    ])

    predictions = archive_metadata.copy()
    for molecule_index, molecule in enumerate(MOLECULES):
        predictions[f"present_{molecule}_probability"] = probabilities[:, molecule_index]

    predictions.to_csv(args.output, index=False)
    dump(model, args.model)
    print(f"Predicted molecular presence probabilities for {len(predictions)} archive spectra")
    print(f"Saved {args.output}")
    print(f"Saved {args.model}")


if __name__ == "__main__":
    main()
