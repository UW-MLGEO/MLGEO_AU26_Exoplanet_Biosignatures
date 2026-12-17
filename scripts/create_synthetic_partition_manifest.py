#!/usr/bin/env python3
"""Create a reproducible train/validation/test manifest for synthetic spectra."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_SEED = 42
TEST_FRACTION = 0.15
VALIDATION_USAGE = "validation evaluation; included in final model fit"
PARTITION_USAGE = {
    "train": "fit initial model; included in final model fit",
    "validation": VALIDATION_USAGE,
    "test": "independent final evaluation only; excluded from model fits",
}


def read_synthetic_metadata(
    data_path: Path,
    parameters_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and align model-ready spectra with their source IDs, labels, and planet types."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Synthetic data file not found: {data_path}")
    if not parameters_path.is_file():
        raise FileNotFoundError(f"Synthetic parameter file not found: {parameters_path}")

    with np.load(data_path) as data:
        required = {"spectra_ppm", "wavelength_um", "labels", "row_ids"}
        missing = required.difference(data.files)
        if missing:
            raise ValueError(f"{data_path} is missing required arrays: {sorted(missing)}")
        spectra = np.asarray(data["spectra_ppm"], dtype=float)
        wavelength_um = np.asarray(data["wavelength_um"], dtype=float)
        labels = np.asarray(data["labels"])
        row_ids = np.asarray(data["row_ids"])

    if spectra.ndim != 2 or spectra.shape[1] != wavelength_um.size:
        raise ValueError("Synthetic spectra must have one column per wavelength bin")
    if labels.ndim != 1 or row_ids.ndim != 1:
        raise ValueError("Synthetic labels and row IDs must be one-dimensional")
    if spectra.shape[0] != labels.size or labels.size != row_ids.size:
        raise ValueError("Synthetic spectra, labels, and row IDs are not row-aligned")
    if not row_ids.size or not wavelength_um.size:
        raise ValueError("Synthetic data and wavelength grid must not be empty")
    if not np.isfinite(wavelength_um).all() or np.any(np.diff(wavelength_um) <= 0):
        raise ValueError("Synthetic wavelength bins must be finite and strictly increasing")
    if not np.isfinite(spectra).all():
        raise ValueError("Model-ready synthetic spectra must contain only finite values")
    if np.unique(row_ids).size != row_ids.size:
        raise ValueError("Synthetic source row IDs must be unique")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Synthetic biosignature labels must contain only 0 and 1")
    labels = labels.astype(np.int8)

    parameters = pd.read_csv(parameters_path, skipinitialspace=True)
    parameters.columns = parameters.columns.str.strip()
    required_parameters = {"id", "planet_type", "biosignature_label"}
    if not required_parameters.issubset(parameters.columns):
        raise ValueError(
            f"{parameters_path} must contain columns: {sorted(required_parameters)}"
        )
    parameters["id"] = pd.to_numeric(parameters["id"], errors="raise")
    parameters = parameters.set_index("id")
    if not parameters.index.is_unique:
        raise ValueError(f"{parameters_path} contains duplicate source row IDs")
    if not np.isin(row_ids, parameters.index).all():
        raise ValueError("Some synthetic spectra have no matching parameter row")

    aligned = parameters.loc[row_ids]
    planet_types = aligned["planet_type"].astype(str).str.strip().to_numpy()
    parameter_labels = pd.to_numeric(
        aligned["biosignature_label"], errors="raise"
    ).to_numpy(dtype=np.int8)
    if not np.array_equal(parameter_labels, labels):
        raise ValueError("Synthetic data labels do not match the parameter table")
    if not np.isin(planet_types, ["terrestrial", "gas_giant"]).all():
        raise ValueError("Unexpected planet type in synthetic parameter table")

    return spectra, wavelength_um, labels, row_ids, planet_types


def create_partition_manifest(
    data_path: Path,
    parameters_path: Path,
    seed: int,
) -> pd.DataFrame:
    """Create the seeded 70/15/15 split, stratified by planet type and target label."""
    spectra, wavelength_um, labels, row_ids, planet_types = read_synthetic_metadata(
        data_path, parameters_path
    )
    spectrum_rows = np.arange(row_ids.size)
    strata = np.array(
        [f"{planet_type}|{label}" for planet_type, label in zip(planet_types, labels)]
    )

    train_validation_rows, test_rows = train_test_split(
        spectrum_rows,
        test_size=TEST_FRACTION,
        random_state=seed,
        stratify=strata,
    )
    train_rows, validation_rows = train_test_split(
        train_validation_rows,
        test_size=test_rows.size,
        random_state=seed,
        stratify=strata[train_validation_rows],
    )

    partitions = np.empty(row_ids.size, dtype=object)
    partitions[train_rows] = "train"
    partitions[validation_rows] = "validation"
    partitions[test_rows] = "test"

    results = pd.DataFrame({
        "sample_id": row_ids,
        "spectrum_row": spectrum_rows,
        "planet_type": planet_types,
        "biosignature_label": labels,
        "partition": partitions,
        "rf_usage": [PARTITION_USAGE[name] for name in partitions],
        "split_seed": seed,
        "source_file": data_path.name,
        "wavelength_bin_count": wavelength_um.size,
        "wavelength_min_um": wavelength_um[0],
        "wavelength_max_um": wavelength_um[-1],
    })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the seeded synthetic train/validation/test manifest."
    )
    parser.add_argument("--seed", type=int, default=SYNTHETIC_SEED)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--parameters", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.seed <= np.iinfo(np.uint32).max:
        parser.error("--seed must be between 0 and 4294967295")

    seed_tag = f"S{args.seed}"
    data_path = args.data or (
        PROJECT_ROOT / "ExoSyn" / f"synthetic_classification_data_{seed_tag}.npz"
    )
    parameters_path = args.parameters or (
        PROJECT_ROOT / "ExoSyn" / f"spectra_params_{seed_tag}.csv"
    )
    output_path = args.output or (
        PROJECT_ROOT / "notebooks" / f"synthetic_rf_partition_manifest_{seed_tag}.csv"
    )
    if output_path.resolve() in {data_path.resolve(), parameters_path.resolve()}:
        parser.error("--output must not overwrite an input file")

    manifest = create_partition_manifest(data_path, parameters_path, args.seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_path, index=False)
    print(f"Saved {len(manifest)} assignments to {output_path}")
    print(manifest["partition"].value_counts().reindex(
        ["train", "validation", "test"], fill_value=0
    ).to_string())


if __name__ == "__main__":
    main()
