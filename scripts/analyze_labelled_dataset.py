
import json
from pathlib import Path

import pandas as pd


METADATA_FILE = Path("download_progress/recordings_metadata.jsonl")
INVENTORY_FILE = Path("results/dataset_validation/audio_inventory.csv")
OUTPUT_DIR = Path("results/labelled_dataset_analysis")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_id(value):
    """Normalize recording IDs for reliable matching."""
    if pd.isna(value):
        return ""

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value


def load_metadata(file_path):
    """Load JSONL metadata and report malformed lines."""
    records = []
    malformed_lines = []

    with file_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                malformed_lines.append(line_number)

    return pd.DataFrame(records), malformed_lines


def save_csv(dataframe, filename):
    dataframe.to_csv(OUTPUT_DIR / filename, index=False)


def main():
    print("\nFINAL DATASET AUDIT")
    print("=" * 60)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"Missing metadata: {METADATA_FILE}")

    if not INVENTORY_FILE.exists():
        raise FileNotFoundError(f"Missing inventory: {INVENTORY_FILE}")

    # Load metadata and audio inventory
    metadata, malformed_lines = load_metadata(METADATA_FILE)
    inventory = pd.read_csv(INVENTORY_FILE)

    required_metadata = {"id", "gen", "sp"}
    required_inventory = {
        "recording_id", "filename", "region", "drive_path"
    }

    if not required_metadata.issubset(metadata.columns):
        raise ValueError("Metadata is missing required columns.")

    if not required_inventory.issubset(inventory.columns):
        raise ValueError("Audio inventory is missing required columns.")

    metadata["recording_id"] = metadata["id"].apply(normalize_id)
    inventory["recording_id"] = inventory["recording_id"].apply(
        normalize_id
    )

    # Check duplicate IDs before matching
    metadata_duplicates = metadata[
        metadata["recording_id"].duplicated(keep=False)
        & (metadata["recording_id"] != "")
    ].copy()

    inventory_duplicates = inventory[
        inventory["recording_id"].duplicated(keep=False)
        & (inventory["recording_id"] != "")
    ].copy()

    print("\nINITIAL COUNTS")
    print("-" * 60)
    print("Metadata records:", len(metadata))
    print("Inventory records:", len(inventory))
    print("Malformed metadata lines:", len(malformed_lines))
    print("Duplicate metadata IDs:", len(metadata_duplicates))
    print("Duplicate inventory IDs:", len(inventory_duplicates))

    # Do not silently select between duplicate metadata records.
    if not metadata_duplicates.empty:
        save_csv(metadata_duplicates, "duplicate_metadata_ids.csv")
        raise ValueError(
            "Duplicate metadata IDs found. Inspect "
            "duplicate_metadata_ids.csv before continuing."
        )

    # Inventory must have one audio file per recording ID.
    if not inventory_duplicates.empty:
        save_csv(inventory_duplicates, "duplicate_inventory_ids.csv")
        raise ValueError(
            "Duplicate inventory IDs found. Inspect "
            "duplicate_inventory_ids.csv before continuing."
        )

    if (metadata["recording_id"] == "").any():
        raise ValueError("Metadata contains empty recording IDs.")

    if (inventory["recording_id"] == "").any():
        raise ValueError("Inventory contains empty recording IDs.")

    # Normalize taxonomy fields
    metadata["gen"] = metadata["gen"].fillna("").astype(str).str.strip()
    metadata["sp"] = metadata["sp"].fillna("").astype(str).str.strip()

    # Identify records without usable species labels
    invalid_values = {"", "mystery", "unknown", "nan", "none"}

    genus_invalid = metadata["gen"].str.lower().isin(invalid_values)
    species_invalid = metadata["sp"].str.lower().isin(invalid_values)

    metadata["has_species_label"] = ~(genus_invalid | species_invalid)

    metadata["species"] = (
        metadata["gen"] + " " + metadata["sp"]
    ).str.strip()

    # Match metadata with actual Google Drive audio files
    inventory_columns = [
        "recording_id",
        "filename",
        "region",
        "drive_path"
    ]

    matched = metadata.merge(
        inventory[inventory_columns],
        on="recording_id",
        how="left",
        indicator=True,
        validate="one_to_one"
    )

    matched["audio_available"] = matched["_merge"] == "both"

    # Assign an explicit reason to every excluded record
    def exclusion_reason(row):
        reasons = []

        if not row["has_species_label"]:
            reasons.append("unidentified_species")

        if not row["audio_available"]:
            reasons.append("audio_not_found_in_inventory")

        return ";".join(reasons)

    matched["exclusion_reason"] = matched.apply(
        exclusion_reason, axis=1
    )

    # Final metadata manifest for supervised classification
    labelled_audio = matched[
        matched["has_species_label"]
        & matched["audio_available"]
    ].copy()

    excluded = matched[
        matched["exclusion_reason"] != ""
    ].copy()

    # Exclusion and matching reports
    save_csv(
        excluded,
        "excluded_recordings.csv"
    )

    save_csv(
        matched,
        "metadata_inventory_match.csv"
    )

    save_csv(
        labelled_audio,
        "labelled_audio_manifest.csv"
    )

    # Species distribution using available audio only
    species_counts = (
        labelled_audio["species"]
        .value_counts()
        .rename_axis("species")
        .reset_index(name="recording_count")
    )

    save_csv(
        species_counts,
        "species_distribution_available_audio.csv"
    )

    # Species thresholds
    thresholds = [1, 2, 5, 10, 20, 30, 50, 100]

    threshold_rows = []

    for threshold in thresholds:
        count = int(
            (species_counts["recording_count"] >= threshold).sum()
        )

        threshold_rows.append({
            "minimum_recordings": threshold,
            "species_count": count
        })

    threshold_df = pd.DataFrame(threshold_rows)

    save_csv(
        threshold_df,
        "species_threshold_analysis.csv"
    )

    # Species recording-count ranges
    bins = [0, 1, 4, 9, 19, 49, float("inf")]
    labels = ["1", "2-4", "5-9", "10-19", "20-49", "50+"]

    species_counts["recording_range"] = pd.cut(
        species_counts["recording_count"],
        bins=bins,
        labels=labels
    )

    range_distribution = (
        species_counts["recording_range"]
        .value_counts(sort=False)
        .rename_axis("recording_range")
        .reset_index(name="species_count")
    )

    save_csv(
        range_distribution,
        "species_count_ranges.csv"
    )

    # Regional distribution from actual Drive inventory
    regional_counts = (
        labelled_audio["region"]
        .fillna("Unknown")
        .value_counts()
        .rename_axis("region")
        .reset_index(name="recording_count")
    )

    save_csv(
        regional_counts,
        "regional_distribution.csv"
    )

    # Country distribution
    country_counts = (
        labelled_audio["cnt"]
        .fillna("Unknown")
        .value_counts()
        .rename_axis("country")
        .reset_index(name="recording_count")
    )

    save_csv(
        country_counts,
        "country_distribution.csv"
    )

    # Audio-quality distribution
    quality_counts = (
        labelled_audio["q"]
        .fillna("Not provided")
        .astype(str)
        .str.upper()
        .value_counts()
        .rename_axis("quality")
        .reset_index(name="recording_count")
    )

    save_csv(
        quality_counts,
        "audio_quality_distribution.csv"
    )

    # Metadata identification-status distribution
    if "status" in labelled_audio.columns:
        status_counts = (
            labelled_audio["status"]
            .fillna("Not provided")
            .value_counts()
            .rename_axis("status")
            .reset_index(name="recording_count")
        )

        save_csv(
            status_counts,
            "identification_status_distribution.csv"
        )

    # Top and rare species
    save_csv(
        species_counts.head(20),
        "top_20_species.csv"
    )

    save_csv(
        species_counts[
            species_counts["recording_count"] <= 4
        ].sort_values("recording_count"),
        "rare_species.csv"
    )

    # Summary statistics
    total_metadata = len(metadata)
    total_inventory = len(inventory)
    total_labelled_metadata = int(metadata["has_species_label"].sum())
    total_unknown = total_metadata - total_labelled_metadata
    total_labelled_audio = len(labelled_audio)
    total_missing_audio = int((~matched["audio_available"]).sum())

    summary = {
        "total_metadata_records": int(total_metadata),
        "total_inventory_audio_files": int(total_inventory),
        "malformed_metadata_lines": len(malformed_lines),
        "duplicate_metadata_ids": len(metadata_duplicates),
        "duplicate_inventory_ids": len(inventory_duplicates),
        "unidentified_metadata_records": int(total_unknown),
        "labelled_metadata_records": int(total_labelled_metadata),
        "metadata_records_without_audio": total_missing_audio,
        "labelled_records_without_audio": int(
            (
                matched["has_species_label"]
                & ~matched["audio_available"]
            ).sum()
        ),
        "unidentified_records_with_audio": int(
            (
                ~matched["has_species_label"]
                & matched["audio_available"]
            ).sum()
        ),
        "final_labelled_audio_records": int(total_labelled_audio),
        "unique_species_labels": int(
            labelled_audio["species"].nunique()
        ),
        "mean_recordings_per_species": round(
            float(species_counts["recording_count"].mean()), 2
        ),
        "median_recordings_per_species": float(
            species_counts["recording_count"].median()
        ),
        "standard_deviation": round(
            float(species_counts["recording_count"].std()), 2
        ),
        "minimum_recordings_per_species": int(
            species_counts["recording_count"].min()
        ),
        "maximum_recordings_per_species": int(
            species_counts["recording_count"].max()
        ),
        "species_with_at_least_5_recordings": int(
            (species_counts["recording_count"] >= 5).sum()
        ),
        "species_with_at_least_10_recordings": int(
            (species_counts["recording_count"] >= 10).sum()
        ),
        "species_with_at_least_20_recordings": int(
            (species_counts["recording_count"] >= 20).sum()
        ),
        "species_with_at_least_50_recordings": int(
            (species_counts["recording_count"] >= 50).sum()
        )
    }

    with (OUTPUT_DIR / "analysis_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    # Terminal report
    print("\nDATASET RECONCILIATION")
    print("-" * 60)
    print("Total metadata:", total_metadata)
    print("Total Drive audio files:", total_inventory)
    print("Labelled metadata:", total_labelled_metadata)
    print("Unidentified metadata:", total_unknown)
    print("Missing audio:", total_missing_audio)
    print("Final labelled audio records:", total_labelled_audio)

    print("\nFINAL SPECIES STATISTICS")
    print("-" * 60)
    print("Unique species labels:", species_counts["species"].nunique())
    print("Mean recordings:", round(species_counts["recording_count"].mean(), 2))
    print("Median recordings:", species_counts["recording_count"].median())
    print("Standard deviation:", round(species_counts["recording_count"].std(), 2))

    print("\nSPECIES THRESHOLDS")
    print("-" * 60)
    print(threshold_df.to_string(index=False))

    print("\nTOP 20 SPECIES")
    print("-" * 60)
    print(species_counts.head(20).to_string(index=False))

    print("\nREGIONAL DISTRIBUTION")
    print("-" * 60)
    print(regional_counts.to_string(index=False))

    print("\nAUDIO QUALITY")
    print("-" * 60)
    print(quality_counts.to_string(index=False))

    print("\nANALYSIS COMPLETE")
    print("-" * 60)
    print("Reports saved to:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
