import csv
import json
import subprocess
from collections import Counter
from pathlib import Path

# Google Drive and project configuration
DRIVE_ROOT = "personaldrive:Wildlife_Bioacoustic_Research"
REGIONS = ["Asia", "Europe", "America", "Africa", "Australia"]

PROJECT_DIR = Path(__file__).resolve().parent.parent
METADATA_FILE = PROJECT_DIR / "download_progress" / "recordings_metadata.jsonl"
OUTPUT_DIR = PROJECT_DIR / "results" / "dataset_validation"

AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".flac"}
UNAVAILABLE_IDS = {"718095"}


def run_rclone(arguments):
    """Execute an rclone command."""
    result = subprocess.run(
        ["rclone"] + arguments,
        check=True,
        capture_output=True,
        text=True
    )
    return result.stdout


def load_metadata():
    """Load metadata and identify malformed JSONL entries."""
    metadata = {}
    malformed_lines = []

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            try:
                record = json.loads(line)
                recording_id = str(record["id"])
                metadata.setdefault(recording_id, record)

            except (json.JSONDecodeError, KeyError, TypeError):
                malformed_lines.append(line_number)

    return metadata, malformed_lines


def get_drive_inventory():
    """List audio recordings stored in each regional folder."""
    inventory = []
    seen_ids = {}
    duplicate_ids = []

    for region in REGIONS:
        folder = f"{DRIVE_ROOT}/{region}"

        output = run_rclone([
            "lsf", folder, "--files-only"
        ])

        for filename in output.splitlines():
            if Path(filename).suffix.lower() not in AUDIO_EXTENSIONS:
                continue

            recording_id = Path(filename).stem

            if recording_id.startswith("XC"):
                recording_id = recording_id[2:]

            row = {
                "recording_id": recording_id,
                "filename": filename,
                "region": region,
                "drive_path": f"{folder}/{filename}"
            }

            inventory.append(row)

            if recording_id in seen_ids:
                duplicate_ids.append({
                    "recording_id": recording_id,
                    "first_path": seen_ids[recording_id],
                    "duplicate_path": row["drive_path"]
                })
            else:
                seen_ids[recording_id] = row["drive_path"]

    return inventory, duplicate_ids


def write_csv(path, rows, fieldnames):
    """Save validation results as CSV files."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    """Compare Google Drive recordings against metadata."""

    print("Starting dataset validation...")

    metadata, malformed_lines = load_metadata()
    audio_files, duplicate_ids = get_drive_inventory()

    audio_ids = {
        row["recording_id"] for row in audio_files
    }

    metadata_ids = set(metadata)

    missing_metadata_ids = sorted(audio_ids - metadata_ids)

    metadata_without_audio_ids = sorted(
        metadata_ids - audio_ids - UNAVAILABLE_IDS
    )

    # Count recordings by region
    region_counts = Counter(
        row["region"] for row in audio_files
    )

    # Count recordings by species
    species_counts = Counter()

    for recording_id in audio_ids & metadata_ids:
        record = metadata[recording_id]

        genus = str(record.get("gen", "")).strip()
        species = str(record.get("sp", "")).strip()

        species_name = f"{genus} {species}".strip()

        if species_name:
            species_counts[species_name] += 1
        else:
            species_counts["Unknown / missing species"] += 1

    # Save complete audio inventory
    write_csv(
        OUTPUT_DIR / "audio_inventory.csv",
        audio_files,
        ["recording_id", "filename", "region", "drive_path"]
    )

    # Save duplicate recording IDs
    write_csv(
        OUTPUT_DIR / "duplicate_recording_ids.csv",
        duplicate_ids,
        ["recording_id", "first_path", "duplicate_path"]
    )

    # Save audio recordings without metadata
    write_csv(
        OUTPUT_DIR / "missing_metadata.csv",
        [{"recording_id": item} for item in missing_metadata_ids],
        ["recording_id"]
    )

    # Save metadata entries without corresponding audio
    write_csv(
        OUTPUT_DIR / "metadata_without_audio.csv",
        [{"recording_id": item} for item in metadata_without_audio_ids],
        ["recording_id"]
    )

    # Save species distribution
    species_rows = [
        {"species": species, "recording_count": count}
        for species, count in species_counts.most_common()
    ]

    write_csv(
        OUTPUT_DIR / "species_distribution.csv",
        species_rows,
        ["species", "recording_count"]
    )

    # Create a summary of validation results
    summary = {
        "audio_file_count": len(audio_files),
        "unique_audio_recording_ids": len(audio_ids),
        "metadata_recording_ids": len(metadata_ids),
        "duplicate_audio_ids": len(duplicate_ids),
        "audio_ids_missing_metadata": len(missing_metadata_ids),
        "metadata_ids_without_audio": len(metadata_without_audio_ids),
        "unavailable_audio_ids": sorted(UNAVAILABLE_IDS),
        "malformed_metadata_lines": malformed_lines,
        "regional_audio_counts": dict(region_counts),
        "unique_species": len(species_counts)
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with (OUTPUT_DIR / "validation_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    # Print results in Terminal
    print("\nDataset Validation Summary")
    print("--------------------------")

    print(f"Audio files: {len(audio_files)}")
    print(f"Unique recording IDs: {len(audio_ids)}")
    print(f"Metadata records: {len(metadata_ids)}")
    print(f"Duplicate IDs: {len(duplicate_ids)}")
    print(f"Audio without metadata: {len(missing_metadata_ids)}")

    print(
        "Metadata without audio: "
        f"{len(metadata_without_audio_ids)}"
    )

    print(f"Malformed metadata lines: {len(malformed_lines)}")
    print(f"Species represented: {len(species_counts)}")

    print("\nRegional Distribution")

    for region in REGIONS:
        print(f"{region}: {region_counts.get(region, 0)}")

    print(f"\nReports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()