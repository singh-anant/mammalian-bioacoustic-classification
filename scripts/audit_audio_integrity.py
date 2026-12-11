
import argparse
import json
import re
import subprocess
from pathlib import Path
from collections import Counter

import pandas as pd


INVENTORY_FILE = Path("results/dataset_validation/audio_inventory.csv")
METADATA_FILE = Path("download_progress/recordings_metadata.jsonl")
OUTPUT_DIR = Path("results/audio_integrity_audit")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_metadata():
    records = []

    with METADATA_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    df = pd.DataFrame(records)
    df["recording_id"] = df["id"].astype(str).str.strip()

    return df


def parse_duration(value):
    """Convert MM:SS or HH:MM:SS to seconds."""
    if not value or pd.isna(value):
        return None

    try:
        parts = str(value).strip().split(":")
        parts = [float(part) for part in parts]

        if len(parts) == 2:
            return parts[0] * 60 + parts[1]

        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]

    except (ValueError, TypeError):
        pass

    return None


def parse_ffmpeg_output(stderr):
    """Extract basic audio information from FFmpeg output."""
    text = stderr.decode("utf-8", errors="replace")

    duration = None
    sample_rate = None
    channels = None
    codec = None
    audio_format = None

    duration_match = re.search(
        r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)",
        text
    )

    if duration_match:
        hours, minutes, seconds = duration_match.groups()

        duration = (
            int(hours) * 3600
            + int(minutes) * 60
            + float(seconds)
        )

    format_match = re.search(
        r"Input #0,\s*([^,\s]+)",
        text
    )

    if format_match:
        audio_format = format_match.group(1)

    audio_match = re.search(
        r"Audio:\s*([^,\s]+).*?(\d+)\s*Hz,\s*([^,\n]+)",
        text
    )

    if audio_match:
        codec = audio_match.group(1)
        sample_rate = int(audio_match.group(2))

        channel_text = audio_match.group(3).strip().lower()

        if channel_text.startswith("mono"):
            channels = 1
        elif channel_text.startswith("stereo"):
            channels = 2
        else:
            channel_match = re.search(
                r"(\d+)\s+channels?",
                channel_text
            )

            if channel_match:
                channels = int(channel_match.group(1))

    return {
        "actual_duration_seconds": duration,
        "sample_rate": sample_rate,
        "channels": channels,
        "codec": codec,
        "audio_format": audio_format
    }


def audit_recording(row, timeout):
    """Stream one recording from Drive and fully decode it."""
    remote_path = row["drive_path"]

    result = {
        "recording_id": str(row["recording_id"]),
        "filename": row["filename"],
        "region": row["region"],
        "drive_path": remote_path,
        "recordist": row.get("rec"),
        "species": row.get("species"),
        "metadata_duration_seconds": parse_duration(
            row.get("length")
        ),
        "quality": row.get("q"),
        "status": "failed",
        "error": "",
        "bytes_streamed": None
    }

    rclone_process = None
    ffmpeg_process = None

    try:
        # Stream the remote recording without saving it locally.
        rclone_process = subprocess.Popen(
            ["rclone", "cat", remote_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        # Decode the complete stream using FFmpeg.
        ffmpeg_process = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-v", "info",
                "-i", "pipe:0",
                "-map", "0:a:0",
                "-f", "null",
                "-"
            ],
            stdin=rclone_process.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE
        )

        # Allow FFmpeg to receive EOF from rclone.
        rclone_process.stdout.close()

        _, ffmpeg_stderr = ffmpeg_process.communicate(
            timeout=timeout
        )

        rclone_stderr = rclone_process.stderr.read()
        rclone_return_code = rclone_process.wait()

        if rclone_return_code != 0:
            result["error"] = (
                rclone_stderr.decode(
                    "utf-8", errors="replace"
                )[-1000:]
            )
            return result

        parsed = parse_ffmpeg_output(ffmpeg_stderr)
        result.update(parsed)

        if ffmpeg_process.returncode == 0:
            result["status"] = "valid"
        else:
            result["error"] = ffmpeg_stderr.decode(
                "utf-8", errors="replace"
            )[-1500:]

    except subprocess.TimeoutExpired:
        result["status"] = "timeout"
        result["error"] = f"Processing exceeded {timeout} seconds"

    except Exception as error:
        result["status"] = "failed"
        result["error"] = str(error)

    finally:
        for process in [ffmpeg_process, rclone_process]:
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()

    # Compare actual duration against Xeno-canto metadata.
    actual = result.get("actual_duration_seconds")
    expected = result.get("metadata_duration_seconds")

    if actual is not None and expected is not None:
        result["duration_difference_seconds"] = round(
            abs(actual - expected), 2
        )
    else:
        result["duration_difference_seconds"] = None

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Stream and audit Xeno-canto audio files."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="Number of recordings to audit. Default: 5"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Audit the complete audio inventory."
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Maximum seconds allowed per recording."
    )

    args = parser.parse_args()

    if args.limit < 1:
        raise ValueError("--limit must be at least 1.")

    for executable in ["rclone", "ffmpeg"]:
        check = subprocess.run(
            ["which", executable],
            capture_output=True,
            text=True
        )

        if check.returncode != 0:
            raise RuntimeError(
                f"{executable} is not installed or not in PATH."
            )

    # inventory = pd.read_csv(INVENTORY_FILE)
    # metadata = load_metadata()
    inventory = pd.read_csv(
        INVENTORY_FILE,
        dtype={"recording_id": str}
    )

    metadata = load_metadata()

    inventory["recording_id"] = (
        inventory["recording_id"].astype(str).str.strip()
    )

    metadata["recording_id"] = (
        metadata["recording_id"].astype(str).str.strip()
    )
    

    # Merge inventory with recording metadata.
    metadata_columns = [
        "recording_id", "rec", "length", "q", "gen", "sp"
    ]

    merged = inventory.merge(
        metadata[metadata_columns],
        on="recording_id",
        how="left",
        validate="one_to_one"
    )

    merged["species"] = (
        merged["gen"].fillna("").astype(str).str.strip()
        + " "
        + merged["sp"].fillna("").astype(str).str.strip()
    ).str.strip()

    # Select recordings to audit.
    if not args.all:
        merged = merged.head(args.limit)

    total = len(merged)

    print("\nAUDIO INTEGRITY AUDIT")
    print("=" * 55)
    print("Recordings to audit:", total)
    print("Streaming source: Google Drive via rclone")
    print("Local audio downloads: None")
    print()

    # Load previous results to support resuming
    results_file = OUTPUT_DIR / "audio_audit_results.csv"

    if results_file.exists():
        previous_df = pd.read_csv(
            results_file,
            dtype={"recording_id": str}
        )

        results = previous_df.to_dict("records")
    else:
        results = []

    completed_ids = {
        str(record["recording_id"])
        for record in results
    }

    pending = merged[
        ~merged["recording_id"].astype(str).isin(completed_ids)
    ]

    total_pending = len(pending)

    print("Previously completed:", len(completed_ids))
    print("Remaining recordings:", total_pending)

    for index, (_, row) in enumerate(
        pending.iterrows(), start=1
    ):
        recording_id = str(row["recording_id"])

        print(
            f"[{index}/{total_pending}] "
            f"Auditing XC{recording_id}..."
        )

        result = audit_recording(row, args.timeout)
        results.append(result)

        print("Status:", result["status"])

        # Save progress after every recording.
        pd.DataFrame(results).to_csv(
            results_file,
            index=False
        )

    results_df = pd.DataFrame(results)

    # Generate summary reports.
    status_counts = (
        results_df["status"]
        .value_counts()
        .rename_axis("status")
        .reset_index(name="recording_count")
    )

    format_counts = (
        results_df["audio_format"]
        .fillna("Unknown")
        .value_counts()
        .rename_axis("audio_format")
        .reset_index(name="recording_count")
    )

    sample_rate_counts = (
        results_df["sample_rate"]
        .fillna(0)
        .value_counts()
        .rename_axis("sample_rate")
        .reset_index(name="recording_count")
    )

    channel_counts = (
        results_df["channels"]
        .fillna(0)
        .value_counts()
        .rename_axis("channels")
        .reset_index(name="recording_count")
    )

    save_reports = {
        "audit_status_summary.csv": status_counts,
        "audio_format_distribution.csv": format_counts,
        "sample_rate_distribution.csv": sample_rate_counts,
        "channel_distribution.csv": channel_counts
    }

    for filename, dataframe in save_reports.items():
        dataframe.to_csv(
            OUTPUT_DIR / filename,
            index=False
        )

    # Recordist-level distribution
    recordist_counts = (
        results_df["recordist"]
        .fillna("Unknown")
        .value_counts()
        .rename_axis("recordist")
        .reset_index(name="recording_count")
    )

    recordist_counts.to_csv(
        OUTPUT_DIR / "recordist_distribution.csv",
        index=False
    )

    # Species-level duration and quality analysis
    species_summary = (
        results_df.groupby("species", dropna=False)
        .agg(
            recording_count=("recording_id", "count"),
            mean_duration=("actual_duration_seconds", "mean"),
            mean_sample_rate=("sample_rate", "mean")
        )
        .reset_index()
    )

    species_summary.to_csv(
        OUTPUT_DIR / "species_audio_summary.csv",
        index=False
    )

    # Final summary
    summary = {
        "recordings_audited": int(len(results_df)),
        "valid": int((results_df["status"] == "valid").sum()),
        "failed": int((results_df["status"] == "failed").sum()),
        "timed_out": int((results_df["status"] == "timeout").sum()),
        "unique_sample_rates": int(
            results_df["sample_rate"].nunique()
        ),
        "unique_formats": int(
            results_df["audio_format"].nunique()
        ),
        "unique_recordists": int(
            results_df["recordist"].nunique()
        )
    }

    with (OUTPUT_DIR / "audit_summary.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nAUDIT SUMMARY")
    print("=" * 55)
    print(json.dumps(summary, indent=4))

    print("\nReports saved to:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
