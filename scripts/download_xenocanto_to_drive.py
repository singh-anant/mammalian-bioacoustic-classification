import os
import csv
import json
import time
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import requests

# Xeno-canto API configuration
API_KEY = os.getenv("XENO_CANTO_API_KEY")
API_URL = "https://xeno-canto.org/api/3/recordings"

# Google Drive destination
DRIVE_ROOT = "personaldrive:Wildlife_Bioacoustic_Research"

# Keep this folder between runs. It stores the resume log and metadata.
WORK_DIR = Path("download_progress")
WORK_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = WORK_DIR / "download_log.csv"
METADATA_FILE = WORK_DIR / "recordings_metadata.jsonl"

# Regional searches can overlap, so recording IDs are checked globally.
REGIONS = {
    "Asia": 'area:asia grp:"land mammals"',
    "Europe": 'area:europe grp:"land mammals"',
    "America": 'area:america grp:"land mammals"',
    "Africa": 'area:africa grp:"land mammals"',
    "Australia": 'area:australia grp:"land mammals"',
}

CHUNK_SIZE = 1024 * 1024
MAX_RETRIES = 3
RETRY_DELAY = 5
REQUEST_DELAY = 1

LOG_FIELDS = [
    "recording_id", "filename", "region", "species", "recordist",
    "country", "status", "attempts", "drive_path", "error"
]

session = requests.Session()


def validate_setup():
    """Check the API key and rclone before doing any work."""
    if not API_KEY:
        raise RuntimeError(
            'XENO_CANTO_API_KEY is missing. Set it in Terminal:\n'
            'export XENO_CANTO_API_KEY="YOUR_API_KEY"'
        )

    try:
        subprocess.run(
            ["rclone", "version"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError("rclone was not found. Install rclone first.") from error


def run_rclone(arguments):
    """Run rclone and raise an error if the command fails."""
    return subprocess.run(
        ["rclone"] + arguments,
        check=True,
        capture_output=True,
        text=True,
    )


def initialize_log():
    """Create the progress log on the first run."""
    if not LOG_FILE.exists():
        with LOG_FILE.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
            writer.writeheader()


def load_log():
    """Load progress saved by previous runs."""
    records = {}
    if LOG_FILE.exists():
        with LOG_FILE.open("r", newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row.get("recording_id"):
                    records[row["recording_id"]] = row
    return records


def save_log(records):
    """Save progress after every recording using an atomic file replacement."""
    temporary_file = LOG_FILE.with_suffix(".tmp")
    with temporary_file.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=LOG_FIELDS)
        writer.writeheader()
        writer.writerows(records.values())
    temporary_file.replace(LOG_FILE)


def load_metadata_ids():
    """Load existing metadata IDs once to prevent duplicate JSONL entries."""
    ids = set()
    if METADATA_FILE.exists():
        with METADATA_FILE.open("r", encoding="utf-8") as file:
            for line in file:
                try:
                    ids.add(str(json.loads(line)["id"]))
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue
    return ids


def save_metadata(recording, metadata_ids):
    """Append metadata only if this recording ID has not been saved before."""
    recording_id = str(recording["id"])
    if recording_id not in metadata_ids:
        with METADATA_FILE.open("a", encoding="utf-8") as file:
            file.write(json.dumps(recording, ensure_ascii=False) + "\n")
        metadata_ids.add(recording_id)


def create_drive_folder(folder):
    """Create a Google Drive folder if needed."""
    run_rclone(["mkdir", folder])


def scan_drive_for_recordings():
    """
    Find recordings already uploaded in any regional folder.

    This catches completed uploads even if the previous run stopped before
    updating the local CSV log.
    """
    uploaded = {}
    for region in REGIONS:
        folder = f"{DRIVE_ROOT}/{region}"
        create_drive_folder(folder)
        result = run_rclone(["lsf", folder, "--files-only"])

        for filename in result.stdout.splitlines():
            if filename.startswith("XC"):
                recording_id = Path(filename).stem[2:]
                if recording_id:
                    uploaded[recording_id] = f"{folder}/{filename}"
    return uploaded


def remove_incomplete_remote_file(remote_path):
    """Remove a possible partial upload before trying that recording again."""
    subprocess.run(
        ["rclone", "deletefile", remote_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def get_api_page(query, page):
    """Request one page of Xeno-canto results, retrying temporary failures."""
    params = {"query": query, "key": API_KEY, "page": page}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = session.get(API_URL, params=params, timeout=(30, 90))
            response.raise_for_status()
            data = response.json()
            if "error" in data:
                raise RuntimeError(str(data.get("message") or data["error"]))
            return data
        except (requests.RequestException, ValueError, RuntimeError) as error:
            print(f"API request failed ({attempt}/{MAX_RETRIES}): {error}")
            if attempt == MAX_RETRIES:
                raise
            time.sleep(RETRY_DELAY * attempt)


def get_extension(recording):
    """Determine the audio file extension from its URL or original filename."""
    extension = Path(urlparse(recording.get("file", "")).path).suffix.lower()
    if extension in {".mp3", ".wav", ".ogg", ".flac"}:
        return extension

    extension = Path(recording.get("file-name", "")).suffix.lower()
    return extension if extension in {".mp3", ".wav", ".ogg", ".flac"} else ".mp3"


def upload_audio(recording, remote_path):
    """Stream audio to rclone; the complete audio file is not saved locally."""
    audio_url = recording.get("file")
    if not audio_url:
        raise RuntimeError("Audio URL is missing.")

    if audio_url.startswith("//"):
        audio_url = "https:" + audio_url

    with session.get(audio_url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        process = subprocess.Popen(
            ["rclone", "rcat", remote_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        try:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                if chunk:
                    process.stdin.write(chunk)

            process.stdin.close()
            return_code = process.wait()
            error_text = process.stderr.read().decode("utf-8", errors="replace")

            if return_code != 0:
                raise RuntimeError(f"rclone upload failed: {error_text}")

        except Exception:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
        finally:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()


def make_log_record(recording, region, filename, remote_path):
    """Create a consistent progress-log row for a recording."""
    species = f'{recording.get("gen", "")} {recording.get("sp", "")}'.strip()
    return {
        "recording_id": str(recording["id"]),
        "filename": filename,
        "region": region,
        "species": species,
        "recordist": recording.get("rec", ""),
        "country": recording.get("cnt", ""),
        "status": "",
        "attempts": 0,
        "drive_path": remote_path,
        "error": "",
    }


def process_recording(recording, region, log_records, metadata_ids, uploaded_ids):
    """Save metadata and upload a recording only if it is not already on Drive."""
    recording_id = str(recording["id"])
    filename = f"XC{recording_id}{get_extension(recording)}"
    drive_folder = f"{DRIVE_ROOT}/{region}"
    remote_path = f"{drive_folder}/{filename}"

    save_metadata(recording, metadata_ids)

    # Skip recordings already uploaded to Drive.
    if recording_id in uploaded_ids:
        existing_path = uploaded_ids[recording_id]
        row = make_log_record(recording, region, filename, existing_path)
        row["status"] = "already_exists"
        log_records[recording_id] = row
        save_log(log_records)
        print(f"Skipping; already on Drive: XC{recording_id}")
        return

    # A previous 404 is treated as unavailable and is not retried on reruns.
    previous_row = log_records.get(recording_id, {})
    if previous_row.get("status") == "unavailable":
        row = make_log_record(recording, region, filename, remote_path)
        row["status"] = "unavailable"
        row["attempts"] = previous_row.get("attempts", 0)
        row["error"] = previous_row.get("error", "Audio URL previously returned 404")
        log_records[recording_id] = row
        save_log(log_records)
        print(f"Skipping; audio previously marked unavailable: XC{recording_id}")
        return

    row = make_log_record(recording, region, filename, remote_path)

    for attempt in range(1, MAX_RETRIES + 1):
        row["attempts"] = attempt
        try:
            print(f"\nUploading {filename} ({attempt}/{MAX_RETRIES})")
            upload_audio(recording, remote_path)

            row["status"] = "uploaded"
            row["error"] = ""
            uploaded_ids[recording_id] = remote_path
            print(f"Uploaded: {filename}")
            break

        except requests.HTTPError as error:
            status_code = error.response.status_code if error.response is not None else None

            if status_code == 404:
                row["status"] = "unavailable"
                row["error"] = str(error)
                print(f"Audio unavailable (HTTP 404); will not retry: {filename}")
                remove_incomplete_remote_file(remote_path)
                break

            row["status"] = "failed"
            row["error"] = str(error)
            print(f"HTTP error for {filename}: {error}")
            remove_incomplete_remote_file(remote_path)

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)

        except Exception as error:
            row["status"] = "failed"
            row["error"] = str(error)
            print(f"Failed: {filename} - {error}")
            remove_incomplete_remote_file(remote_path)

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY * attempt)

    log_records[recording_id] = row
    save_log(log_records)


def download_region(region, query, log_records, metadata_ids, uploaded_ids):
    """Download all pages returned by one regional search."""
    print(f"\nStarting region: {region}")
    first_page = get_api_page(query, 1)
    total_pages = int(first_page.get("numPages", 0))
    total_recordings = int(first_page.get("numRecordings", 0))

    print(f"Search results: {total_recordings}; pages: {total_pages}")

    for page in range(1, total_pages + 1):
        print(f"\n{region}: processing page {page}/{total_pages}")
        data = first_page if page == 1 else get_api_page(query, page)

        for recording in data.get("recordings", []):
            process_recording(
                recording, region, log_records, metadata_ids, uploaded_ids
            )

        print(f"Completed page {page}/{total_pages}")
        time.sleep(REQUEST_DELAY)

    print(f"Finished region: {region}")


def upload_progress_files():
    """Copy the local CSV log and metadata file to the Drive Metadata folder."""
    metadata_folder = f"{DRIVE_ROOT}/Metadata"
    create_drive_folder(metadata_folder)

    for local_file, remote_name in [
        (LOG_FILE, "download_log.csv"),
        (METADATA_FILE, "recordings_metadata.jsonl"),
    ]:
        if local_file.exists():
            run_rclone(["copyto", str(local_file), f"{metadata_folder}/{remote_name}"])
            print(f"Progress file uploaded: {remote_name}")


def main():
    """Run the searches and resume safely from recordings already on Drive."""
    validate_setup()
    initialize_log()

    log_records = load_log()
    metadata_ids = load_metadata_ids()

    print("\nXeno-canto mammal audio downloader")
    print(f"Drive destination: {DRIVE_ROOT}")

    # The Drive scan is the authoritative check for completed audio uploads.
    uploaded_ids = scan_drive_for_recordings()
    print(f"Recordings already on Drive: {len(uploaded_ids)}")

    # Display regional result counts before starting the download.
    total_results = 0
    for region, query in REGIONS.items():
        data = get_api_page(query, 1)
        count = int(data.get("numRecordings", 0))
        total_results += count
        print(f"{region}: {count} results")

    print(f"Total regional results (may contain overlaps): {total_results}")
    answer = input("\nStart or resume? Type yes to continue: ").strip().lower()

    if answer != "yes":
        print("Cancelled.")
        return

    try:
        for region, query in REGIONS.items():
            download_region(
                region, query, log_records, metadata_ids, uploaded_ids
            )
    except KeyboardInterrupt:
        print("\nStopped by user. Completed recording progress has been saved.")
    finally:
        save_log(log_records)
        try:
            upload_progress_files()
        except Exception as error:
            print(f"Could not copy progress files to Drive: {error}")
            print("Your local progress files are still saved.")

    uploaded = sum(row.get("status") == "uploaded" for row in log_records.values())
    skipped = sum(
        row.get("status") == "already_exists" for row in log_records.values()
    )
    failed = sum(row.get("status") == "failed" for row in log_records.values())
    unavailable = sum(row.get("status") == "unavailable" for row in log_records.values())

    print("\nRun summary")
    print(f"Uploaded: {uploaded}")
    print(f"Already on Drive: {skipped}")
    print(f"Unavailable audio: {unavailable}")
    print(f"Failed: {failed}")
    print("Run this script again to resume any recordings that remain incomplete.")


if __name__ == "__main__":
    main()
