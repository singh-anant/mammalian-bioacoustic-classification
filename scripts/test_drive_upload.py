
import os
import requests
import subprocess

API_KEY = os.environ.get("XENO_CANTO_API_KEY")

if not API_KEY:
    raise RuntimeError("Xeno-canto API key not configured")

# Search for one mammal recording
url = "https://xeno-canto.org/api/3/recordings"

params = {
    "query": 'grp:"land mammals"',
    "key": API_KEY,
    "page": 1
}

response = requests.get(url, params=params, timeout=30)
response.raise_for_status()

data = response.json()

if not data.get("recordings"):
    raise RuntimeError("No recordings found")

recording = data["recordings"][0]

recording_id = recording["id"]
audio_url = recording["file"]

if audio_url.startswith("//"):
    audio_url = "https:" + audio_url

filename = f"XC{recording_id}.mp3"

drive_path = (
    f"personaldrive:Wildlife_Bioacoustic_Research/"
    f"Asia/{filename}"
)

print("Recording:", filename)
print("Uploading directly to Google Drive...")

audio = requests.get(audio_url, stream=True, timeout=60)
audio.raise_for_status()

process = subprocess.Popen(
    ["rclone", "rcat", drive_path],
    stdin=subprocess.PIPE
)

try:
    for chunk in audio.iter_content(chunk_size=1024 * 1024):
        if chunk:
            process.stdin.write(chunk)

    process.stdin.close()

    if process.wait() != 0:
        raise RuntimeError("Upload failed")

except Exception:
    process.kill()
    process.wait()
    raise

finally:
    audio.close()

print("Upload completed!")
