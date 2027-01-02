import requests
import gzip
import os
import sys
import time
import argparse
import json
import random

from tqdm import tqdm

# Import the repo-wide constant for the master metadata sidecar. This script lives in
# Game_MMLV/, so the repo root (which holds the util package) isn't on sys.path by default.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import util.common_settings as common_settings

MMLV_MIN_ID = 200000
# An estimate of the newest level id on the server. Erring high only costs a few skipped
# requests (an id with no level returns 404), while erring low leaves the newest levels out of
# reach of --random_ids.
MMLV_MAX_ID = 598000

parser = argparse.ArgumentParser()
parser.add_argument("--target", type=int, default=100, help="Number of valid levels to download")
parser.add_argument("--start_id", type=int, default=MMLV_MIN_ID, help="The level ID of the starting point of the bulk download (higher = more recent). Ignored with --random_ids")
parser.add_argument("--force", action="store_true", help="Re-download and overwrite levels that already exist locally instead of skipping them")
parser.add_argument("--show_downloads", action="store_true", help="Print the original per-level status lines (Downloaded/Already exists/No level found/etc.) instead of the default tqdm progress bar")
parser.add_argument("--random_ids", action="store_true", help="Pick level ids at random from the valid range instead of sequentially, never trying the same id twice")
args = parser.parse_args()


def status(msg):
    """Emit a routine per-attempt status line: shown only with --show_downloads, otherwise the
    progress bar conveys progress. Routed through tqdm.write so it never clobbers an active bar."""
    if args.show_downloads:
        tqdm.write(msg)

TARGET_DOWNLOADS = args.target


SAVE_DIR = os.path.expandvars(
    r"%LOCALAPPDATA%\MegaMaker\Levels"
)
os.makedirs(SAVE_DIR, exist_ok=True)


LOG_FILE = os.path.join(SAVE_DIR, "download_log.txt")
PROGRESS_FILE = os.path.join(SAVE_DIR, "bulk_mmlv_download_progress.jsonl")

# Machine-readable sidecar of the same metadata, keyed by level ID as a string. This is the
# single master file the training-data pipeline reads (create_megaman_json_data.py), so the
# level's name/author/downloads/likes/dislikes can be attached to every generated sample
# without re-hitting the API. It lives at a constant, global path in the repo (not next to
# the downloaded .mmlv files) so there is exactly one copy. Kept in sync with the log below.
METADATA_FILE = common_settings.MEGAMAN_METADATA_PATH
os.makedirs(os.path.dirname(METADATA_FILE), exist_ok=True)

# IMPORTANT: NEVER overwrite existing log
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", encoding="utf-8") as f:
        f.write("Mega Man Successfully Downloaded Levels\n")
        f.write("=" * 60 + "\n\n")

# Load any existing metadata so repeat runs accumulate instead of clobbering.
if os.path.exists(METADATA_FILE):
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)
else:
    metadata = {}

tried = set()


def next_id(current):
    """The next level id to try: the one after `current`, or with --random_ids an untried id
    drawn from the valid range. Returns None once every id in that range has been tried, so a
    --target larger than the range holds can't loop forever."""
    if not args.random_ids:
        return current + 1
    if len(tried) >= MMLV_MAX_ID - MMLV_MIN_ID + 1:
        return None
    while True:
        candidate = random.randint(MMLV_MIN_ID, MMLV_MAX_ID)
        if candidate not in tried:
            tried.add(candidate)
            return candidate


def fetch(level_id, filename):
    """Download one level if it passes the quality filters, logging it and adding it to the
    metadata sidecar. Returns "downloaded", "rejected" (exists but filtered out) or "failed"."""
    info_url = f"https://api.megamanmaker.com/level/{level_id}"
    info_response = requests.get(info_url, timeout=10)

    if info_response.status_code != 200:
        status(f"No level found: {level_id}")
        return "failed"

    info = info_response.json()

    name = info.get("name", "")
    author = info.get("authorName", "")
    downloads = info.get("downloads", 0)
    likes = info.get("likes", 0)
    dislikes = info.get("dislikes", 0)

    if downloads < 5:
        status(f"Not enough downloads: {level_id}")
        return "rejected"

    if likes < dislikes:
        status(f"bad rating: {level_id}")
        return "rejected"

    meta_url = f"https://api.megamanmaker.com/level/download/{level_id}"
    response = requests.get(meta_url, timeout=10)

    if response.status_code != 200:
        status(f"download API failed: {level_id}")
        return "failed"

    meta = response.json()

    if "location" not in meta:
        status(f"Not valid ID: {level_id}")
        return "failed"

    compressed = requests.get(meta["location"], timeout=10).content
    level_data = gzip.decompress(compressed).decode()

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"Level ID: {level_id}\n")
        f.write(f"Name: {name}\n")
        f.write(f"Author: {author}\n")
        f.write(f"Downloads: {downloads}\n")
        f.write(f"Likes: {likes}\n")
        f.write(f"Dislikes: {dislikes}\n")
        f.write("Status: downloaded\n")
        f.write("-" * 60 + "\n\n")

    # Mirror the same fields into the machine-readable sidecar (keyed by str id so it
    # matches the .mmlv/.txt filename stem the pipeline uses as the lookup key), and
    # rewrite it now so an interrupted run keeps everything downloaded so far.
    metadata[str(level_id)] = {
        "name": name,
        "author": author,
        "downloads": downloads,
        "likes": likes,
        "dislikes": dislikes,
    }
    with open(METADATA_FILE + ".tmp", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    os.replace(METADATA_FILE + ".tmp", METADATA_FILE)
    with open(filename + ".tmp", "w", encoding="utf-8") as f:
        f.write(level_data)
    os.replace(filename + ".tmp", filename)
    return "downloaded"


downloaded = 0
failed = 0
pending = None
last_id = None
options = {
    "target": args.target,
    "start_id": args.start_id,
    "random_ids": args.random_ids,
    "force": args.force,
}

if os.path.exists(PROGRESS_FILE):
    while True:
        choice = input("An unfinished bulk download was found. Resume it? [y/n] ").strip().lower()
        if choice in ("y", "yes", "n", "no"):
            break
        print("Please enter y or n.")
    if choice in ("n", "no"):
        os.remove(PROGRESS_FILE)
    else:
        # A crash can leave a partial final JSON line. Discard only that unfinished record.
        with open(PROGRESS_FILE, "rb+") as f:
            data = f.read()
            end = data.rfind(b"\n") + 1
            f.truncate(end)
        records = [json.loads(line) for line in data[:end].splitlines()]
        if not records or records[0] != {"options": options}:
            sys.exit("Checkpoint options do not match this command. Run the original command or start fresh.")
        for record in records[1:]:
            if "start" in record:
                pending = record
                tried.add(record["start"])
            else:
                downloaded += record["downloaded"]
                failed += record["failed"]
                last_id = pending["start"]
                pending = None
        print(f"Resuming: {downloaded}/{TARGET_DOWNLOADS} levels already completed; {failed} failed.")


def save_progress(record):
    with open(PROGRESS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


if not os.path.exists(PROGRESS_FILE):
    save_progress({"options": options})

level_id = (pending["start"] if pending else
            next_id(last_id) if args.random_ids or last_id is not None else args.start_id)

# Progress toward the target number of valid downloads. The loop scans many level IDs that get
# skipped (missing, low downloads, bad rating), so the bar tracks successful downloads, not
# iterations; set_postfix surfaces the id currently being scanned and the failure count so the
# bar still shows life during long stretches with no new download. --show_downloads disables
# the bar and restores the original per-level status prints.
pbar = tqdm(total=TARGET_DOWNLOADS, initial=downloaded, desc="Downloading levels", unit="level", disable=args.show_downloads)

while downloaded < TARGET_DOWNLOADS and level_id is not None:

    pbar.set_postfix(scanning=level_id, failed=failed)

    filename = os.path.join(SAVE_DIR, f"{level_id}.mmlv")

    if pending is None:
        pending = {"start": level_id, "already_downloaded": os.path.exists(filename)}
        save_progress(pending)
    already_downloaded = pending["already_downloaded"]
    recovered_download = not already_downloaded and os.path.exists(filename)
    if (already_downloaded and not args.force) or recovered_download:
        status(f"Already exists: {level_id}")
        result = "existing"
    else:
        try:
            result = fetch(level_id, filename)
        except Exception as e:
            tqdm.write(f"[ERROR] {level_id} → {e}")
            result = "failed"

    counted = already_downloaded or result in ("downloaded", "existing")
    save_progress({"downloaded": int(counted), "failed": int(result == "failed")})
    downloaded += int(counted)
    failed += int(result == "failed")
    if counted:
        pbar.update(1)
        label = "Updated" if already_downloaded and result == "downloaded" else (
            "Downloaded" if result == "downloaded" else "Progress")
        status(f"{label}: {level_id} ({downloaded}/{TARGET_DOWNLOADS})")
    pending = None

    # Every id that reached the API waits before the next one, rejected or not, so a run of
    # missing or filtered-out ids doesn't fire requests back to back.
    if result != "existing":
        time.sleep(0.5)
    if downloaded < TARGET_DOWNLOADS:
        level_id = next_id(level_id)

pbar.close()

if downloaded >= TARGET_DOWNLOADS:
    os.remove(PROGRESS_FILE)
elif level_id is None:
    print(f"\nEvery level id from {MMLV_MIN_ID} to {MMLV_MAX_ID} has been tried.")
print("\nFinished" if downloaded >= TARGET_DOWNLOADS else "\nIncomplete")
print("Downloaded:", downloaded)
print("Failed:", failed)