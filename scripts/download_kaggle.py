"""Download Kaggle Credit Card Fraud dataset into data/ using Kaggle API.

Usage:
  1) Install Kaggle CLI (already in requirements.txt via 'kaggle').
  2) Put your Kaggle API credentials in ~/.kaggle/kaggle.json or set env vars:
     KAGGLE_USERNAME=your_username
     KAGGLE_KEY=your_key
  3) Run:
     python scripts/download_kaggle.py

Result:
  data/creditcard.csv
"""
import os
import subprocess
from pathlib import Path

DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "creditcard.csv"

def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CSV_PATH.exists():
        print(f"[ok] {CSV_PATH} already exists.")
        return
    # Kaggle dataset slug
    dataset = "mlg-ulb/creditcardfraud"
    print("[info] Downloading Kaggle dataset:", dataset)
    # Use Kaggle CLI to download only the CSV
    # kaggle datasets download -d mlg-ulb/creditcardfraud -f creditcard.csv -p data --force
    cmd = [
        "kaggle", "datasets", "download",
        "-d", dataset,
        "-f", "creditcard.csv",
        "-p", str(DATA_DIR),
        "--force"
    ]
    try:
        subprocess.check_call(cmd)
    except FileNotFoundError:
        print("[error] Kaggle CLI not found. Install with: pip install kaggle")
        return
    # Unzip if a zip was downloaded
    zips = list(DATA_DIR.glob("*.zip"))
    for z in zips:
        print("[info] Unzipping", z)
        import zipfile
        with zipfile.ZipFile(z, "r") as f:
            f.extractall(DATA_DIR)
        z.unlink()
    if CSV_PATH.exists():
        print(f"[done] Downloaded to {CSV_PATH}")
    else:
        print("[warn] Finished but creditcard.csv not found. Check Kaggle login and quota.")

if __name__ == "__main__":
    main()
