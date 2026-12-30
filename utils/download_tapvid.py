from __future__ import annotations
import os
import zipfile
import requests

TAPVID_DAVIS_URL = "https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip"


def download_tapvid_davis(url: str = TAPVID_DAVIS_URL, extract_to: str = "dataset/tapvid_davis") -> str:
    pkl_path = os.path.join(extract_to, "tapvid_davis.pkl")
    if os.path.exists(pkl_path):
        print(f"TAP-Vid-DAVIS già presente in {pkl_path}, salto il download.")
        return pkl_path

    os.makedirs(extract_to, exist_ok=True)
    zip_path = os.path.join(extract_to, "tapvid_davis.zip")

    print(f"Download di TAP-Vid-DAVIS da {url} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = 100.0 * downloaded / total
                        print(f"\r  Scaricati {downloaded / 1e6:.1f} / {total / 1e6:.1f} MB ({pct:.0f}%)", end="")
    print("\nEstrazione in corso...")

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_to)

    os.remove(zip_path)

    # Alcuni archivi estraggono una sottocartella: cerchiamo il .pkl
    if not os.path.exists(pkl_path):
        for root, _, files in os.walk(extract_to):
            if "tapvid_davis.pkl" in files:
                pkl_path = os.path.join(root, "tapvid_davis.pkl")
                break

    print(f"Pronto! File salvato in: {pkl_path}")
    return pkl_path


if __name__ == "__main__":
    download_tapvid_davis()