from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / "paris-2024-olympic-summer-games.zip"
DATA_DIR = ROOT / "data"
DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "piterfm/paris-2024-olympic-summer-games?datasetVersionNumber=27"
)


def main() -> None:
    request = urllib.request.Request(
        DOWNLOAD_URL, headers={"User-Agent": "mini-projet-seds dataset downloader"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        ARCHIVE.write_bytes(response.read())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as archive:
        root = DATA_DIR.resolve()
        for member in archive.infolist():
            destination = (DATA_DIR / member.filename).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"Unsafe path in Kaggle archive: {member.filename}")
        archive.extractall(DATA_DIR)
        print(f"Extracted {len(archive.namelist())} files into {DATA_DIR}")
        print("\n".join(archive.namelist()))


if __name__ == "__main__":
    main()
