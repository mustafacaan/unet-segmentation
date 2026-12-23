"""Download and extract both datasets.  Example: python -m src.download --data ../data"""
import argparse
import urllib.request
import zipfile
from pathlib import Path

URLS = {
    "penn": "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip",
    "liver": "https://www.kaggle.com/api/v1/datasets/download/orvile/annotated-ultrasound-liver-images-dataset",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data")
    root = Path(ap.parse_args().data)
    for name, url in URLS.items():
        folder = root / name
        if folder.exists():
            print(name, "is already there")
            continue
        folder.mkdir(parents=True)
        archive = root / f"{name}.zip"
        print("downloading", name)
        urllib.request.urlretrieve(url, archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
        archive.unlink()
        print(name, "ready:", sum(p.is_file() for p in folder.rglob("*")), "files")


if __name__ == "__main__":
    main()
