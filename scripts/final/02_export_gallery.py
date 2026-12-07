"""Copy the gallery images listed in outputs/final/gallery_selection.csv into outputs/final/gallery/.

Generated images come from outputs/milestone3/images/<set>/ (Google Drive on Colab), the COCO
photos of the same captions from data/processed/images/. All are saved as JPEG, quality 92.

    python scripts/final/02_export_gallery.py
"""
import csv
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SEL = ROOT / "outputs/final/gallery_selection.csv"
GEN = ROOT / "outputs/milestone3/images"
REAL = ROOT / "data/processed/images"
OUT = ROOT / "outputs/final/gallery"


def save(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.open(src).convert("RGB").save(dst, quality=92)


def main():
    rows = list(csv.DictReader(open(SEL)))
    missing = [GEN / r["set"] / r["file"] for r in rows if not (GEN / r["set"] / r["file"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} generated images missing, e.g. {missing[0]}")
    for r in rows:
        name = f"{int(r['idx']):04d}.jpg"
        save(GEN / r["set"] / r["file"], OUT / r["set"] / name)
        if not (OUT / "real" / name).exists():
            save(REAL / r["photo"], OUT / "real" / name)
    n = sum(1 for _ in OUT.rglob("*.jpg"))
    print(f"{len(rows)} generated images, {n} files in {OUT}")


if __name__ == "__main__":
    main()
