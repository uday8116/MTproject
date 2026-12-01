"""Step 1: download the three public data files into data/.

Run:  python scripts/download_data.py

Files downloaded
  data/hp.obo                 the HPO tree (terms + parent links)
  data/phenotype.hpoa         disease -> HPO term annotations
  data/phenopackets/          real published patient cases (Phenopacket-store)
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
HPO_RELEASE = "https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/"
PPKT_ZIP = ("https://github.com/monarch-initiative/phenopacket-store/"
            "releases/latest/download/all_phenopackets.zip")


def fetch(url: str) -> bytes:
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    for name in ("hp.obo", "phenotype.hpoa"):
        target = DATA / name
        if target.exists():
            print(f"{target} already exists, skipping")
            continue
        target.write_bytes(fetch(HPO_RELEASE + name))
        print(f"  saved {target} ({target.stat().st_size / 1e6:.1f} MB)")

    pp_dir = DATA / "phenopackets"
    if pp_dir.exists() and any(pp_dir.rglob("*.json")):
        print(f"{pp_dir} already has files, skipping")
    else:
        z = zipfile.ZipFile(io.BytesIO(fetch(PPKT_ZIP)))
        z.extractall(pp_dir)
        n = len(list(pp_dir.rglob("*.json")))
        print(f"  extracted {n} phenopacket files into {pp_dir}")
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
