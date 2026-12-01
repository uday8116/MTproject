"""Download the RareBench patient sets (Apache-2.0) from huggingface.co into data/rarebench/.

Gives HMS, LIRICAL, MME, RAMEDIS (jsonl). PUMCH_ADM is not in the public zip.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://huggingface.co/datasets/chenxz/RareBench/resolve/main/data.zip"
out = Path(__file__).resolve().parents[1] / "data" / "rarebench"
out.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(URL, timeout=120).read())) as z:
    for name in z.namelist():
        if name.endswith(".jsonl"):
            (out / Path(name).name).write_bytes(z.read(name))
            print("saved", Path(name).name)
