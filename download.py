"""Download the public data this project uses. Nothing from it is stored in this repo."""
import os
import urllib.request
from pathlib import Path

DATA = Path(os.environ.get("DATA_DIR", Path(__file__).parent / "data"))
FILES = {
    "agnews_train.parquet": ("https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/train-00000-of-00001.parquet", 25),
    "agnews_test.parquet": ("https://huggingface.co/datasets/fancyzhx/ag_news/resolve/main/data/test-00000-of-00001.parquet", 3),
}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for name, (url, max_mb) in FILES.items():
        target = DATA / name
        if target.exists():
            print(f"{name}: already here")
            continue
        request = urllib.request.Request(url, headers={"User-Agent": "python-download"})
        with urllib.request.urlopen(request, timeout=60) as reply:
            body = reply.read(max_mb * 1_000_000 + 1)
        if len(body) > max_mb * 1_000_000:
            raise SystemExit(f"{name} is larger than the expected {max_mb} MB, so it was not saved")
        target.write_bytes(body)
        print(f"{name}: {len(body) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
