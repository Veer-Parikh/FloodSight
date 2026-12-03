"""Fetch generation-pinned objects from the public Sen1Floods11 bucket."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen


API = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"


def _matches(path, item):
    if not path.is_file() or path.stat().st_size != int(item["size"]):
        return False
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").digest() == base64.b64decode(item["md5Hash"])


def fetch(root, item):
    """Verify existing raw data or publish a verified download without overwriting it."""
    key = item["name"]
    relative = Path(key)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"invalid object path: {key}")
    if not key.startswith("v1.1/"):
        raise ValueError(f"expected a v1.1 object: {key}")
    if path.exists():
        if not _matches(path, item):
            raise ValueError(f"existing raw object differs from manifest: {key}")
        return "verified"
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{API}/{quote(key, safe='')}?alt=media&generation={int(item['generation'])}"
    temp = None
    try:
        with urlopen(url, timeout=60) as response, NamedTemporaryFile(
            dir=path.parent, delete=False
        ) as handle:
            temp = Path(handle.name)
            for block in iter(lambda: response.read(1024 * 1024), b""):
                handle.write(block)
        if not _matches(temp, item):
            raise ValueError(f"download checksum mismatch: {key}")
        try:
            path.hardlink_to(temp)
        except FileExistsError:
            if not _matches(path, item):
                raise ValueError(f"concurrent raw object differs from manifest: {key}")
            return "verified"
        return "downloaded"
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--objects", type=Path, required=True)
    args = parser.parse_args()
    items = json.loads(args.objects.read_text(encoding="utf-8"))
    with ThreadPoolExecutor(max_workers=6) as executor:
        statuses = list(executor.map(lambda item: fetch(args.raw_root.resolve(), item), items))
    print(json.dumps({"event": "acquisition.complete", "downloaded": statuses.count("downloaded"),
                      "verified": statuses.count("verified")}))


if __name__ == "__main__":
    main()
