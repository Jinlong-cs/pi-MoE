import json
import os
from pathlib import Path
import urllib.parse
import urllib.request

import tqdm


CACHE_ROOT = Path(os.environ.get("OPENPI_DATA_HOME", "~/.cache/openpi")).expanduser().resolve()


def _download_url(url: str, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 0:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".partial")
    with urllib.request.urlopen(url, timeout=60) as response, tmp_path.open("wb") as stream:
        total = int(response.headers.get("content-length", 0))
        with tqdm.tqdm(total=total, unit="B", unit_scale=True, desc=str(output_path.name)) as pbar:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk)
                pbar.update(len(chunk))
    tmp_path.replace(output_path)


def _list_gcs_objects(bucket: str, prefix: str) -> list[dict]:
    objects = []
    token = None
    while True:
        query = {"prefix": prefix, "maxResults": "1000"}
        if token is not None:
            query["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = json.load(response)
        objects.extend(data.get("items", []))
        token = data.get("nextPageToken")
        if token is None:
            return objects


def cache_object(bucket: str, object_name: str) -> None:
    output_path = CACHE_ROOT / bucket / object_name
    url = f"https://storage.googleapis.com/{bucket}/{urllib.parse.quote(object_name)}"
    _download_url(url, output_path)


def cache_prefix(bucket: str, prefix: str) -> None:
    objects = _list_gcs_objects(bucket, prefix)
    total_gb = sum(int(item.get("size", 0)) for item in objects) / 1.0e9
    print(f"Caching gs://{bucket}/{prefix}: {len(objects)} objects, {total_gb:.2f} GB")
    for item in objects:
        cache_object(bucket, item["name"])


def main() -> None:
    cache_object("big_vision", "paligemma_tokenizer.model")
    cache_prefix("openpi-assets", "checkpoints/pi05_base/params/")


if __name__ == "__main__":
    main()
