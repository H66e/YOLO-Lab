"""Resumable range downloader. Sources are recorded; TLS verification stays enabled."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from pathlib import Path


def request_range(url, start, end):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={
                "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=60) as response:
                expected = f"bytes {start}-{end}/"
                if response.status != 206 or not response.headers.get("Content-Range", "").startswith(expected):
                    raise ValueError("Server did not honor the requested byte range")
                content = response.read()
            if len(content) != end - start + 1:
                raise ValueError("Incomplete download")
            return content
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 8))


def download(url, dest, size, workers=8):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    parts = dest.parent / (dest.name + ".parts")
    parts.mkdir(exist_ok=True)
    chunk = 256 * 1024
    spans = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]

    def fetch(span):
        start, end = span
        path = parts / str(start)
        if not path.exists() or path.stat().st_size != end - start + 1:
            content = request_range(url, start, end)
            path.write_bytes(content)
        return path

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fetch, spans))
    with dest.open("wb") as out:
        for start, _ in spans:
            out.write((parts / str(start)).read_bytes())
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(json.dumps({"url": url, "file": str(dest), "size": size, "sha256": digest}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("dest")
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    download(a.url, a.dest, a.size, a.workers)
