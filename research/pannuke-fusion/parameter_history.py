"""Verify the complete archived parameter runs, optionally restoring byte-identical files."""
import argparse
import hashlib
import json
import re
import tarfile

from prepare import EVIDENCE, ROOT, file_hash


def verify(restore=False):
    directory = EVIDENCE / "parameter-history"
    manifest = json.loads((directory / "manifest.json").read_text())
    archive = directory / "experiments.tar.gz"
    assert file_hash(archive) == manifest["archive_sha256"]
    rows = manifest["runs"]
    assert len(rows) == manifest["records"] == len({r["id"] for r in rows})
    destination = ROOT / "runs/candidate-evaluation/experiments"
    with tarfile.open(archive) as stream:
        expected = {r["id"] + ".json" for r in rows}
        assert len(stream.getmembers()) == len(expected) and set(stream.getnames()) == expected
        for row in rows:
            assert re.fullmatch(r"[a-f0-9]{16}", row["id"])
            name = row["id"] + ".json"
            member = stream.getmember(name)
            assert member.isfile()
            payload = stream.extractfile(member).read()
            assert hashlib.sha256(payload).hexdigest() == row["sha256"]
            record = json.loads(payload)
            assert all(record[k] == row[k] for k in ("id", "parameters", "summary"))
            assert len(record["tiles"]) == 274
            if restore:
                destination.mkdir(parents=True, exist_ok=True)
                path = destination / name
                if path.exists():
                    assert path.read_bytes() == payload, f"Refusing to overwrite a different local record: {name}"
                else:
                    path.write_bytes(payload)
    print(f"Verified {len(rows)} complete archived records" + (" and restored missing local files" if restore else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true")
    verify(parser.parse_args().restore)
