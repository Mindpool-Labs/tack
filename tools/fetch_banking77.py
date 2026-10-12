"""Explicit network step to obtain pinned BANKING77 data. Never used during inference."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    source = json.loads(Path(__file__).with_name("sources.json").read_text())["banking77"]
    args.directory.mkdir(parents=True, exist_ok=True)
    for name, expected in source["files"].items():
        target = args.directory / name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError(f"existing source checksum mismatch: {name}")
            continue
        folder = "" if name == "LICENSE" else "banking_data/"
        url = f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{source['revision']}/{folder}{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read(2_000_001)
        if len(content) > 2_000_000 or hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"download size or checksum mismatch: {name}")
        with target.open("xb") as stream:
            stream.write(content)
    print(f"Verified {len(source['files'])} pinned source files.")


if __name__ == "__main__":
    main()
