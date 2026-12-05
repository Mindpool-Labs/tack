"""Fetch pinned model assets explicitly; verify local files without network access."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import urllib.request


MANIFEST = Path(__file__).with_name("models.json")
# config.json model_type values of the supported decoder families.
MODEL_TYPES = ("qwen3", "llama", "gemma4")
METADATA_LIMIT = 40_000_000
INDEX_LIMIT = 1_048_576
SHARD_LIMIT = 4_000_000_000
WEIGHTS_TOTAL_LIMIT = 20_000_000_000
REQUIRED_METADATA = {
    "README.md", "config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def load_manifest(path=MANIFEST):
    require(path.stat().st_size <= 1_048_576, "manifest exceeds 1 MiB")
    manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    validate_manifest(manifest)
    return manifest


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value) is not None


def validate_manifest(manifest):
    require(isinstance(manifest, dict) and set(manifest) == {"version", "models"}, "invalid manifest fields")
    require(type(manifest["version"]) is int and manifest["version"] == 1, "unsupported manifest version")
    models = manifest["models"]
    require(isinstance(models, dict) and 1 <= len(models) <= 16, "manifest needs 1..16 models")
    for key, model in models.items():
        require(identifier(key), "invalid model key")
        required = {"repository", "revision", "license", "license_evidence", "model_type", "files"}
        require(isinstance(model, dict) and required <= set(model) <= required | {"chat_profile", "shard_payload"},
                "invalid model fields")
        repo = model["repository"]
        require(isinstance(repo, str) and len(repo.split("/")) == 2
                and all(identifier(part) for part in repo.split("/")), "invalid model repository")
        require(isinstance(model["revision"], str) and re.fullmatch(r"[0-9a-f]{40}", model["revision"]),
                "model revision must be a full immutable commit hash")
        require(model["license"] == "Apache-2.0", "only reviewed Apache-2.0 candidates are supported")
        require(model["model_type"] in MODEL_TYPES, "unsupported model_type")
        if "chat_profile" in model:
            require(model["model_type"] == "qwen3" and model["chat_profile"] == "qwen3-instruct",
                    "unsupported chat profile")
        files = model["files"]
        require(isinstance(files, dict) and REQUIRED_METADATA <= set(files), "missing required model file pins")
        singles = "model.safetensors" in files
        index = "model.safetensors.index.json" in files
        shards = sorted(name for name in files if re.fullmatch(r"model-[0-9]{5}-of-[0-9]{5}\.safetensors", name))
        require(not any(name.endswith(".safetensors.index.json") and name != "model.safetensors.index.json" for name in files),
                "unsupported safetensors index file")
        require(not (singles and (index or shards)), "mixed single-file and sharded weights")
        if index or shards:
            require(index and not singles and 2 <= len(shards) <= 8, "invalid sharded weight layout")
            total = len(shards)
            require(shards == [f"model-{i:05d}-of-{total:05d}.safetensors" for i in range(1, total + 1)],
                    "shards must be contiguous and complete")
            require("model.safetensors.index.json" in files, "missing shard index pin")
        else:
            require(singles, "missing required model file pins")
        if "shard_payload" in model:
            payload = model["shard_payload"]
            require(index and isinstance(payload, dict) and set(payload) == {"index_total_size", "tensor_payload_size"},
                    "invalid shard payload pin")
            require(all(type(value) is int and 0 < value <= WEIGHTS_TOTAL_LIMIT for value in payload.values()),
                    "invalid shard payload size")
        allowed = REQUIRED_METADATA | {"LICENSE", "model.safetensors", "model.safetensors.index.json"} | set(shards)
        require(set(files) <= allowed, "unsupported model file")
        require(model["license_evidence"] == "README.md", "license evidence must be the pinned model card")
        for name, pin in files.items():
            require(identifier(name), "invalid model filename")
            require(isinstance(pin, dict) and set(pin) == {"sha256", "size", "role"}, "invalid file pin")
            require(isinstance(pin["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]),
                    "invalid SHA-256 pin")
            role = "weights" if name == "model.safetensors" or name in shards else "metadata"
            require(pin["role"] == role, "invalid model file role")
            limit = (
                (WEIGHTS_TOTAL_LIMIT if name == "model.safetensors" else SHARD_LIMIT)
                if role == "weights" else (
                    INDEX_LIMIT if name == "model.safetensors.index.json" else METADATA_LIMIT))
            require(type(pin["size"]) is int and 0 < pin["size"] <= limit, "invalid model file size")
        require(sum(pin["size"] for name, pin in files.items() if pin["role"] == "weights") <= WEIGHTS_TOTAL_LIMIT,
                "total model weights exceed 12 GB")


def weight_files(model):
    return sorted(name for name, pin in model["files"].items() if pin["role"] == "weights")


def reject_unpinned_safetensors(folder, model):
    if not folder.exists():
        return
    expected = set(model["files"])
    for path in folder.iterdir():
        if path.name.endswith((".safetensors", ".safetensors.index.json")):
            require(path.name in expected, "unverified safetensors file in model directory")


def weights_sha256(model):
    names = weight_files(model)
    if names == ["model.safetensors"]:
        return model["files"][names[0]]["sha256"]
    payload = "tack-weight-set-v1\n" + "".join(
        f"{name}\t{model['files'][name]['size']}\t{model['files'][name]['sha256']}\n"
        for name in sorted(names + ["model.safetensors.index.json"])
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def read_pinned_index(folder, model):
    name = "model.safetensors.index.json"
    pin = model["files"][name]
    require(type(pin["size"]) is int and 0 < pin["size"] <= INDEX_LIMIT,
            "invalid safetensors index size")
    nofollow = getattr(os, "O_NOFOLLOW", None)
    require(nofollow is not None, "safe no-follow file access is unavailable")
    try:
        descriptor = os.open(folder / name, os.O_RDONLY | nofollow)
    except OSError as exception:
        raise ValueError("cannot safely open pinned safetensors index") from exception
    try:
        info = os.fstat(descriptor)
        require(stat.S_ISREG(info.st_mode), "safetensors index must be a regular file")
        require(info.st_size == pin["size"], "safetensors index size mismatch")
        content = bytearray()
        while len(content) <= INDEX_LIMIT:
            chunk = os.read(descriptor, min(65_536, INDEX_LIMIT + 1 - len(content)))
            if not chunk:
                break
            content.extend(chunk)
        require(len(content) == pin["size"], "safetensors index size mismatch")
        require(hashlib.sha256(content).hexdigest() == pin["sha256"],
                "safetensors index checksum mismatch")
        return bytes(content)
    finally:
        os.close(descriptor)


def inspect_sharded_index(folder, model):
    raw = read_pinned_index(folder, model)
    index = json.loads(raw, object_pairs_hook=unique_object)
    require(isinstance(index, dict) and set(index) == {"metadata", "weight_map"}, "invalid safetensors index fields")
    metadata, weight_map = index["metadata"], index["weight_map"]
    require(isinstance(metadata, dict) and set(metadata) == {"total_size"}, "invalid safetensors index metadata")
    require(type(metadata["total_size"]) is int and metadata["total_size"] > 0, "invalid safetensors total_size")
    payload_pin = model.get("shard_payload")
    if payload_pin is not None:
        require(metadata["total_size"] == payload_pin["index_total_size"], "pinned index total_size mismatch")
    shards = set(weight_files(model))
    require(isinstance(weight_map, dict) and bool(weight_map), "invalid safetensors weight_map")
    require(all(isinstance(k, str) and k and isinstance(v, str) and v in shards for k, v in weight_map.items()),
            "invalid safetensors weight_map entry")
    require(set(weight_map.values()) == shards, "safetensors index does not reference every shard")
    if not all((folder / name).is_file() for name in shards):
        return
    actual = {}
    payload_size = 0
    for name in sorted(shards):
        path = folder / name
        require(not path.is_symlink(), "model file must not be a symlink")
        with path.open("rb") as stream:
            length_bytes = stream.read(8)
            require(len(length_bytes) == 8, "invalid safetensors header")
            header_size = struct.unpack("<Q", length_bytes)[0]
            require(0 < header_size <= 16_000_000, "safetensors header exceeds 16 MB")
            header_raw = stream.read(header_size)
            require(len(header_raw) == header_size, "truncated safetensors header")
        header = json.loads(header_raw, object_pairs_hook=unique_object)
        require(isinstance(header, dict), "invalid safetensors header")
        data_length = path.stat().st_size - 8 - header_size
        ranges = []
        for tensor, entry in header.items():
            if tensor == "__metadata__":
                continue
            require(isinstance(entry, dict) and isinstance(entry.get("data_offsets"), list)
                    and len(entry["data_offsets"]) == 2, "invalid safetensors tensor entry")
            start, end = entry["data_offsets"]
            require(type(start) is int and type(end) is int and 0 <= start <= end <= data_length,
                    "invalid safetensors data offsets")
            require(tensor not in actual, "duplicate tensor across safetensors shards")
            actual[tensor] = name
            payload_size += end - start
            ranges.append((start, end))
        ranges.sort()
        require(all(end == next_start for (_, end), (next_start, _) in zip(ranges, ranges[1:]))
                and (not ranges or (ranges[0][0] == 0 and ranges[-1][1] == data_length)),
                "safetensors data offsets have gaps or overlap")
    require(actual == weight_map, "safetensors index differs from shard headers")
    expected_size = payload_pin["tensor_payload_size"] if payload_pin is not None else metadata["total_size"]
    require(payload_size == expected_size, "safetensors index or pinned total_size differs from tensor payload")


def model_directory(manifest, key, root):
    validate_manifest(manifest)
    require(key in manifest["models"], "unknown model key")
    model = manifest["models"][key]
    folder = root / key / model["revision"]
    for path in (root, root / key, folder):
        require(not path.is_symlink(), "model directory must not be a symlink")
    return model, folder


def check_file(path, pin):
    require(not path.is_symlink(), "model file must not be a symlink")
    require(path.is_file(), f"missing model file: {path.name}")
    require(path.stat().st_size == pin["size"], f"model file size mismatch: {path.name}")
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1_048_576), b""):
            checksum.update(chunk)
    require(checksum.hexdigest() == pin["sha256"], f"model file checksum mismatch: {path.name}")


def verify_model(manifest, key, root, require_weights=False):
    """No network calls or model code execution. Hashes do not prove inference parity."""
    model, folder = model_directory(manifest, key, root)
    reject_unpinned_safetensors(folder, model)
    metadata = 0
    present_weights = []
    for name, pin in model["files"].items():
        path = folder / name
        if pin["role"] == "metadata":
            check_file(path, pin)
            metadata += 1
        elif path.exists() or path.is_symlink() or require_weights:
            check_file(path, pin)
            present_weights.append(name)
    pinned_weights = weight_files(model)
    weights_present = len(present_weights) == len(pinned_weights)
    if model["files"].get("model.safetensors.index.json"):
        inspect_sharded_index(folder, model)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    require(isinstance(config, dict) and config.get("model_type") == model["model_type"], "config model_type mismatch")
    shape_config = config.get("text_config") if model["model_type"] == "gemma4" else config
    require(isinstance(shape_config, dict), "invalid config text_config")
    for field in ("vocab_size", "num_hidden_layers"):
        require(type(shape_config.get(field)) is int and shape_config[field] > 0, f"invalid config {field}")
    return {
        "model": key, "revision": model["revision"], "model_type": model["model_type"],
        "metadata_files": metadata, "weights_present": weights_present,
        "inference_tested": False, "vocab_size": shape_config["vocab_size"],
        "num_hidden_layers": shape_config["num_hidden_layers"],
    }


def fetch_metadata(manifest, key, root):
    """Explicit network action; never fetch weights or overwrite existing files."""
    model, folder = model_directory(manifest, key, root)
    reject_unpinned_safetensors(folder, model)
    # Check every existing file first, including weights, before downloading anything.
    for name, pin in model["files"].items():
        path = folder / name
        if path.exists() or path.is_symlink():
            check_file(path, pin)
    folder.mkdir(parents=True, exist_ok=True)
    for name, pin in model["files"].items():
        target = folder / name
        if pin["role"] != "metadata" or target.exists():
            continue
        url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            content = response.read(pin["size"] + 1)
        require(len(content) == pin["size"], f"download size mismatch: {name}")
        require(hashlib.sha256(content).hexdigest() == pin["sha256"], f"download checksum mismatch: {name}")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=folder, prefix=".download-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(content)
            # Exclusive publication: a concurrent fetch must not overwrite the winner.
            os.link(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink()
    return verify_model(manifest, key, root)


def fetch_weights(manifest, key, root):
    """Explicit network action after metadata verification; never overwrite files."""
    summary = verify_model(manifest, key, root)
    if summary["weights_present"]:
        return summary
    model, folder = model_directory(manifest, key, root)
    for name in weight_files(model):
        target = folder / name
        if target.exists():
            check_file(target, model["files"][name])
            continue
        pin = model["files"][name]
        url = f"https://huggingface.co/{model['repository']}/resolve/{model['revision']}/{name}"
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=folder, prefix=".download-", delete=False) as stream:
                temporary = Path(stream.name)
                size = 0
                checksum = hashlib.sha256()
                with urllib.request.urlopen(url, timeout=30) as response:
                    while True:
                        chunk = response.read(min(1_048_576, pin["size"] - size + 1))
                        if not chunk:
                            break
                        size += len(chunk)
                        require(size <= pin["size"], f"download size mismatch: {name}")
                        checksum.update(chunk)
                        stream.write(chunk)
                require(size == pin["size"], f"download size mismatch: {name}")
                require(checksum.hexdigest() == pin["sha256"], f"download checksum mismatch: {name}")
            os.link(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink()
    return verify_model(manifest, key, root, require_weights=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch-metadata", "fetch-weights", "verify"))
    parser.add_argument("model")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--require-weights", action="store_true")
    args = parser.parse_args()
    if args.command != "verify" and args.require_weights:
        parser.error("--require-weights is for verify")
    manifest = load_manifest(args.manifest)
    if args.command == "fetch-metadata":
        summary = fetch_metadata(manifest, args.model, args.directory)
    elif args.command == "fetch-weights":
        summary = fetch_weights(manifest, args.model, args.directory)
    else:
        summary = verify_model(manifest, args.model, args.directory, args.require_weights)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
