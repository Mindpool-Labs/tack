"""Fetch pinned model assets explicitly; verify local files without network access."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import urllib.request


MANIFEST = Path(__file__).with_name("models.json")
METADATA_LIMIT = 16_000_000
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
        require(isinstance(model, dict) and set(model) == {
            "repository", "revision", "license", "license_evidence", "model_type", "files",
        }, "invalid model fields")
        repo = model["repository"]
        require(isinstance(repo, str) and len(repo.split("/")) == 2
                and all(identifier(part) for part in repo.split("/")), "invalid model repository")
        require(isinstance(model["revision"], str) and re.fullmatch(r"[0-9a-f]{40}", model["revision"]),
                "model revision must be a full immutable commit hash")
        require(model["license"] == "Apache-2.0", "only reviewed Apache-2.0 candidates are supported")
        require(model["model_type"] in ("qwen3", "llama"), "unsupported model_type")
        files = model["files"]
        require(isinstance(files, dict) and REQUIRED_METADATA | {"model.safetensors"} <= set(files),
                "missing required model file pins")
        require(set(files) <= REQUIRED_METADATA | {"LICENSE", "model.safetensors"}, "unsupported model file")
        require(model["license_evidence"] == "README.md", "license evidence must be the pinned model card")
        for name, pin in files.items():
            require(identifier(name), "invalid model filename")
            require(isinstance(pin, dict) and set(pin) == {"sha256", "size", "role"}, "invalid file pin")
            require(isinstance(pin["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]),
                    "invalid SHA-256 pin")
            role = "weights" if name == "model.safetensors" else "metadata"
            require(pin["role"] == role, "invalid model file role")
            limit = 2_000_000_000 if role == "weights" else METADATA_LIMIT
            require(type(pin["size"]) is int and 0 < pin["size"] <= limit, "invalid model file size")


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
    metadata = 0
    weights_present = False
    for name, pin in model["files"].items():
        path = folder / name
        if pin["role"] == "metadata":
            check_file(path, pin)
            metadata += 1
        elif path.exists() or path.is_symlink() or require_weights:
            check_file(path, pin)
            weights_present = True
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    require(isinstance(config, dict) and config.get("model_type") == model["model_type"], "config model_type mismatch")
    for field in ("vocab_size", "num_hidden_layers"):
        require(type(config.get(field)) is int and config[field] > 0, f"invalid config {field}")
    return {
        "model": key, "revision": model["revision"], "model_type": model["model_type"],
        "metadata_files": metadata, "weights_present": weights_present,
        "inference_tested": False, "vocab_size": config["vocab_size"],
        "num_hidden_layers": config["num_hidden_layers"],
    }


def fetch_metadata(manifest, key, root):
    """Explicit network action; never fetch weights or overwrite existing files."""
    model, folder = model_directory(manifest, key, root)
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
    name = "model.safetensors"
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
                    require(size <= pin["size"], "download size mismatch: model.safetensors")
                    checksum.update(chunk)
                    stream.write(chunk)
            require(size == pin["size"], "download size mismatch: model.safetensors")
            require(checksum.hexdigest() == pin["sha256"], "download checksum mismatch: model.safetensors")
        os.link(temporary, folder / name)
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
