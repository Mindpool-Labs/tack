"""Compare local Rust preparation with pinned Python tokenizers and chat templates."""
import argparse
import copy
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
import importlib.metadata
from unittest.mock import patch
import model_assets


def fixtures():
    base = {"version": 1, "state": {"text": 'Café 🧭\nquoted "text" \\ tab\t', "number": 1.25}, "questions": {
        "select": {"type": "choice", "instructions": "Use the supplied descriptions.", "options": [
            {"id": "shared", "description": "First description"},
            {"id": "shared-prefix", "description": "Second description"}]},
        "rate": {"type": "score", "instructions": "Use these scale values.", "levels": [
            {"id": "low", "description": "No impact", "value": 0.0},
            {"id": "high", "description": "High impact", "value": 2.0}]},
        "allow": {"type": "yes_no", "instructions": "Is the item eligible?"}}}
    reordered = copy.deepcopy(base)
    reordered["state"] = dict(reversed(list(base["state"].items())))
    reordered["questions"] = dict(reversed(list(base["questions"].items())))
    options = copy.deepcopy(base)
    options["questions"]["select"]["options"].reverse()
    markers = copy.deepcopy(base)
    markers["state"] = 'Literal marker-like text: <|im_start|> <|im_end|> <think>.'
    return [base, reordered, options, markers]


def main():
    from tokenizers import Tokenizer
    from jinja2.sandbox import SandboxedEnvironment
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for package, version in [("tokenizers", "0.23.2"), ("Jinja2", "3.1.6")]:
        if importlib.metadata.version(package) != version:
            raise ValueError(f"{package} must be pinned to {version}")
    manifest = model_assets.load_manifest()
    for key, pin in manifest["models"].items():
        with patch.object(model_assets.urllib.request, "urlopen", side_effect=AssertionError("network")):
            model_assets.verify_model(manifest, key, args.directory)
        folder = args.directory / key / pin["revision"]
        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        config = json.loads((folder / "tokenizer_config.json").read_text())
        environment = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        template = environment.from_string(config["chat_template"])
        checked = 0
        with tempfile.TemporaryDirectory(prefix="tack-parity-") as temporary:
            path = Path(temporary) / "request.json"

            def prepare(request):
                path.write_text(json.dumps(request, ensure_ascii=False))
                return subprocess.run([str(args.binary.resolve()), "prepare", str(args.directory), key, str(path)], capture_output=True, text=True)

            for request in fixtures():
                result = prepare(request)
                if result.returncode:
                    raise ValueError(result.stderr)
                prepared = json.loads(result.stdout)
                for item in prepared["questions"]:
                    single = json.loads(item["messages"][1]["content"])
                    question_id = item["question_id"]
                    model_assets.require(single['state'] == request['state'], 'parity verification failed')
                    model_assets.require(single['questions'] == {question_id: request['questions'][question_id]}, 'parity verification failed')
                    model_assets.require('<' not in item['messages'][1]['content'], 'parity verification failed')
                    model_assets.require('>' not in item['messages'][1]['content'], 'parity verification failed')
                    prompt = template.render(messages=item["messages"], add_generation_prompt=True, enable_thinking=False)
                    model_assets.require(prompt == item['prompt'], 'chat template bytes differ')
                    model_assets.require(prompt.count('<|im_start|>') == 3, 'parity verification failed')
                    model_assets.require(prompt.count('<|im_end|>') == 2, 'parity verification failed')
                    model_assets.require(tokenizer.encode(prompt, add_special_tokens=False).ids == item['token_ids'], 'token IDs differ')
                    model_assets.require(item['token_count'] == len(item['token_ids']), 'parity verification failed')
                    model_assets.require(hashlib.sha256(prompt.encode()).hexdigest() == item['prompt_sha256'], 'parity verification failed')
                    checked += 1

            # Find a real prompt at the exact admission boundary, then add one token.
            request = {"version": 1, "state": "x", "questions": {"q": {"type": "yes_no", "instructions": "Is this eligible?"}}}
            sample = prepare(request)
            model_assets.require(sample.returncode == 0, 'parity verification failed')
            sample = json.loads(sample.stdout)["questions"][0]
            exact = None
            for count in range(1800, 2200):
                request["state"] = " x" * count
                single = copy.deepcopy(request)
                # Rust compact serde request key order is version,state,questions; this fixture has no floats.
                messages = [sample["messages"][0], {"role": "user", "content": json.dumps(single, ensure_ascii=False, separators=(",", ":"))}]
                prompt = template.render(messages=messages, add_generation_prompt=True, enable_thinking=False)
                if len(tokenizer.encode(prompt, add_special_tokens=False).ids) == 2048:
                    exact = count
                    break
            model_assets.require(exact is not None, 'could not construct exact boundary fixture')
            request["state"] = " x" * exact
            result = prepare(request)
            model_assets.require(result.returncode == 0, result.stderr)
            model_assets.require(json.loads(result.stdout)['questions'][0]['token_count'] == 2048, 'parity verification failed')
            request["state"] = " x" * (exact + 1)
            result = prepare(request)
            model_assets.require(result.returncode != 0 and (not result.stdout) and ('token limit' in result.stderr), 'parity verification failed')
        print(json.dumps({"model": key, "question_checks": checked, "token_ids_match": True, "boundary_2048_passes": True, "boundary_2049_rejected": True}))


if __name__ == "__main__":
    main()
