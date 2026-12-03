"""Build an offline, exact-allowlist bundle for the private ZeroGPU smoke."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

from zerogpu_smoke import COMPARISON_VERSIONS


SOURCE_FILES = {
    'app.py': 'zerogpu_smoke.py',
    'lora.py': 'lora.py',
    'train_local.py': 'train_local.py',
    'check_forward_parity.py': 'check_forward_parity.py',
    'check_development_admission.py': 'check_development_admission.py',
    'model_assets.py': 'model_assets.py',
}
GRADIO_VERSION = '6.30.0'
SPACES_VERSION = '0.51.3'
MAX_SOURCE_FILE_BYTES = 2_097_152


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _requirements():
    return ''.join(f'{name}=={version}\n' for name, version in COMPARISON_VERSIONS.items()) + \
        f'gradio=={GRADIO_VERSION}\nspaces=={SPACES_VERSION}\n'


def _readme():
    return (
        '---\n'
        'title: Tack CUDA Compatibility Smoke\n'
        'sdk: gradio\n'
        f'sdk_version: {GRADIO_VERSION}\n'
        'python_version: 3.12\n'
        'app_file: app.py\n'
        '---\n\n'
        '# Private ZeroGPU-only CUDA compatibility smoke (PyTorch 2.13.0)\n\n'
        'This app checks ZeroGPU compatibility using PyTorch 2.13.0. It uses a separate comparison runtime; '
        'Mac training remains pinned to PyTorch 2.14.1, so comparison does not match the Mac training runtime. '
        'The CPU reference training runs inside the single 30-second ZeroGPU lease, on CPU. '
        'It runs one fixed tiny Qwen3 training check and compares CUDA and CPU LoRA updates. '
        'It accepts no user data and makes no production model acceptance claim. '
        'Keep this Space private. This local bundle tool does not create or upload a Space. '
        'The Space may use included ZeroGPU quota when run; this tool does not request or price quota. '
        'The bundle includes no paid provider or billing setup.\n'
    )


def _read_source_snapshot(path):
    nofollow = getattr(os, 'O_NOFOLLOW', None)
    nonblock = getattr(os, 'O_NONBLOCK', None)
    if nofollow is None or nonblock is None:
        raise OSError('safe no-follow source open is unavailable')
    descriptor = os.open(path, os.O_RDONLY | nofollow | nonblock)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError(f'bundle source is not a regular file: {path.name}')
        if before.st_size < 0 or before.st_size > MAX_SOURCE_FILE_BYTES:
            raise ValueError(f'bundle source exceeds 2 MiB: {path.name}')
        chunks = []
        remaining = MAX_SOURCE_FILE_BYTES + 1
        while remaining:
            chunk = os.read(descriptor, min(65_536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        payload = b''.join(chunks)
        after = os.fstat(descriptor)
        if len(payload) > MAX_SOURCE_FILE_BYTES:
            raise ValueError(f'bundle source exceeds 2 MiB: {path.name}')
        if (len(payload) != before.st_size or after.st_size != before.st_size or
                after.st_mtime_ns != before.st_mtime_ns or
                after.st_ino != before.st_ino or after.st_dev != before.st_dev):
            raise ValueError(f'bundle source changed while reading: {path.name}')
        return payload
    finally:
        os.close(descriptor)


def prepare_bundle(output, *, source_dir=None):
    output = Path(output)
    source_dir = Path(source_dir) if source_dir is not None else Path(__file__).resolve().parent
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    created = []
    try:
        file_pins = {}
        for destination_name, source_name in sorted(SOURCE_FILES.items()):
            source = source_dir / source_name
            payload = _read_source_snapshot(source)
            destination = output / destination_name
            with destination.open('xb') as target:
                created.append(destination)
                target.write(payload)
            file_pins[destination_name] = {
                'size': len(payload), 'sha256': _sha256(payload)}

        generated = {
            'requirements.txt': _requirements().encode('utf-8'),
            'README.md': _readme().encode('utf-8'),
        }
        for name, payload in generated.items():
            destination = output / name
            with destination.open('xb') as target:
                created.append(destination)
                target.write(payload)
            file_pins[name] = {'size': len(payload), 'sha256': _sha256(payload)}

        manifest = {'format': 'tack-zerogpu-space-bundle-v1', 'files': file_pins}
        manifest_bytes = (json.dumps(manifest, sort_keys=True, separators=(',', ':')) + '\n').encode()
        manifest_path = output / 'bundle.json'
        with manifest_path.open('xb') as target:
            created.append(manifest_path)
            target.write(manifest_bytes)
        return {'output': str(output), 'file_count': len(file_pins),
                'bundle_sha256': _sha256(manifest_bytes)}
    except BaseException:
        for path in reversed(created):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        try:
            output.rmdir()
        except OSError:
            pass
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    result = prepare_bundle(args.output)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
