"""Fold a verified tack-qwen3-lora-v1 adapter into an F32 checkpoint offline.

The base is a pinned Qwen3, Llama-family, or Gemma 4 checkpoint. All use the same adapter
format. A Gemma 4 adapter targets the text decoder only, and has no v_proj in a layer
that reads the keys and values of an earlier layer.

W_merged = W_base + (alpha / rank) * B @ A for every q_proj and v_proj weight.
The tool reads only pinned local files, rejects every nonfinite tensor value, and
writes a canonical merged manifest whose SHA-256 is deterministic for the same
inputs and arithmetic backend. It does not run the model: forward parity against
the dynamic adapter path is a separate gate.

The output directory is reserved with an exclusive mkdir and every file is
written relative to its open descriptor. Each F32 shard streams to disk one
tensor at a time. merged.json is written last; a directory without it is
incomplete. On failure the tool removes the reserved directory.
"""

import argparse
import array
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys

import gemma4_layout
import model_assets


MERGED_FORMAT = 'tack-merged-checkpoint-v1'
# Warm-start exports carry the same pinned adapter, base, and file contract.
TRAINING_FORMATS = ('tack-lora-training-v1', 'tack-lora-warmstart-training-v1')
ADAPTER_FORMAT = 'tack-qwen3-lora-v1'
ADAPTER_FILE_NAME = 'adapter.safetensors'
MANIFEST_FILE_NAME = 'merged.json'
INDEX_FILE_NAME = 'model.safetensors.index.json'
TARGETS = ('q_proj', 'v_proj')
MAX_ADAPTER_BYTES = 128_000_000
MAX_HEADER_BYTES = 16_000_000
MAX_SHARD_BYTES = 4_000_000_000
MAX_RECORD_BYTES = 1_048_576


def shard_limit(name):
    return model_assets.WEIGHTS_TOTAL_LIMIT if name == 'model.safetensors' else MAX_SHARD_BYTES
DTYPE_SIZES = {'F32': 4, 'BF16': 2, 'F16': 2}
SHA256 = re.compile(r'[0-9a-f]{64}')

require = model_assets.require
unique_object = model_assets.unique_object


def read_regular(path, limit, expected=None):
    """Read one regular file without following symlinks and check its pin.

    O_NONBLOCK keeps a FIFO from blocking the open before fstat rejects it. The
    pinned size is checked from fstat before any read, and reads stop at that size.
    """
    name = Path(path).name
    nofollow = getattr(os, 'O_NOFOLLOW', None)
    require(nofollow is not None, 'safe no-follow file access is unavailable')
    try:
        descriptor = os.open(path, os.O_RDONLY | nofollow | getattr(os, 'O_NONBLOCK', 0))
    except OSError as exception:
        raise ValueError(f'cannot safely open {name}') from exception
    try:
        info = os.fstat(descriptor)
        require(stat.S_ISREG(info.st_mode), f'{name} must be a regular file')
        require(0 < info.st_size <= limit, f'{name} size is out of bounds')
        if expected is not None:
            require(info.st_size == expected['size'], f'{name} size mismatch')
        size = info.st_size
        content = bytearray()
        while len(content) < size:
            chunk = os.read(descriptor, min(1 << 24, size - len(content)))
            if not chunk:
                break
            content.extend(chunk)
        require(len(content) == size and os.read(descriptor, 1) == b'',
                f'{name} changed while reading')
    finally:
        os.close(descriptor)
    content = bytes(content)
    if expected is not None:
        require(hashlib.sha256(content).hexdigest() == expected['sha256'],
                f'{name} checksum mismatch')
    return content


class OutputDirectory:
    """An exclusively created directory whose files are written through its descriptor.

    os.mkdir fails on any existing entry, so a concurrent directory is never replaced.
    Later path changes cannot redirect writes, because every file opens relative to
    the directory descriptor with O_EXCL and O_NOFOLLOW.
    """

    def __init__(self, output):
        output = Path(output)
        parent = output.parent
        require(parent.is_dir() and not parent.is_symlink(), 'output parent must be a directory')
        require({os.open, os.mkdir, os.rmdir, os.unlink} <= os.supports_dir_fd,
                'descriptor-relative file creation is unavailable')
        flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0) | os.O_NOFOLLOW
        self.name, self.created = output.name, []
        self.parent = os.open(parent, flags)
        try:
            os.mkdir(self.name, 0o700, dir_fd=self.parent)
        except FileExistsError as exception:
            os.close(self.parent)
            raise ValueError('output directory must not exist') from exception
        try:
            self.descriptor = os.open(self.name, flags, dir_fd=self.parent)
        except OSError as exception:
            os.close(self.parent)
            raise ValueError('cannot open the reserved output directory') from exception

    def write(self, name, chunks, role):
        """Write chunks to a new file and return its pin; no chunk is retained."""
        descriptor = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o644, dir_fd=self.descriptor)
        self.created.append(name)
        digest, size = hashlib.sha256(), 0
        try:
            for chunk in chunks:
                view = memoryview(chunk)
                while view:
                    view = view[os.write(descriptor, view):]
                digest.update(chunk)
                size += len(chunk)
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return {'role': role, 'sha256': digest.hexdigest(), 'size': size}

    def close(self):
        os.fsync(self.descriptor)
        os.close(self.descriptor)
        os.close(self.parent)

    def abort(self):
        for name in reversed(self.created):
            try:
                os.unlink(name, dir_fd=self.descriptor)
            except FileNotFoundError:
                pass
        os.close(self.descriptor)
        try:
            os.rmdir(self.name, dir_fd=self.parent)
        finally:
            os.close(self.parent)


def canonical_json(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                       allow_nan=False) + '\n').encode('ascii')


def validate_adapter_config(config):
    """Mirror of lora.validate_adapter_config; lora.py needs torch at import time."""
    require(isinstance(config, dict) and set(config) == {'format', 'rank', 'alpha', 'targets'},
            'adapter config has invalid keys')
    require(config['format'] == ADAPTER_FORMAT, 'unsupported adapter config format')
    require(type(config['rank']) is int and 1 <= config['rank'] <= 32,
            'adapter rank must be an integer in 1..32')
    alpha = config['alpha']
    require(type(alpha) is float and math.isfinite(alpha) and 0 < alpha <= 64,
            'adapter alpha must be a finite float in 0..64')
    require(config['targets'] == list(TARGETS), 'adapter targets must be exactly q_proj,v_proj')
    return {'format': ADAPTER_FORMAT, 'rank': config['rank'], 'alpha': alpha,
            'targets': list(TARGETS)}


def effective_weights_sha256(base_weights_sha256, adapter_sha256, config):
    """Same identity as lora.effective_weights_sha256 and the Rust AdapterConfig."""
    config = validate_adapter_config(config)
    for value in (base_weights_sha256, adapter_sha256):
        require(isinstance(value, str) and SHA256.fullmatch(value) is not None,
                'weight identity inputs must be lowercase SHA-256 values')
    body = (f'tack-lora-weight-set-v1\nbase\t{base_weights_sha256}\n'
            f'adapter\t{adapter_sha256}\nrank\t{config["rank"]}\n'
            f'alpha_f64_bits\t{struct.pack(">d", config["alpha"]).hex()}\n'
            f'targets\t{",".join(config["targets"])}\n')
    return hashlib.sha256(body.encode('ascii')).hexdigest()


def parse_safetensors(raw, allowed_dtypes=tuple(DTYPE_SIZES)):
    """Return {name: (dtype, shape, bytes)} after strict header and layout checks."""
    require(len(raw) >= 8, 'invalid safetensors header')
    header_size = struct.unpack('<Q', raw[:8])[0]
    require(0 < header_size <= MAX_HEADER_BYTES and header_size <= len(raw) - 8,
            'invalid safetensors header size')
    try:
        header = json.loads(raw[8:8 + header_size].decode('utf-8'), object_pairs_hook=unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exception:
        raise ValueError('invalid safetensors header JSON') from exception
    require(isinstance(header, dict), 'invalid safetensors header')
    header.pop('__metadata__', None)
    payload = memoryview(raw)[8 + header_size:]
    tensors, ranges = {}, []
    for name, entry in header.items():
        require(isinstance(name, str) and name, 'invalid safetensors tensor name')
        require(isinstance(entry, dict) and set(entry) == {'dtype', 'shape', 'data_offsets'},
                f'invalid safetensors entry: {name}')
        dtype, shape, offsets = entry['dtype'], entry['shape'], entry['data_offsets']
        require(dtype in allowed_dtypes, f'unsupported tensor dtype for {name}: {dtype}')
        require(isinstance(shape, list) and all(type(d) is int and d >= 0 for d in shape),
                f'invalid tensor shape: {name}')
        require(isinstance(offsets, list) and len(offsets) == 2
                and all(type(x) is int for x in offsets), f'invalid tensor offsets: {name}')
        start, end = offsets
        require(0 <= start <= end <= len(payload)
                and end - start == math.prod(shape) * DTYPE_SIZES[dtype],
                f'tensor byte range differs from its shape: {name}')
        tensors[name] = (dtype, shape, payload[start:end])
        ranges.append((start, end))
    ranges.sort()
    position = 0
    for start, end in ranges:
        require(start == position, 'safetensors data offsets have gaps or overlap')
        position = end
    require(position == len(payload), 'safetensors payload has trailing bytes')
    return tensors


def to_f32(dtype, data):
    """Exact widening to little-endian F32 bytes."""
    if dtype == 'F32':
        return bytes(data)
    count = len(data) // 2
    if dtype == 'BF16':
        out = bytearray(count * 4)
        out[2::4] = data[0::2]
        out[3::4] = data[1::2]
        return bytes(out)
    values = struct.unpack(f'<{count}e', data)
    return struct.pack(f'<{count}f', *values)


class PythonBackend:
    """Reference arithmetic: sequential f64 sum over rank, one f32 rounding."""

    name = 'f64-sequential-rank-sum-round-f32-v1'

    @staticmethod
    def nonfinite(data):
        values = array.array('f')
        values.frombytes(data)
        if sys.byteorder != 'little':
            values.byteswap()
        return sum(1 for value in values if not math.isfinite(value))

    @staticmethod
    def merge(weight, rows, cols, lora_a, lora_b, rank, scale):
        w = struct.unpack(f'<{rows * cols}f', weight)
        a = struct.unpack(f'<{rank * cols}f', lora_a)
        b = struct.unpack(f'<{rows * rank}f', lora_b)
        out = bytearray(rows * cols * 4)
        for i in range(rows):
            b_row = b[i * rank:(i + 1) * rank]
            for j in range(cols):
                total = 0.0
                for r in range(rank):
                    total += b_row[r] * a[r * cols + j]
                value = w[i * cols + j] + scale * total
                try:
                    struct.pack_into('<f', out, (i * cols + j) * 4, value)
                except OverflowError:
                    struct.pack_into('<f', out, (i * cols + j) * 4, math.copysign(math.inf, value))
        return bytes(out)


class NumpyBackend:
    """Fast path for real checkpoints. Its f64 matmul order may differ from the reference."""

    name = 'f64-numpy-matmul-round-f32-v1'

    def __init__(self):
        import numpy
        self.np = numpy

    def nonfinite(self, data):
        values = self.np.frombuffer(data, dtype='<f4')
        return int(values.size - self.np.count_nonzero(self.np.isfinite(values)))

    def merge(self, weight, rows, cols, lora_a, lora_b, rank, scale):
        np = self.np
        w = np.frombuffer(weight, dtype='<f4').reshape(rows, cols).astype(np.float64)
        a = np.frombuffer(lora_a, dtype='<f4').reshape(rank, cols).astype(np.float64)
        b = np.frombuffer(lora_b, dtype='<f4').reshape(rows, rank).astype(np.float64)
        with np.errstate(over='ignore', invalid='ignore'):
            merged = (w + scale * (b @ a)).astype('<f4')
        return merged.tobytes()


def default_backend():
    try:
        return NumpyBackend()
    except ImportError:
        return PythonBackend()


def safetensors_header(shapes):
    """Canonical F32 safetensors header: sorted names, contiguous offsets, space padding.

    Returns (header bytes, payload size, {name: payload byte count}).
    """
    header, sizes, offset = {}, {}, 0
    for name in sorted(shapes):
        sizes[name] = math.prod(shapes[name]) * 4
        header[name] = {'dtype': 'F32', 'shape': shapes[name],
                        'data_offsets': [offset, offset + sizes[name]]}
        offset += sizes[name]
    text = json.dumps(header, sort_keys=True, separators=(',', ':')).encode('ascii')
    text += b' ' * (-len(text) % 8)
    return struct.pack('<Q', len(text)) + text, offset, sizes


def expected_adapter_shapes(config_bytes, adapter):
    config = json.loads(config_bytes.decode('utf-8'), object_pairs_hook=unique_object)
    require(isinstance(config, dict) and isinstance(config.get('model_type'), str)
            and config['model_type'] in model_assets.MODEL_TYPES,
            'adapters require a Qwen3, Llama, or Gemma4 base config')
    if config['model_type'] == gemma4_layout.MODEL_TYPE:
        return gemma4_adapter_shapes(config, adapter)
    fields = {}
    for field, maximum in (('num_hidden_layers', 128), ('hidden_size', 16_384),
                           ('num_attention_heads', 256), ('num_key_value_heads', 256),
                           ('head_dim', 512)):
        value = config.get(field)
        if field == 'head_dim' and config['model_type'] == 'llama':
            # Llama derives head_dim; a stated value must agree.
            derived, remainder = divmod(fields['hidden_size'], fields['num_attention_heads'])
            require(remainder == 0 and value in (None, derived), 'unsupported base head_dim')
            value = derived
        require(type(value) is int and 1 <= value <= maximum, f'unsupported base {field}')
        fields[field] = value
    require(fields['num_attention_heads'] % fields['num_key_value_heads'] == 0,
            'unsupported base attention heads')
    shapes = {}
    for layer in range(fields['num_hidden_layers']):
        for projection, heads in (('q_proj', fields['num_attention_heads']),
                                  ('v_proj', fields['num_key_value_heads'])):
            output = heads * fields['head_dim']
            require(adapter['rank'] <= min(fields['hidden_size'], output),
                    'adapter rank exceeds base dimensions')
            prefix = f'model.layers.{layer}.self_attn.{projection}'
            shapes[prefix] = ([output, fields['hidden_size']],
                              [adapter['rank'], fields['hidden_size']],
                              [output, adapter['rank']])
    return shapes


def gemma4_adapter_shapes(config, adapter):
    """Gemma 4 targets: q_proj in every layer and v_proj in each layer that owns its
    values. The head size differs between sliding and global layers."""
    shape = gemma4_layout.text_shape(config)
    hidden, shapes = shape['hidden'], {}
    for prefix, output in gemma4_layout.adapter_targets(shape).items():
        require(adapter['rank'] <= min(hidden, output), 'adapter rank exceeds base dimensions')
        shapes[prefix] = ([output, hidden], [adapter['rank'], hidden], [output, adapter['rank']])
    return shapes


def read_record(export):
    raw = read_regular(export / 'training.json', MAX_RECORD_BYTES)
    record = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_object)
    require(isinstance(record, dict), 'invalid training record')
    require(record.get('format') in TRAINING_FORMATS, 'merge needs a LoRA training export')
    require(record.get('quality_accepted') is False and record.get('calibrated') is False,
            'training export must be uncalibrated and unaccepted')
    return record, hashlib.sha256(raw).hexdigest()


class ExportPlan:
    """A verified training export: every pin, shape, and adapter value is checked."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


def load_export(export, manifest_path=model_assets.MANIFEST, backend=None):
    """Verify a training export before any output exists. Base shards are read later."""
    export = Path(export)
    backend = backend or default_backend()
    require(not export.is_symlink() and export.is_dir(), 'export must be a regular directory')
    record, record_sha256 = read_record(export)
    adapter = validate_adapter_config(record.get('adapter'))
    manifest = model_assets.load_manifest(Path(manifest_path))
    require(record.get('base_model') in manifest['models'], 'unknown training base model')
    pin = manifest['models'][record['base_model']]
    require(pin['model_type'] in model_assets.MODEL_TYPES,
            'adapters require a pinned Qwen3, Llama, or Gemma4 base')
    base_weights_sha256 = model_assets.weights_sha256(pin)
    require(record.get('base_revision') == pin['revision']
            and record.get('base_weights_sha256') == base_weights_sha256,
            'training base identity mismatch')
    files = record.get('files')
    require(isinstance(files, dict) and set(files) == set(pin['files']) | {ADAPTER_FILE_NAME},
            'training export filenames differ from pinned base')
    for name, base_pin in pin['files'].items():
        require(files[name] == {'size': base_pin['size'], 'sha256': base_pin['sha256']},
                f'training export changed pinned base file: {name}')
    adapter_pin = files[ADAPTER_FILE_NAME]
    require(isinstance(adapter_pin, dict) and set(adapter_pin) == {'size', 'sha256'}
            and type(adapter_pin['size']) is int and 0 < adapter_pin['size'] <= MAX_ADAPTER_BYTES
            and isinstance(adapter_pin['sha256'], str)
            and SHA256.fullmatch(adapter_pin['sha256']) is not None, 'invalid adapter file pin')
    for path in export.iterdir():
        if path.name.endswith(('.safetensors', '.safetensors.index.json')):
            require(path.name in files, 'unverified safetensors file in export')

    config_bytes = read_regular(export / 'config.json', model_assets.METADATA_LIMIT,
                                pin['files']['config.json'])
    targets = expected_adapter_shapes(config_bytes, adapter)
    adapter_raw = read_regular(export / ADAPTER_FILE_NAME, MAX_ADAPTER_BYTES, adapter_pin)
    adapter_tensors = parse_safetensors(adapter_raw, ('F32',))
    expected_adapter = {f'{prefix}.{part}' for prefix in targets for part in ('lora_A', 'lora_B')}
    require(set(adapter_tensors) == expected_adapter, 'adapter tensor names differ from exact target set')
    for prefix, (_, a_shape, b_shape) in targets.items():
        require(adapter_tensors[f'{prefix}.lora_A'][1] == a_shape
                and adapter_tensors[f'{prefix}.lora_B'][1] == b_shape,
                f'adapter tensor shape differs: {prefix}')
    for name, (_, _, data) in adapter_tensors.items():
        require(backend.nonfinite(data) == 0, f'adapter contains nonfinite values: {name}')

    shards = model_assets.weight_files(pin)
    sharded = shards != ['model.safetensors']
    if sharded:
        model_assets.inspect_sharded_index(export, pin)
    return ExportPlan(export=export, backend=backend, record=record, record_sha256=record_sha256,
                      adapter=adapter, pin=pin, base_weights_sha256=base_weights_sha256,
                      adapter_pin=adapter_pin, config_bytes=config_bytes, targets=targets,
                      adapter_tensors=adapter_tensors, scale=adapter['alpha'] / adapter['rank'],
                      shards=shards, sharded=sharded)


def merged_tensors(plan, tensors, merged_names):
    """Yield (name, shape, F32 bytes) in sorted name order, one tensor at a time.

    Target weights get the scaled LoRA delta; every other tensor is widened exactly.
    Each merged target name is appended to merged_names.
    """
    backend, targets, adapter_tensors = plan.backend, plan.targets, plan.adapter_tensors
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        data = to_f32(dtype, data)
        prefix = name[:-len('.weight')] if name.endswith('.weight') else None
        if prefix in targets:
            require(shape == targets[prefix][0], f'base target shape differs: {name}')
            rows, cols = shape
            data = backend.merge(data, rows, cols,
                                 bytes(adapter_tensors[f'{prefix}.lora_A'][2]),
                                 bytes(adapter_tensors[f'{prefix}.lora_B'][2]),
                                 plan.adapter['rank'], plan.scale)
            merged_names.append(name)
        bad = backend.nonfinite(data)
        require(bad == 0, f'merged checkpoint has {bad} nonfinite values in {name}')
        yield name, shape, data


def merged_manifest(plan, out_files, merged_names):
    """The canonical merged.json value for the given output file pins."""
    require(sorted(merged_names) == sorted(f'{prefix}.weight' for prefix in plan.targets),
            'base checkpoint lacks an adapter target weight')
    adapter, adapter_pin = plan.adapter, plan.adapter_pin
    return {
        'format': MERGED_FORMAT,
        'base_model': plan.record['base_model'],
        'base_revision': plan.pin['revision'],
        'base_weights_sha256': plan.base_weights_sha256,
        'adapter': {'config': adapter, 'sha256': adapter_pin['sha256'],
                    'size': adapter_pin['size']},
        'source_weights_sha256': effective_weights_sha256(
            plan.base_weights_sha256, adapter_pin['sha256'], adapter),
        'training_manifest_sha256': plan.record_sha256,
        'arithmetic': plan.backend.name,
        'dtype': 'F32',
        'merged_tensors': sorted(merged_names),
        'nonfinite_values': 0,
        'files': dict(sorted(out_files.items())),
        'merged_weights_sha256': model_assets.weights_sha256({'files': out_files}),
        'forward_parity_checked': False,
        'quality_accepted': False,
    }


def merge_export(export, output, manifest_path=model_assets.MANIFEST, backend=None):
    export, output = Path(export), Path(output)
    require(not export.is_symlink() and export.is_dir(), 'export must be a regular directory')
    require(not output.exists() and not output.is_symlink(), 'output directory must not exist')
    plan = load_export(export, manifest_path, backend)
    pin = plan.pin
    produced, merged_names, out_files, payload = {}, [], {}, 0
    destination = OutputDirectory(output)
    try:
        for shard in plan.shards:
            raw = read_regular(export / shard, shard_limit(shard), pin['files'][shard])
            tensors = parse_safetensors(raw)
            for name in tensors:
                require(name not in produced, f'duplicate tensor across shards: {name}')
                produced[name] = shard
            header, size, sizes = safetensors_header(
                {name: shape for name, (_, shape, _) in tensors.items()})

            def chunks(tensors=tensors, header=header, sizes=sizes):
                yield header
                for name, _, data in merged_tensors(plan, tensors, merged_names):
                    require(len(data) == sizes[name], f'merged tensor size differs: {name}')
                    yield data

            out_files[shard] = destination.write(shard, chunks(), 'weights')
            payload += size
            del raw, tensors
        for name, base_pin in sorted(pin['files'].items()):
            if base_pin['role'] != 'metadata' or name == INDEX_FILE_NAME:
                continue
            content = read_regular(export / name, model_assets.METADATA_LIMIT, base_pin)
            out_files[name] = destination.write(name, [content], 'metadata')
        if plan.sharded:
            out_files[INDEX_FILE_NAME] = destination.write(
                INDEX_FILE_NAME, [merged_index(payload, produced)], 'metadata')
        result = merged_manifest(plan, out_files, merged_names)
        content = canonical_json(result)
        destination.write(MANIFEST_FILE_NAME, [content], 'manifest')
    except BaseException:
        destination.abort()
        raise
    destination.close()
    return result, hashlib.sha256(content).hexdigest()


def merged_index(payload, produced):
    """Canonical safetensors index bytes for a regenerated F32 sharded checkpoint."""
    return canonical_json({'metadata': {'total_size': payload},
                           'weight_map': dict(sorted(produced.items()))})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--export', required=True, type=Path, help='verified LoRA training export')
    parser.add_argument('--output', required=True, type=Path, help='new merged checkpoint directory')
    parser.add_argument('--manifest', type=Path, default=model_assets.MANIFEST)
    parser.add_argument('--reference-arithmetic', action='store_true',
                        help='use the slow pure-Python reference backend')
    args = parser.parse_args(argv)
    backend = PythonBackend() if args.reference_arithmetic else None
    result, digest = merge_export(args.export, args.output, args.manifest, backend)
    print(json.dumps({'merged_manifest_sha256': digest,
                      'merged_weights_sha256': result['merged_weights_sha256'],
                      'arithmetic': result['arithmetic'],
                      'forward_parity_checked': False}, sort_keys=True))


if __name__ == '__main__':
    main()
