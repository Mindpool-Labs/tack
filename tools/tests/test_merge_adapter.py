import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import merge_adapter as merge


CONFIG = (b'{"model_type":"qwen3","num_hidden_layers":1,"hidden_size":4,'
          b'"num_attention_heads":2,"num_key_value_heads":1,"head_dim":2}')
ADAPTER = {'format': 'tack-qwen3-lora-v1', 'rank': 2, 'alpha': 4.0, 'targets': ['q_proj', 'v_proj']}
# Shared with crates/tack-runtime/src/adapter.rs: the Rust identity must equal this digest.
GOLDEN_IDENTITY = 'baddfaa5a61ab60de85ce607ff00e92f38531b58ff3a480051e45ec64af40917'


def bf16(values):
    return b''.join(struct.pack('<f', value)[2:] for value in values)


def f32(values):
    return struct.pack(f'<{len(values)}f', *values)


def safetensors(entries, extra_header=None, trailing=b''):
    """entries: [(name, dtype, shape, bytes)] in payload order."""
    header, payload = {}, b''
    for name, dtype, shape, data in entries:
        header[name] = {'dtype': dtype, 'shape': shape,
                        'data_offsets': [len(payload), len(payload) + len(data)]}
        payload += data
    text = json.dumps(header).encode() if extra_header is None else extra_header
    text += b' ' * (-len(text) % 8)
    return struct.pack('<Q', len(text)) + text + payload + trailing


def pin(content, role):
    return {'sha256': hashlib.sha256(content).hexdigest(), 'size': len(content), 'role': role}


Q_WEIGHT = [0.25 * i for i in range(16)]
V_WEIGHT = [-0.5 * i for i in range(8)]
NORM = [1.0, 2.0, 3.0, 4.0]
Q_A = [0.5, 0.0, 0.25, 1.0, 0.0, 1.0, 0.5, 0.0]
Q_B = [1.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.0, 2.0]
V_A = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
V_B = [0.25, 0.0, 0.0, 0.25]


def oracle(weight, rows, cols, a, b, rank, scale):
    return [weight[i * cols + j] + scale * sum(b[i * rank + r] * a[r * cols + j] for r in range(rank))
            for i in range(rows) for j in range(cols)]


class Fixture:
    def __init__(self, root, sharded=False, q_weight=None, q_a=None):
        self.root = Path(root)
        self.export = self.root / 'export'
        self.export.mkdir()
        q_weight = Q_WEIGHT if q_weight is None else q_weight
        q_a = Q_A if q_a is None else q_a
        layer = 'model.layers.0.self_attn'
        base = [(f'{layer}.q_proj.weight', 'BF16', [4, 4], bf16(q_weight)),
                (f'{layer}.v_proj.weight', 'F32', [2, 4], f32(V_WEIGHT)),
                ('model.norm.weight', 'F16', [4], struct.pack('<4e', *NORM))]
        content = {
            'README.md': b'---\nlicense: apache-2.0\n---\n',
            'config.json': CONFIG,
            'generation_config.json': b'{}',
            'tokenizer.json': b'{"model":{"type":"BPE"}}',
            'tokenizer_config.json': b'{}',
        }
        roles = {name: 'metadata' for name in content}
        if sharded:
            content['model-00001-of-00002.safetensors'] = safetensors(base[:1])
            content['model-00002-of-00002.safetensors'] = safetensors(base[1:])
            payload = sum(len(item[3]) for item in base)
            content['model.safetensors.index.json'] = json.dumps({
                'metadata': {'total_size': payload},
                'weight_map': {base[0][0]: 'model-00001-of-00002.safetensors',
                               base[1][0]: 'model-00002-of-00002.safetensors',
                               base[2][0]: 'model-00002-of-00002.safetensors'}}).encode()
            roles.update({'model-00001-of-00002.safetensors': 'weights',
                          'model-00002-of-00002.safetensors': 'weights',
                          'model.safetensors.index.json': 'metadata'})
        else:
            content['model.safetensors'] = safetensors(base)
            roles['model.safetensors'] = 'weights'
        self.content = content
        self.model = {'repository': 'fixture/model', 'revision': 'a' * 40, 'license': 'Apache-2.0',
                      'license_evidence': 'README.md', 'model_type': 'qwen3',
                      'files': {name: pin(value, roles[name]) for name, value in content.items()}}
        self.manifest = self.root / 'models.json'
        self.manifest.write_text(json.dumps({'version': 1, 'models': {'fixture': self.model}}))
        for name, value in content.items():
            (self.export / name).write_bytes(value)
        self.write_adapter(safetensors([
            (f'{layer}.q_proj.lora_A', 'F32', [2, 4], f32(q_a)),
            (f'{layer}.q_proj.lora_B', 'F32', [4, 2], f32(Q_B)),
            (f'{layer}.v_proj.lora_A', 'F32', [2, 4], f32(V_A)),
            (f'{layer}.v_proj.lora_B', 'F32', [2, 2], f32(V_B)),
        ]))

    def write_adapter(self, raw, record_changes=None):
        (self.export / merge.ADAPTER_FILE_NAME).write_bytes(raw)
        files = {name: {'size': value['size'], 'sha256': value['sha256']}
                 for name, value in self.model['files'].items()}
        files[merge.ADAPTER_FILE_NAME] = {'size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
        import model_assets
        record = {'format': 'tack-lora-training-v1', 'adapter': dict(ADAPTER),
                  'base_model': 'fixture', 'base_revision': 'a' * 40,
                  'base_weights_sha256': model_assets.weights_sha256(self.model),
                  'calibrated': False, 'quality_accepted': False, 'files': files}
        record.update(record_changes or {})
        (self.export / 'training.json').write_text(json.dumps(record))

    def run(self, name='merged', backend=None):
        return merge.merge_export(self.export, self.root / name, self.manifest,
                                  backend or merge.PythonBackend())


def read_tensors(path):
    tensors = merge.parse_safetensors(path.read_bytes(), ('F32',))
    return {name: list(struct.unpack(f'<{len(data) // 4}f', data)) for name, (_, _, data) in tensors.items()}


class MergeAdapterTests(unittest.TestCase):
    def test_merges_exact_scaled_delta_and_widens_other_tensors(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            result, digest = fixture.run()
            output = Path(root) / 'merged'
            tensors = read_tensors(output / 'model.safetensors')
            layer = 'model.layers.0.self_attn'
            self.assertEqual(tensors[f'{layer}.q_proj.weight'], oracle(Q_WEIGHT, 4, 4, Q_A, Q_B, 2, 2.0))
            self.assertEqual(tensors[f'{layer}.v_proj.weight'], oracle(V_WEIGHT, 2, 4, V_A, V_B, 2, 2.0))
            self.assertEqual(tensors['model.norm.weight'], NORM)
            manifest_bytes = (output / merge.MANIFEST_FILE_NAME).read_bytes()
            self.assertEqual(hashlib.sha256(manifest_bytes).hexdigest(), digest)
            self.assertEqual(json.loads(manifest_bytes), result)
            self.assertEqual(result['merged_tensors'], [f'{layer}.q_proj.weight', f'{layer}.v_proj.weight'])
            self.assertEqual((result['nonfinite_values'], result['dtype']), (0, 'F32'))
            self.assertFalse(result['forward_parity_checked'])
            self.assertFalse(result['quality_accepted'])
            self.assertEqual(result['arithmetic'], merge.PythonBackend.name)
            for name, entry in result['files'].items():
                content = (output / name).read_bytes()
                self.assertEqual(entry['sha256'], hashlib.sha256(content).hexdigest())
                self.assertEqual(entry['size'], len(content))
            self.assertEqual(result['merged_weights_sha256'], result['files']['model.safetensors']['sha256'])
            self.assertEqual((output / 'tokenizer.json').read_bytes(), fixture.content['tokenizer.json'])
            self.assertNotIn('training.json', result['files'])
            self.assertNotIn(merge.ADAPTER_FILE_NAME, result['files'])

    def test_manifest_is_deterministic_and_has_no_paths(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            one = Fixture(first).run('a')
            two = Fixture(second).run('elsewhere')
            self.assertEqual(one[1], two[1])
            self.assertEqual((Path(first) / 'a' / 'merged.json').read_bytes(),
                             (Path(second) / 'elsewhere' / 'merged.json').read_bytes())
            self.assertNotIn(first, json.dumps(one[0]))

    def test_sharded_export_regenerates_index_for_f32_payload(self):
        with tempfile.TemporaryDirectory() as root:
            result, _ = Fixture(root, sharded=True).run()
            output = Path(root) / 'merged'
            index = json.loads((output / 'model.safetensors.index.json').read_bytes())
            shards = ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors']
            payload = 0
            for name in shards:
                raw = (output / name).read_bytes()
                payload += len(raw) - 8 - struct.unpack('<Q', raw[:8])[0]
            self.assertEqual(index['metadata']['total_size'], payload)
            self.assertEqual(set(index['weight_map'].values()), set(shards))
            import model_assets
            self.assertEqual(result['merged_weights_sha256'], model_assets.weights_sha256({'files': result['files']}))
            self.assertEqual(read_tensors(output / shards[0])['model.layers.0.self_attn.q_proj.weight'],
                             oracle(Q_WEIGHT, 4, 4, Q_A, Q_B, 2, 2.0))

    def test_rejects_nonfinite_base_adapter_and_overflowing_merge(self):
        cases = [
            ('base', {'q_weight': [math.inf] + Q_WEIGHT[1:]}),
            ('adapter', {'q_a': [math.nan] + Q_A[1:]}),
            ('merged', {'q_weight': [3.0e38] + Q_WEIGHT[1:], 'q_a': [1.0e38] + Q_A[1:]}),
        ]
        for label, options in cases:
            with self.subTest(label), tempfile.TemporaryDirectory() as root:
                fixture = Fixture(root, **options)
                with self.assertRaisesRegex(ValueError, 'nonfinite'):
                    fixture.run()
                self.assertEqual(sorted(path.name for path in Path(root).iterdir()), ['export', 'models.json'])

    def test_rejects_tampered_pins_identity_and_existing_output(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            (fixture.export / 'model.safetensors').write_bytes(fixture.content['model.safetensors'][:-1] + b'\0')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                fixture.run()
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            (Path(root) / 'merged').mkdir()
            with self.assertRaisesRegex(ValueError, 'must not exist'):
                fixture.run()
        for changes, message in [({'base_revision': 'b' * 40}, 'base identity'),
                                 ({'quality_accepted': True}, 'unaccepted'),
                                 ({'adapter': dict(ADAPTER, alpha=4)}, 'alpha'),
                                 ({'adapter': dict(ADAPTER, targets=['q_proj'])}, 'targets'),
                                 ({'format': 'tack-training-v1'}, 'LoRA training export')]:
            with self.subTest(message), tempfile.TemporaryDirectory() as root:
                fixture = Fixture(root)
                fixture.write_adapter((fixture.export / merge.ADAPTER_FILE_NAME).read_bytes(), changes)
                with self.assertRaisesRegex(ValueError, message):
                    fixture.run()
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            (fixture.export / 'model-extra.safetensors').write_bytes(b'x')
            with self.assertRaisesRegex(ValueError, 'unverified'):
                fixture.run()

    def test_warmstart_export_merges_identically_and_unknown_formats_fail(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            plain, _ = fixture.run('plain')
            fixture.write_adapter((fixture.export / merge.ADAPTER_FILE_NAME).read_bytes(),
                                  {'format': 'tack-lora-warmstart-training-v1'})
            warm, _ = fixture.run('warm')
            self.assertEqual(warm['files'], plain['files'])
            self.assertEqual(warm['merged_weights_sha256'], plain['merged_weights_sha256'])
            raw = (fixture.export / 'training.json').read_bytes()
            self.assertEqual(warm['training_manifest_sha256'], hashlib.sha256(raw).hexdigest())
            self.assertNotEqual(warm['training_manifest_sha256'], plain['training_manifest_sha256'])
        for changes, message in [
                ({'format': 'tack-lora-warmstart-training-v2'}, 'LoRA training export'),
                ({'format': 'TACK-LORA-TRAINING-V1'}, 'LoRA training export'),
                ({'format': None}, 'LoRA training export'),
                ({'format': 'tack-lora-warmstart-training-v1', 'calibrated': True}, 'uncalibrated'),
                ({'format': 'tack-lora-warmstart-training-v1', 'quality_accepted': 0}, 'unaccepted')]:
            with self.subTest(changes), tempfile.TemporaryDirectory() as root:
                fixture = Fixture(root)
                fixture.write_adapter((fixture.export / merge.ADAPTER_FILE_NAME).read_bytes(), changes)
                with self.assertRaisesRegex(ValueError, message):
                    fixture.run()
                self.assertEqual(sorted(path.name for path in Path(root).iterdir()), ['export', 'models.json'])

    def test_rejects_adapter_with_missing_or_misshaped_tensors(self):
        layer = 'model.layers.0.self_attn'
        full = [(f'{layer}.q_proj.lora_A', 'F32', [2, 4], f32(Q_A)),
                (f'{layer}.q_proj.lora_B', 'F32', [4, 2], f32(Q_B)),
                (f'{layer}.v_proj.lora_A', 'F32', [2, 4], f32(V_A)),
                (f'{layer}.v_proj.lora_B', 'F32', [2, 2], f32(V_B))]
        for label, entries, message in [
                ('missing', full[:3], 'exact target set'),
                ('shape', full[:3] + [(f'{layer}.v_proj.lora_B', 'F32', [4, 1], f32(V_B))], 'shape differs'),
                ('dtype', full[:3] + [(f'{layer}.v_proj.lora_B', 'BF16', [2, 2], bf16(V_B))], 'dtype')]:
            with self.subTest(label), tempfile.TemporaryDirectory() as root:
                fixture = Fixture(root)
                fixture.write_adapter(safetensors(entries))
                with self.assertRaisesRegex(ValueError, message):
                    fixture.run()

    def test_llama_base_derives_head_dim_and_other_families_fail(self):
        def shapes(**fields):
            config = {'model_type': 'llama', 'num_hidden_layers': 1, 'hidden_size': 4,
                      'num_attention_heads': 2, 'num_key_value_heads': 1}
            config.update(fields)
            return merge.expected_adapter_shapes(json.dumps(config).encode(), ADAPTER)

        # The same targets and shapes as the Qwen3 fixture, which states head_dim = 2.
        self.assertEqual(shapes(), merge.expected_adapter_shapes(CONFIG, ADAPTER))
        self.assertEqual(shapes(head_dim=2), shapes())
        self.assertEqual(shapes()['model.layers.0.self_attn.v_proj'], ([2, 4], [2, 4], [2, 2]))
        for fields, message in [({'head_dim': 4}, 'head_dim'),
                                ({'hidden_size': 5}, 'head_dim'),
                                ({'num_attention_heads': 0}, 'num_attention_heads'),
                                ({'model_type': 'gpt2'}, 'Qwen3, Llama, or Gemma4'),
                                ({'model_type': None}, 'Qwen3, Llama, or Gemma4')]:
            with self.subTest(fields), self.assertRaisesRegex(ValueError, message):
                shapes(**fields)
        with self.assertRaisesRegex(ValueError, 'head_dim'):
            merge.expected_adapter_shapes(CONFIG.replace(b',"head_dim":2', b''), ADAPTER)
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            fixture.model['model_type'] = 'gpt2'
            with mock.patch.object(merge.model_assets, 'load_manifest',
                                   return_value={'models': {'fixture': fixture.model}}):
                with self.assertRaisesRegex(ValueError, 'pinned Qwen3, Llama, or Gemma4 base'):
                    fixture.run()

    def test_safetensors_parser_rejects_duplicates_gaps_and_trailing_bytes(self):
        good = [('a', 'F32', [1], f32([1.0]))]
        self.assertEqual(list(merge.parse_safetensors(safetensors(good))), ['a'])
        duplicate = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}'
        gap = b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}'
        for raw, message in [
                (safetensors(good, extra_header=duplicate), 'duplicate'),
                (safetensors(good, extra_header=gap, trailing=b'\0' * 4), 'gaps'),
                (safetensors(good, trailing=b'\0'), 'trailing'),
                (safetensors([('a', 'F32', [2], f32([1.0]))]), 'byte range'),
                (safetensors([('a', 'I32', [1], f32([1.0]))]), 'dtype'),
                (b'\xff' * 8, 'header size')]:
            with self.subTest(message):
                with self.assertRaisesRegex(ValueError, message):
                    merge.parse_safetensors(raw)

    def test_widening_is_exact(self):
        values = [0.0, -0.0, 1.5, -2.25, 65280.0, 2.0 ** -14]
        self.assertEqual(struct.unpack('<6f', merge.to_f32('F16', struct.pack('<6e', *values))), tuple(values))
        self.assertEqual(struct.unpack('<6f', merge.to_f32('BF16', bf16(values))), tuple(values))
        self.assertEqual(merge.to_f32('F32', f32(values)), f32(values))

    def test_effective_identity_matches_shared_golden_vector(self):
        self.assertEqual(merge.effective_weights_sha256('1' * 64, '2' * 64, ADAPTER), GOLDEN_IDENTITY)
        with self.assertRaisesRegex(ValueError, 'lowercase'):
            merge.effective_weights_sha256('A' * 64, '2' * 64, ADAPTER)

    @unittest.skipUnless(hasattr(os, 'mkfifo'), 'FIFOs need a POSIX platform')
    def test_read_regular_rejects_fifos_directories_and_symlinks_without_blocking(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            fifo = root / 'pipe'
            os.mkfifo(fifo)
            # Without O_NONBLOCK this open would wait forever for a writer.
            with self.assertRaisesRegex(ValueError, 'regular file'):
                merge.read_regular(fifo, 100)
            with self.assertRaisesRegex(ValueError, 'regular file'):
                merge.read_regular(root, 100)
            target = root / 'target'
            target.write_bytes(b'data')
            (root / 'link').symlink_to(target)
            with self.assertRaisesRegex(ValueError, 'cannot safely open'):
                merge.read_regular(root / 'link', 100)

    def test_fifo_in_export_is_rejected_before_any_output_exists(self):
        if not hasattr(os, 'mkfifo'):
            self.skipTest('FIFOs need a POSIX platform')
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            (fixture.export / 'config.json').unlink()
            os.mkfifo(fixture.export / 'config.json')
            with self.assertRaisesRegex(ValueError, 'config.json must be a regular file'):
                fixture.run()
            self.assertEqual(sorted(path.name for path in Path(root).iterdir()), ['export', 'models.json'])

    def test_read_regular_checks_pinned_size_before_reading_and_bounds_reads(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'file'
            path.write_bytes(b'good')
            good = {'size': 4, 'sha256': hashlib.sha256(b'good').hexdigest()}
            self.assertEqual(merge.read_regular(path, 100, good), b'good')
            requests = []
            real_read = os.read

            def recording_read(descriptor, count):
                requests.append(count)
                return real_read(descriptor, count)

            with mock.patch.object(merge.os, 'read', side_effect=AssertionError('read')):
                with self.assertRaisesRegex(ValueError, 'size mismatch'):
                    merge.read_regular(path, 100, dict(good, size=3))
                with self.assertRaisesRegex(ValueError, 'out of bounds'):
                    merge.read_regular(path, 3)
            with mock.patch.object(merge.os, 'read', side_effect=recording_read):
                merge.read_regular(path, 100, good)
            # One bounded read of the pinned size, then one byte to prove end of file.
            self.assertEqual(requests, [4, 1])

    def test_output_reservation_never_replaces_a_concurrent_destination(self):
        for label in ('empty', 'directory', 'file'):
            with self.subTest(label), tempfile.TemporaryDirectory() as root:
                fixture = Fixture(root)
                output = Path(root) / 'merged'
                real = merge.read_record

                def racing_read_record(export):
                    # Another process creates the destination after the early check.
                    if label != 'file':
                        output.mkdir()
                    if label == 'directory':
                        (output / 'theirs').write_bytes(b'keep')
                    if label == 'file':
                        output.write_bytes(b'keep')
                    return real(export)

                with mock.patch.object(merge, 'read_record', side_effect=racing_read_record):
                    with self.assertRaisesRegex(ValueError, 'must not exist'):
                        fixture.run()
                if label == 'empty':
                    # A plain rename would have replaced this empty directory.
                    self.assertEqual(list(output.iterdir()), [])
                elif label == 'directory':
                    self.assertEqual([path.name for path in output.iterdir()], ['theirs'])
                else:
                    self.assertEqual(output.read_bytes(), b'keep')
                self.assertEqual(sorted(path.name for path in Path(root).iterdir()),
                                 ['export', 'merged', 'models.json'])

    def test_output_parent_must_not_be_a_symlink(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            real = Path(root) / 'real'
            real.mkdir()
            (Path(root) / 'alias').symlink_to(real)
            with self.assertRaisesRegex(ValueError, 'output parent'):
                fixture.run('alias/merged')
            self.assertEqual(list(real.iterdir()), [])

    def test_shards_stream_one_tensor_at_a_time(self):
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root, sharded=True)
            writes = []
            real = merge.OutputDirectory.write

            def recording_write(self, name, chunks, role):
                chunks = list(chunks) if role != 'weights' else chunks

                def observed():
                    for chunk in chunks:
                        writes.append((name, len(chunk)))
                        yield chunk

                return real(self, name, observed(), role)

            with mock.patch.object(merge.OutputDirectory, 'write', recording_write):
                result, _ = fixture.run()
            output = Path(root) / 'merged'
            for shard in ('model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'):
                raw = (output / shard).read_bytes()
                header = 8 + struct.unpack('<Q', raw[:8])[0]
                tensor_writes = [size for name, size in writes if name == shard][1:]
                tensors = merge.parse_safetensors(raw, ('F32',))
                # The header, then one write per tensor; no whole shard is ever buffered.
                self.assertEqual(sorted(tensor_writes), sorted(len(data) for _, _, data in tensors.values()))
                self.assertEqual(writes[[name for name, _ in writes].index(shard)][1], header)
                self.assertEqual(result['files'][shard]['size'], len(raw))
            self.assertEqual([name for name, _ in writes][-1], merge.MANIFEST_FILE_NAME)

    def test_numpy_backend_matches_reference_on_fixture(self):
        try:
            backend = merge.NumpyBackend()
        except ImportError:
            self.skipTest('numpy is not installed')
        with tempfile.TemporaryDirectory() as root:
            fixture = Fixture(root)
            reference, _ = fixture.run('reference')
            fast, _ = fixture.run('fast', backend)
            self.assertEqual(reference['files'], fast['files'])
            self.assertEqual(backend.nonfinite(f32([1.0, math.inf, math.nan])), 2)


if __name__ == '__main__':
    unittest.main()
