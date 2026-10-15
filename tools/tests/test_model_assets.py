import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model_assets as assets


class ModelAssetTests(unittest.TestCase):
    def fixture(self, root):
        content = {
            "config.json": b'{"model_type":"llama","vocab_size":3,"num_hidden_layers":2}',
            "tokenizer.json": b'{"model":{"type":"BPE"}}',
            "tokenizer_config.json": b'{"chat_template":"fixture"}',
            "generation_config.json": b'{}',
            "README.md": b'---\nlicense: apache-2.0\n---\nModel card',
            "model.safetensors": b'fixture-weights',
        }
        model = {
            "repository": "fixture/model", "revision": "a" * 40,
            "license": "Apache-2.0", "license_evidence": "README.md", "model_type": "llama",
            "files": {name: {"sha256": hashlib.sha256(value).hexdigest(), "size": len(value),
                              "role": "weights" if name == "model.safetensors" else "metadata"}
                      for name, value in content.items()},
        }
        manifest = {"version": 1, "models": {"fixture": model}}
        folder = root / "fixture" / model["revision"]
        folder.mkdir(parents=True)
        for name, value in content.items():
            if name != "model.safetensors":
                (folder / name).write_bytes(value)
        return manifest, folder, content

    def sharded_fixture(self, root):
        manifest, folder, content = self.fixture(root)
        model = manifest["models"]["fixture"]
        model["model_type"] = "qwen3"
        config = b'{"model_type":"qwen3","vocab_size":3,"num_hidden_layers":2}'
        (folder / "config.json").write_bytes(config)
        model["files"]["config.json"].update(size=len(config), sha256=hashlib.sha256(config).hexdigest())
        model["files"].pop("model.safetensors")
        names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        tensor_names = ["layer.a", "layer.b"]
        shards = {}
        for filename, tensor in zip(names, tensor_names):
            header = json.dumps({tensor: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}},
                                separators=(",", ":")).encode()
            shards[filename] = len(header).to_bytes(8, "little") + header + b"data"
            (folder / filename).write_bytes(shards[filename])
            model["files"][filename] = {"sha256": hashlib.sha256(shards[filename]).hexdigest(),
                                         "size": len(shards[filename]), "role": "weights"}
        index = json.dumps({"metadata": {"total_size": 8},
                            "weight_map": dict(zip(tensor_names, names))}, separators=(",", ":")).encode()
        (folder / "model.safetensors.index.json").write_bytes(index)
        model["files"]["model.safetensors.index.json"] = {
            "sha256": hashlib.sha256(index).hexdigest(), "size": len(index), "role": "metadata"}
        del content["model.safetensors"]
        return manifest, folder, shards

    def test_verification_is_offline_and_does_not_claim_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, _, _ = self.fixture(Path(directory))
            with patch.object(assets.urllib.request, "urlopen", side_effect=AssertionError("network")):
                summary = assets.verify_model(manifest, "fixture", Path(directory))
            self.assertEqual(summary["metadata_files"], 5)
            self.assertFalse(summary["weights_present"])
            self.assertFalse(summary["inference_tested"])
            with self.assertRaisesRegex(ValueError, "missing"):
                assets.verify_model(manifest, "fixture", Path(directory), require_weights=True)

    def test_rejects_corruption_missing_metadata_and_wrong_architecture(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, folder, content = self.fixture(Path(directory))
            (folder / "tokenizer.json").write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, "size|checksum"):
                assets.verify_model(manifest, "fixture", Path(directory))
            (folder / "tokenizer.json").write_bytes(content["tokenizer.json"])
            (folder / "tokenizer.json").unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                assets.verify_model(manifest, "fixture", Path(directory))
            (folder / "tokenizer.json").write_bytes(content["tokenizer.json"])
            manifest["models"]["fixture"]["model_type"] = "qwen3"
            with self.assertRaisesRegex(ValueError, "model_type"):
                assets.verify_model(manifest, "fixture", Path(directory))

    def test_fetch_downloads_only_missing_metadata_at_pinned_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, content = self.fixture(root)
            (folder / "tokenizer.json").unlink()
            with patch.object(assets.urllib.request, "urlopen", return_value=io.BytesIO(content["tokenizer.json"])) as fetch:
                summary = assets.fetch_metadata(manifest, "fixture", root)
            self.assertFalse(summary["weights_present"])
            self.assertEqual(fetch.call_count, 1)
            self.assertIn("/resolve/" + "a" * 40 + "/tokenizer.json", fetch.call_args.args[0])
            self.assertFalse((folder / "model.safetensors").exists())
            with patch.object(assets.urllib.request, "urlopen", side_effect=AssertionError("network")):
                assets.fetch_metadata(manifest, "fixture", root)

    def test_bad_download_is_not_published_and_existing_corruption_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, _ = self.fixture(root)
            target = folder / "tokenizer.json"
            target.unlink()
            with patch.object(assets.urllib.request, "urlopen", return_value=io.BytesIO(b'bad')):
                with self.assertRaisesRegex(ValueError, "size|checksum"):
                    assets.fetch_metadata(manifest, "fixture", root)
            self.assertFalse(target.exists())
            target.write_bytes(b'preserve-this')
            with patch.object(assets.urllib.request, "urlopen", side_effect=AssertionError("network")):
                with self.assertRaisesRegex(ValueError, "size|checksum"):
                    assets.fetch_metadata(manifest, "fixture", root)
            self.assertEqual(target.read_bytes(), b'preserve-this')

    def test_manifest_rejects_mutable_revisions_paths_duplicates_and_weight_role(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, _, _ = self.fixture(root)
            for field, value in [("revision", "main"), ("repository", "../other"), ("license_evidence", "missing")]:
                bad = copy.deepcopy(manifest)
                bad["models"]["fixture"][field] = value
                with self.assertRaises(ValueError):
                    assets.validate_manifest(bad)
            bad = copy.deepcopy(manifest)
            bad["models"]["fixture"]["files"]["../outside"] = bad["models"]["fixture"]["files"].pop("README.md")
            with self.assertRaises(ValueError):
                assets.validate_manifest(bad)
            bad = copy.deepcopy(manifest)
            bad["models"]["fixture"]["files"]["model.safetensors"]["role"] = "metadata"
            with self.assertRaises(ValueError):
                assets.validate_manifest(bad)
            path = root / "manifest.json"
            path.write_text('{"version":1,"version":1,"models":{}}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                assets.load_manifest(path)

    def test_publication_collision_preserves_winner_and_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, content = self.fixture(root)
            target = folder / "tokenizer.json"
            target.unlink()

            def another_fetch_wins(source, destination):
                self.assertEqual(Path(source).read_bytes(), content["tokenizer.json"])
                Path(destination).write_bytes(b"winner-content")
                raise FileExistsError("destination already exists")

            with patch.object(assets.urllib.request, "urlopen", return_value=io.BytesIO(content["tokenizer.json"])), \
                    patch.object(assets.os, "link", side_effect=another_fetch_wins):
                with self.assertRaises(FileExistsError):
                    assets.fetch_metadata(manifest, "fixture", root)
            self.assertEqual(target.read_bytes(), b"winner-content")
            self.assertEqual(list(folder.glob(".download-*")), [])

    def test_symlink_assets_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, content = self.fixture(root)
            target = folder / "tokenizer.json"
            target.unlink()
            outside = root / "outside"
            outside.write_bytes(content["tokenizer.json"])
            target.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                assets.verify_model(manifest, "fixture", root)

    def test_fetch_weights_is_explicit_streamed_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, content = self.fixture(root)
            with patch.object(assets.urllib.request, "urlopen", return_value=io.BytesIO(content["model.safetensors"])) as fetch:
                summary = assets.fetch_weights(manifest, "fixture", root)
            self.assertTrue(summary["weights_present"])
            self.assertEqual(fetch.call_count, 1)
            self.assertIn("/resolve/" + "a" * 40 + "/model.safetensors", fetch.call_args.args[0])
            with patch.object(assets.urllib.request, "urlopen", side_effect=AssertionError("network")):
                assets.fetch_weights(manifest, "fixture", root)
            self.assertEqual((folder / "model.safetensors").read_bytes(), content["model.safetensors"])

    def test_weight_download_failures_leave_no_partial_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, content = self.fixture(root)
            for value in (b"bad", b"x" * len(content["model.safetensors"]), content["model.safetensors"] + b"x"):
                with patch.object(assets.urllib.request, "urlopen", return_value=io.BytesIO(value)):
                    with self.assertRaisesRegex(ValueError, "size|checksum"):
                        assets.fetch_weights(manifest, "fixture", root)
                self.assertFalse((folder / "model.safetensors").exists())
                self.assertEqual(list(folder.glob(".download-*")), [])

    def test_weight_fetch_checks_metadata_before_network_and_preserves_collision(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, content = self.fixture(root)
            metadata = folder / "config.json"
            metadata.write_bytes(b"corrupt")
            with patch.object(assets.urllib.request, "urlopen", side_effect=AssertionError("network")):
                with self.assertRaisesRegex(ValueError, "size|checksum"):
                    assets.fetch_weights(manifest, "fixture", root)
            metadata.write_bytes(content["config.json"])

            def collision(source, destination):
                Path(destination).write_bytes(b"preserve-winner")
                raise FileExistsError("destination exists")

            with patch.object(assets.urllib.request, "urlopen", return_value=io.BytesIO(content["model.safetensors"])), \
                    patch.object(assets.os, "link", side_effect=collision):
                with self.assertRaises(FileExistsError):
                    assets.fetch_weights(manifest, "fixture", root)
            self.assertEqual((folder / "model.safetensors").read_bytes(), b"preserve-winner")
            self.assertEqual(list(folder.glob(".download-*")), [])

    def test_weight_stream_reads_are_bounded(self):
        class BoundedStream(io.BytesIO):
            def read(self, size=-1):
                if not 0 < size <= 1_048_576:
                    raise AssertionError("unbounded read")
                return super().read(size)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, _, _ = self.fixture(root)
            content = b"w" * 2_100_000
            pin = manifest["models"]["fixture"]["files"]["model.safetensors"]
            pin.update(size=len(content), sha256=hashlib.sha256(content).hexdigest())
            with patch.object(assets.urllib.request, "urlopen", return_value=BoundedStream(content)):
                self.assertTrue(assets.fetch_weights(manifest, "fixture", root)["weights_present"])

    def test_sharded_assets_verify_index_headers_and_weight_set_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, _ = self.sharded_fixture(root)
            model = manifest["models"]["fixture"]
            assets.validate_manifest(manifest)
            summary = assets.verify_model(manifest, "fixture", root, require_weights=True)
            self.assertTrue(summary["weights_present"])
            self.assertEqual(len(assets.weights_sha256(model)), 64)
            index_path = folder / "model.safetensors.index.json"
            original_index = index_path.read_bytes()
            wrong_map = json.dumps({"metadata": {"total_size": 8}, "weight_map": {
                "layer.a": "model-00002-of-00002.safetensors",
                "layer.b": "model-00001-of-00002.safetensors"}}, separators=(",", ":")).encode()
            index_path.write_bytes(wrong_map)
            index_pin = model["files"][index_path.name]
            index_pin.update(size=len(wrong_map), sha256=hashlib.sha256(wrong_map).hexdigest())
            with self.assertRaisesRegex(ValueError, "differs from shard headers"):
                assets.verify_model(manifest, "fixture", root)
            index_path.write_bytes(original_index)
            index_pin.update(size=len(original_index), sha256=hashlib.sha256(original_index).hexdigest())
            (folder / "model-00002-of-00002.safetensors").unlink()
            self.assertFalse(assets.verify_model(manifest, "fixture", root)["weights_present"])
            with self.assertRaisesRegex(ValueError, "missing"):
                assets.verify_model(manifest, "fixture", root, require_weights=True)

    def test_weight_identity_keeps_single_file_and_matches_shard_set_contract(self):
        self.assertEqual(assets.weights_sha256({"files": {"model.safetensors": {
            "sha256": "a" * 64, "size": 10, "role": "weights"}}}), "a" * 64)
        pin = {"files": {
            "model-00001-of-00002.safetensors": {"sha256": "b" * 64, "size": 11, "role": "weights"},
            "model-00002-of-00002.safetensors": {"sha256": "c" * 64, "size": 12, "role": "weights"},
            "model.safetensors.index.json": {"sha256": "d" * 64, "size": 13, "role": "metadata"},
        }}
        self.assertEqual(assets.weights_sha256(pin),
                         "895d5d0666b2d16a71f925a96547436fb342daa49849d45937ae8939f2b699be")

    def test_explicit_shard_payload_pin_binds_both_upstream_and_actual_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, _ = self.sharded_fixture(root)
            model = manifest['models']['fixture']
            index_path = folder / 'model.safetensors.index.json'
            index = json.loads(index_path.read_bytes())
            index['metadata']['total_size'] = 9
            raw = json.dumps(index, separators=(',', ':')).encode()
            index_path.write_bytes(raw)
            model['files'][index_path.name].update(size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, 'total_size'):
                assets.verify_model(manifest, 'fixture', root, require_weights=True)
            model['shard_payload'] = {'index_total_size': 9, 'tensor_payload_size': 8}
            assets.validate_manifest(manifest)
            self.assertTrue(assets.verify_model(manifest, 'fixture', root, require_weights=True)['weights_present'])
            for field in ('index_total_size', 'tensor_payload_size'):
                model['shard_payload'][field] += 1
                with self.assertRaisesRegex(ValueError, 'size'):
                    assets.verify_model(manifest, 'fixture', root, require_weights=True)
                model['shard_payload'][field] -= 1
            for bad in ({'index_total_size': True, 'tensor_payload_size': 8},
                        {'index_total_size': 9, 'tensor_payload_size': 0},
                        {'index_total_size': 9, 'tensor_payload_size': assets.WEIGHTS_TOTAL_LIMIT + 1},
                        {'index_total_size': 9, 'tensor_payload_size': 8, 'extra': 1}):
                model['shard_payload'] = bad
                with self.assertRaises(ValueError):
                    assets.validate_manifest(manifest)
            single, _, _ = self.fixture(root / 'single')
            single['models']['fixture']['shard_payload'] = {'index_total_size': 9, 'tensor_payload_size': 8}
            with self.assertRaises(ValueError):
                assets.validate_manifest(single)

    def test_sharded_index_inspection_uses_the_verified_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, shards = self.sharded_fixture(root)
            for name in shards:
                (folder / name).unlink()
            index_path = folder / "model.safetensors.index.json"
            changed = json.dumps({"metadata": {"total_size": 9}, "weight_map": {
                "layer.a": "model-00001-of-00002.safetensors",
                "layer.b": "model-00002-of-00002.safetensors"}}, separators=(",", ":")).encode()
            original_check = assets.check_file

            def replace_after_check(path, pin):
                original_check(path, pin)
                if path.name == index_path.name:
                    index_path.write_bytes(changed)

            with patch.object(assets, "check_file", side_effect=replace_after_check):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    assets.verify_model(manifest, "fixture", root)

    def test_pinned_index_reads_are_bounded_and_reject_oversize_or_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, _ = self.sharded_fixture(root)
            model = manifest["models"]["fixture"]
            pin = model["files"]["model.safetensors.index.json"]
            read = assets.os.read
            sizes = []

            def bounded_read(descriptor, size):
                self.assertGreater(size, 0)
                self.assertLessEqual(size, assets.INDEX_LIMIT + 1)
                sizes.append(size)
                return read(descriptor, size)

            with patch.object(assets.os, "read", side_effect=bounded_read):
                self.assertEqual(assets.read_pinned_index(folder, model),
                                 (folder / "model.safetensors.index.json").read_bytes())
            self.assertTrue(sizes)

            saved_size = pin["size"]
            pin["size"] = assets.INDEX_LIMIT + 1
            with patch.object(assets.os, "open", side_effect=AssertionError("opened oversize index")):
                with self.assertRaisesRegex(ValueError, "invalid safetensors index size"):
                    assets.read_pinned_index(folder, model)
            pin["size"] = saved_size

            index_path = folder / "model.safetensors.index.json"
            outside = root / "outside-index"
            outside.write_bytes(index_path.read_bytes())
            index_path.unlink()
            index_path.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "safely open"):
                assets.read_pinned_index(folder, model)

    def test_builtin_larger_model_pins_validate_without_changing_old_single_weight_digests(self):
        manifest = assets.load_manifest()
        self.assertEqual(assets.weights_sha256(manifest["models"]["qwen3-0.6b"]),
                         "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b")
        self.assertEqual(len(assets.weight_files(manifest["models"]["qwen3-1.7b"])), 2)
        instruct = manifest["models"]["qwen3-4b-instruct-2507"]
        self.assertEqual(len(assets.weight_files(instruct)), 3)
        self.assertEqual(instruct["chat_profile"], "qwen3-instruct")

    def test_sharded_assets_reject_bad_map_duplicate_keys_and_unpinned_single_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, _ = self.sharded_fixture(root)
            index_path = folder / "model.safetensors.index.json"
            index_path.write_text('{"metadata":{"total_size":8},"weight_map":{"layer.a":"missing"}}')
            pin = manifest["models"]["fixture"]["files"][index_path.name]
            raw = index_path.read_bytes()
            pin.update(size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, "weight_map"):
                assets.verify_model(manifest, "fixture", root)
            index_path.write_text('{"metadata":{"total_size":8,"total_size":8},"weight_map":{}}')
            raw = index_path.read_bytes()
            pin.update(size=len(raw), sha256=hashlib.sha256(raw).hexdigest())
            with self.assertRaisesRegex(ValueError, "duplicate"):
                assets.verify_model(manifest, "fixture", root)
            (folder / "model.safetensors").write_bytes(b"unverified")
            (folder / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 8}, "weight_map": {"layer.a": "model-00001-of-00002.safetensors", "layer.b": "model-00002-of-00002.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "unverified"):
                assets.verify_model(manifest, "fixture", root)
            with patch.object(assets.urllib.request, "urlopen", side_effect=AssertionError("network")):
                with self.assertRaisesRegex(ValueError, "unverified"):
                    assets.fetch_metadata(manifest, "fixture", root)

    def test_sharded_weight_fetch_resumes_valid_parts_and_never_claims_partial_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, folder, shards = self.sharded_fixture(root)
            for name in shards:
                (folder / name).unlink()

            def fetch(url, timeout):
                filename = url.rsplit("/", 1)[-1]
                return io.BytesIO(shards[filename])

            with patch.object(assets.urllib.request, "urlopen", side_effect=fetch) as mocked:
                report = assets.fetch_weights(manifest, "fixture", root)
            self.assertTrue(report["weights_present"])
            self.assertEqual(mocked.call_count, 2)
            for name, content in shards.items():
                self.assertEqual((folder / name).read_bytes(), content)

            for name in shards:
                (folder / name).unlink()
            calls = 0

            def fail_second(url, timeout):
                nonlocal calls
                calls += 1
                filename = url.rsplit("/", 1)[-1]
                return io.BytesIO(shards[filename] if calls == 1 else b"bad")

            with patch.object(assets.urllib.request, "urlopen", side_effect=fail_second):
                with self.assertRaisesRegex(ValueError, "size|checksum"):
                    assets.fetch_weights(manifest, "fixture", root)
            self.assertTrue((folder / "model-00001-of-00002.safetensors").is_file())
            self.assertFalse((folder / "model-00002-of-00002.safetensors").exists())
            self.assertFalse(assets.verify_model(manifest, "fixture", root)["weights_present"])
            self.assertEqual(list(folder.glob(".download-*")), [])


if __name__ == "__main__":
    unittest.main()
