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


if __name__ == "__main__":
    unittest.main()
