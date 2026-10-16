"""Offline bundle-builder checks for the private ZeroGPU smoke."""

import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_zerogpu_space
import check_forward_parity


class PrepareZeroGpuSpaceTests(unittest.TestCase):
    def test_bundle_contains_only_allowlisted_sources_and_pinned_requirements(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'space'
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = prepare_zerogpu_space.main(['--output', str(output)])
            result = json.loads(stdout.getvalue())
            self.assertEqual(exit_code, 0)
            expected = {'app.py', 'lora.py', 'train_local.py', 'check_forward_parity.py',
                        'check_development_admission.py', 'model_assets.py',
                        'requirements.txt', 'README.md', 'bundle.json'}
            self.assertEqual({path.name for path in output.iterdir()}, expected)
            manifest = json.loads((output / 'bundle.json').read_text())
            self.assertEqual(set(manifest['files']), expected - {'bundle.json'})
            for name, pin in manifest['files'].items():
                payload = (output / name).read_bytes()
                self.assertEqual(pin, {'size': len(payload),
                                       'sha256': hashlib.sha256(payload).hexdigest()})
            requirements = (output / 'requirements.txt').read_text().splitlines()
            self.assertEqual(requirements, [
                *(f'{name}=={version}' for name, version in
                  prepare_zerogpu_space.COMPARISON_VERSIONS.items()),
                'gradio==6.30.0', 'spaces==0.51.3'])
            self.assertEqual(prepare_zerogpu_space.COMPARISON_VERSIONS['torch'], '2.13.0')
            self.assertEqual(check_forward_parity.VERSIONS['torch'], '2.14.1')
            self.assertIn('sdk: gradio', (output / 'README.md').read_text())
            self.assertIn('sdk_version: 6.30.0', (output / 'README.md').read_text())
            self.assertIn('python_version: 3.12', (output / 'README.md').read_text())
            readme = (output / 'README.md').read_text()
            self.assertIn('ZeroGPU-only', readme)
            self.assertIn('2.13.0', readme)
            self.assertIn('does not match the Mac training runtime', readme)
            self.assertIn('inside the single 30-second ZeroGPU lease', readme)
            self.assertIn('no production model acceptance claim', readme)
            self.assertEqual(result['file_count'], len(expected) - 1)
            self.assertFalse(any(name in manifest['files'] for name in
                                 ('models.json', 'cases-training.jsonl', '.git')))

    def test_existing_output_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'space'
            output.mkdir()
            sentinel = output / 'keep.txt'
            sentinel.write_text('keep')
            with self.assertRaises(FileExistsError):
                prepare_zerogpu_space.prepare_bundle(output)
            self.assertEqual(sentinel.read_text(), 'keep')

    def test_output_symlink_is_never_followed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            target = root / 'target'
            target.mkdir()
            sentinel = target / 'keep.txt'
            sentinel.write_text('keep')
            output = root / 'space-link'
            output.symlink_to(target, target_is_directory=True)
            with self.assertRaises(FileExistsError):
                prepare_zerogpu_space.prepare_bundle(output)
            self.assertTrue(output.is_symlink())
            self.assertEqual(sentinel.read_text(), 'keep')

    def test_source_symlinks_are_refused_without_removing_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / 'sources'
            source_dir.mkdir()
            target = root / 'outside.py'
            target.write_text('safe')
            for destination, source in prepare_zerogpu_space.SOURCE_FILES.items():
                path = source_dir / source
                if source == 'check_development_admission.py':
                    path.symlink_to(target)
                else:
                    path.write_text('# fixture source\n')
            output = root / 'space'
            with self.assertRaises((OSError, ValueError)):
                prepare_zerogpu_space.prepare_bundle(output, source_dir=source_dir)
            self.assertEqual(target.read_text(), 'safe')
            self.assertFalse(output.exists())

    def test_source_replaced_by_symlink_before_open_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / 'sources'
            source_dir.mkdir()
            for source in prepare_zerogpu_space.SOURCE_FILES.values():
                (source_dir / source).write_text('# controlled fixture\n')
            source_path = source_dir / prepare_zerogpu_space.SOURCE_FILES['app.py']
            outside = root / 'outside.py'
            outside.write_text('outside fixture only')
            output = root / 'space'
            original_open = os.open

            def replace_then_open(path, flags, *args, **kwargs):
                if Path(path) == source_path:
                    source_path.unlink()
                    source_path.symlink_to(outside)
                return original_open(path, flags, *args, **kwargs)

            with patch.object(os, 'open', side_effect=replace_then_open):
                with self.assertRaises((OSError, ValueError)):
                    prepare_zerogpu_space.prepare_bundle(output, source_dir=source_dir)
            self.assertEqual(outside.read_text(), 'outside fixture only')
            self.assertFalse(output.exists())

    def test_fifo_source_is_rejected_without_blocking(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / 'sources'
            source_dir.mkdir()
            for source in prepare_zerogpu_space.SOURCE_FILES.values():
                path = source_dir / source
                if source == prepare_zerogpu_space.SOURCE_FILES['app.py']:
                    os.mkfifo(path)
                else:
                    path.write_text('# controlled fixture\n')
            code = (
                'import sys; sys.path.insert(0, sys.argv[1]); '
                'import prepare_zerogpu_space; '
                'prepare_zerogpu_space.prepare_bundle(sys.argv[2], source_dir=sys.argv[3])')
            result = subprocess.run(
                [sys.executable, '-c', code, str(Path(__file__).resolve().parents[1]),
                 str(root / 'space'), str(source_dir)], capture_output=True, text=True,
                timeout=3)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((root / 'space').exists())


if __name__ == '__main__':
    unittest.main()
