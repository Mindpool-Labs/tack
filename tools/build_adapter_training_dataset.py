"""Build a bounded public-plus-caller adapter training dataset."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import build_caller_training_extension as caller
import build_public_training_extension as public
import check_development_admission as admission


FORMAT = 'tack-adapter-training-data-v1'
MAX_ADAPTER_TRAINING_QUESTIONS = 3500


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _caller_cases(existing):
    if any(case['id'].startswith(caller.PREFIX) for case in existing):
        raise ValueError('caller training extension already exists')
    return caller.caller_cases('train')


def extend(binary, data, banking_dir):
    """Append the pinned public extension, then original caller cases."""
    if not isinstance(data, bytes) or len(data) > admission.MAX_DATA_BYTES:
        raise ValueError('input exceeds 128 MiB')
    public_data, public_summary = public.extend(binary, data, Path(banking_dir))
    combined, caller_summary = caller.extension.append_training_cases(
        binary, public_data, _caller_cases, FORMAT,
        max_training_questions=MAX_ADAPTER_TRAINING_QUESTIONS)
    summary = {
        'format': FORMAT,
        'input_sha256': hashlib.sha256(data).hexdigest(),
        'public_stage_sha256': public_summary['sha256'],
        'sha256': caller_summary['sha256'],
        'public_added_training_cases': public_summary['added_training_cases'],
        'public_added_modes': public_summary['added_modes'],
        'caller_added_training_cases': caller_summary['added_training_cases'],
        'caller_added_modes': caller_summary['added_modes'],
        'splits': caller_summary['splits'],
        'public_source': public_summary['source'],
        'caller_source': caller_summary['source'],
        'tool_sha256': _sha256(__file__),
        'public_builder_sha256': _sha256(public.__file__),
        'caller_builder_sha256': _sha256(caller.__file__),
    }
    return combined, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--banking77-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists() or args.output.is_symlink():
            raise FileExistsError('output already exists')
        with args.dataset.open('rb') as source:
            data = source.read(admission.MAX_DATA_BYTES + 1)
        if len(data) > admission.MAX_DATA_BYTES:
            raise ValueError('input exceeds 128 MiB')
        combined, summary = extend(args.binary, data, args.banking77_dir)
        caller.extension.publish(args.output, combined)
        print(json.dumps(summary, sort_keys=True))
        return 0
    except (ValueError, OSError, public.csv.Error, subprocess.SubprocessError) as error:
        print('adapter training dataset build failed: ' + str(error).strip(), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
