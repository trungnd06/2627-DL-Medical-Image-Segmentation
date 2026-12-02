"""Check Git checkout bytes against the original, unmodified experiment lock."""

import importlib.metadata
import json
import shutil
import stat
import subprocess
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path

from test_data_preparation import temporary_workspace
from src.datasets.common import file_sha256

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def temporary_git_workspace():
    with temporary_workspace() as folder:
        try:
            yield folder
        finally:
            # Git object files are read-only on Windows. Restrict permission
            # cleanup to this disposable fixture before the existing cleanup.
            for path in (folder / 'source/.git').rglob('*'):
                if path.is_file():
                    if not path.resolve().is_relative_to(folder.resolve()):
                        raise RuntimeError('Refusing permission changes outside the Git fixture')
                    path.chmod(path.stat().st_mode | stat.S_IWUSR)


@unittest.skipUnless(shutil.which('git'), 'Git is required for checkout regression checks')
class RepositoryPortabilityTests(unittest.TestCase):
    def test_checkout_matches_frozen_hashes_with_autocrlf_on_and_off(self):
        lock = json.loads((ROOT / 'configs/evaluation_lock.json').read_text(encoding='utf-8'))
        audit = json.loads((ROOT / 'splits/data_audit.json').read_text(encoding='utf-8'))
        expected = {**lock['inference_code'],
            **{f'splits/{name}': value for name, value in lock['data']['splits'].items()},
            'splits/duplicate_review.csv': lock['data']['review'],
            'splits/data_audit.json': file_sha256(ROOT / 'splits/data_audit.json'),
            'configs/evaluation_lock.json': file_sha256(ROOT / 'configs/evaluation_lock.json')}
        with temporary_git_workspace() as folder:
            source = folder / 'source'
            source.mkdir()
            # Only this disposable fixture gets a Git index. The project index,
            # tracked files, real datasets and training outputs are untouched.
            paths = [ROOT / '.gitattributes', ROOT / 'requirements.txt']
            paths += [p for parent in ('src', 'configs', 'splits')
                      for p in (ROOT / parent).rglob('*') if p.suffix in ('.py', '.yaml', '.json', '.txt', '.csv')]
            for path in paths:
                target = source / path.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(path.read_bytes())
            subprocess.run(['git', 'init', '--quiet', str(source)], check=True, capture_output=True)
            subprocess.run(['git', '-C', str(source), '-c', 'core.autocrlf=true',
                            'add', '--all'], check=True, capture_output=True)
            for option in ('true', 'false'):
                with self.subTest(autocrlf=option):
                    checkout = folder / f'checkout-{option}'
                    subprocess.run(['git', '-C', str(source), '-c', f'core.autocrlf={option}',
                        'checkout-index', '--all', '--prefix=' + checkout.as_posix() + '/'],
                        check=True, capture_output=True)
                    self.assertEqual({name: file_sha256(checkout / name) for name in expected}, expected)
                    self.assertEqual(file_sha256(checkout / 'splits/duplicate_review.csv'), audit['review_sha256'])
                    # A copied manifest is sufficient for the read-only receipt
                    # check: no original image is needed, downloaded or altered.
                    manifest = ROOT / 'data/dataset_manifest.json'
                    if manifest.exists():
                        destination = checkout / 'data/dataset_manifest.json'
                        destination.parent.mkdir(parents=True)
                        destination.write_bytes(manifest.read_bytes())
                        result = subprocess.run([sys.executable, '-X', 'utf8', '-c',
                            'from src.evaluation_protocol import load_protocol; '
                            'print(load_protocol(".")["lock_id"])'], cwd=checkout,
                            check=True, capture_output=True, text=True, encoding='utf-8')
                        self.assertEqual(result.stdout.strip(), lock['lock_id'])

    def test_pillow_requirement_matches_the_frozen_audit(self):
        audit = json.loads((ROOT / 'splits/data_audit.json').read_text(encoding='utf-8'))
        lines = (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines()
        declarations = [line.strip() for line in lines if line.strip().lower().startswith('pillow')]
        self.assertEqual(declarations, [f'Pillow=={audit["pillow_version"]}'])
        self.assertEqual(importlib.metadata.version('Pillow'), audit['pillow_version'],
                         'Install the declared requirements before running the frozen data pipeline')

    def test_one_requirements_file_covers_all_model_families(self):
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name

        paths = sorted(ROOT.glob('requirements*.txt'))
        self.assertEqual(paths, [ROOT / 'requirements.txt'])
        lines = [line.strip() for line in paths[0].read_text(encoding='utf-8').splitlines()
                 if line.strip() and not line.lstrip().startswith('#')]
        self.assertFalse(any(line.startswith('-r ') for line in lines))
        requirements = [Requirement(line) for line in lines]
        names = [canonicalize_name(item.name) for item in requirements]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue({'pillow', 'torch', 'torchvision', 'transformers',
                         'segmentation-models-pytorch', 'tensorboard', 'scipy',
                         'segment-anything'} <= set(names))
        sam = next(item for item in requirements if canonicalize_name(item.name) == 'segment-anything')
        self.assertEqual(sam.url,
                         'git+https://github.com/facebookresearch/segment-anything.git@'
                         'dca509fe793f601edb92606367a655c15ac00fdf')


if __name__ == '__main__':
    unittest.main()
