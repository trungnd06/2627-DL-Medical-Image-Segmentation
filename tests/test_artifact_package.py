import hashlib
import json
import unittest
import zipfile
from unittest.mock import patch

from scripts.package_artifacts import _source_files, _write_archive, verify_package
from src.datasets.common import file_sha256
from test_data_preparation import temporary_workspace


def write_manifest(directory, archives):
    manifest = directory / 'artifact_manifest.json'
    manifest.write_text(json.dumps({'archives': archives, 'runs': []}), encoding='utf-8')
    checksums = {**{name: file_sha256(directory / name) for name in archives},
                 manifest.name: file_sha256(manifest)}
    (directory / 'SHA256SUMS.txt').write_text(
        ''.join(f'{checksum}  {name}\n' for name, checksum in checksums.items()), encoding='utf-8')


class ArtifactPackageTests(unittest.TestCase):
    def test_source_snapshot_contains_readme_assets_and_excludes_private_files(self):
        with temporary_workspace() as root:
            names = ['README.md', 'src/inference.py', 'docs/assets/hero.gif', 'docs/assets/hero.svg',
                     'docs/assets/results.png', 'report/main.tex', 'AGENTS.md', 'note.md', 'debug.log',
                     'data/Kvasir-SEG/images/a.jpg', 'results/M1/run/best.pt',
                     'requirements.txt', 'requirements-training.txt', 'requirements-sam.txt']
            with patch('scripts.package_artifacts.subprocess.check_output',
                       return_value=('\0'.join(names) + '\0').encode('utf-8')):
                selected = {p.relative_to(root).as_posix() for p in _source_files(root)}
            self.assertEqual(selected, set(names[:6]) | {'requirements.txt'})

    def test_relative_paths_and_original_bytes_survive_archive(self):
        with temporary_workspace() as root:
            source = root / 'results/M1/run/best.pt'
            source.parent.mkdir(parents=True)
            original = b'unchanged checkpoint bytes\r\n'
            source.write_bytes(original)
            record = _write_archive(root, root / 'weights.zip', [source])
            write_manifest(root, {'weights.zip': record})
            verify_package(root)
            with zipfile.ZipFile(root / 'weights.zip') as archive:
                self.assertEqual(archive.namelist(), ['results/M1/run/best.pt'])
                self.assertEqual(archive.read(archive.namelist()[0]), original)
            self.assertEqual(source.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                _write_archive(root, root / 'weights.zip', [source])
            (root / 'weights.zip').write_bytes(b'corrupted download')
            with self.assertRaisesRegex(ValueError, 'Changed release asset'):
                verify_package(root)

    def test_member_corruption_is_rejected_even_when_archive_checksum_matches(self):
        with temporary_workspace() as root:
            with zipfile.ZipFile(root / 'results.zip', 'w') as archive:
                archive.writestr('results/history.csv', b'changed metrics')
            record = {'sha256': file_sha256(root / 'results.zip'),
                      'files': {'results/history.csv': {'size': len(b'original metrics'),
                                'sha256': hashlib.sha256(b'original metrics').hexdigest()}}}
            write_manifest(root, {'results.zip': record})
            with self.assertRaisesRegex(ValueError, 'Changed archive member'):
                verify_package(root)

    def test_unsafe_and_unlisted_members_are_rejected(self):
        for name in ('../escape.txt', 'C:/escape.txt', '/escape.txt'):
            with self.subTest(name=name), temporary_workspace() as root:
                with zipfile.ZipFile(root / 'unsafe.zip', 'w') as archive:
                    archive.writestr(name, b'x')
                record = {'sha256': file_sha256(root / 'unsafe.zip'),
                          'files': {name: {'size': 1, 'sha256': hashlib.sha256(b'x').hexdigest()}}}
                write_manifest(root, {'unsafe.zip': record})
                with self.assertRaisesRegex(ValueError, 'Unsafe archive path'):
                    verify_package(root)
        with temporary_workspace() as root:
            with zipfile.ZipFile(root / 'extra.zip', 'w') as archive:
                archive.writestr('unlisted.txt', b'x')
            write_manifest(root, {'extra.zip': {'sha256': file_sha256(root / 'extra.zip'), 'files': {}}})
            with self.assertRaisesRegex(ValueError, 'archive members'):
                verify_package(root)
