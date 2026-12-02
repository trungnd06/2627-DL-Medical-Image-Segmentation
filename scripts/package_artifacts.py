"""Package frozen experiment artifacts for a GitHub Release; never train or upload."""

import argparse
import csv
import hashlib
import json
import math
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from src.datasets.common import file_sha256, find_project_root


def verify_package(directory):
    """Check archive bytes, safe relative paths and every member against the manifest."""
    directory = Path(directory)
    entries = {}
    for line in (directory / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        checksum, name = line.split('  ', 1)
        if Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Checksum entries must be local filenames')
        if file_sha256(directory / name) != checksum:
            raise ValueError(f'Changed release asset: {name}')
        entries[name] = checksum
    if 'artifact_manifest.json' not in entries:
        raise ValueError('Manifest checksum is missing')
    manifest = json.loads((directory / 'artifact_manifest.json').read_text(encoding='utf-8'))
    if set(entries) != {'artifact_manifest.json', *manifest['archives']}:
        raise ValueError('Checksum list and manifest disagree')
    for name, record in manifest['archives'].items():
        if entries[name] != record['sha256']:
            raise ValueError(f'Archive checksum disagrees with manifest: {name}')
        with zipfile.ZipFile(directory / name) as archive:
            members = archive.namelist()
            if len(members) != len(set(members)) or set(members) != set(record['files']):
                raise ValueError(f'Missing or duplicated archive members: {name}')
            for member in members:
                path = PurePosixPath(member)
                if path.is_absolute() or '..' in path.parts or ':' in member or '\\' in member:
                    raise ValueError(f'Unsafe archive path: {member}')
                expected = record['files'][member]
                with archive.open(member) as source:
                    checksum = _stream_digest(source)
                if archive.getinfo(member).file_size != expected['size'] or checksum != expected['sha256']:
                    raise ValueError(f'Changed archive member: {member}')
    return manifest


def _stream_digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        checksum.update(block)
    return checksum.hexdigest()


def _write_archive(root, destination, paths):
    files = {}
    with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for path in sorted(set(paths)):
            path = path.resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f'Artifact must be a file inside the project: {path}')
            name = path.relative_to(root).as_posix()
            files[name] = {'size': path.stat().st_size, 'sha256': file_sha256(path)}
            archive.write(path, arcname=name)
    if destination.stat().st_size >= 2 * 1024**3:
        raise ValueError(f'Archive exceeds the GitHub Release asset limit: {destination.name}')
    return {'size': destination.stat().st_size, 'sha256': file_sha256(destination), 'files': files}


def _tree(directory):
    return [p for p in directory.rglob('*') if p.is_file()
            and p.suffix not in ('.pt', '.pth', '.pyc') and '__pycache__' not in p.parts]


def _source_files(root):
    tracked = subprocess.check_output(['git', 'ls-files', '-z', '--cached', '--others', '--exclude-standard'], cwd=root)
    allowed = {'src', 'scripts', 'tests', 'configs', 'splits', 'notebooks', 'report', 'docs'}
    root_files = {'.gitattributes', '.gitignore', 'README.md', 'pipeline.md',
                  'requirements.txt', 'requirements-training.txt', 'requirements-sam.txt'}
    return [root / name for name in tracked.decode('utf-8').split('\0') if name
            and (PurePosixPath(name).parts[0] in allowed or name in root_files)]


def _verify_events(export):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from src.experiment_logging import SCALAR_COLUMNS

    events = EventAccumulator(str(export['log_dir']), size_guidance={'scalars': 0}).Reload()
    with (export['run_dir'] / 'history.csv').open(encoding='utf-8-sig', newline='') as stream:
        history = list(csv.DictReader(stream))
    for tag, column in SCALAR_COLUMNS.items():
        values = events.Scalars(tag)
        if len(values) != len(history) or any(
                event.step != int(row['epoch']) or not math.isclose(event.value, float(row[column]), rel_tol=1e-6, abs_tol=1e-7)
                for event, row in zip(values, history)):
            raise ValueError(f'TensorBoard differs from CSV: {export["run_dir"].name}/{tag}')


def build_package(project_root, output_dir='logs/releases', config_path='configs/final_evaluation.yaml'):
    """Select the locked runs, validate saved outputs, then write separate download bundles."""
    from src.evaluation_protocol import load_protocol, planned_pairs, select_run, validate_comparisons
    from src.experiment_logging import export_final_tensorboard
    from src.final_evaluation import final_directory, load_final_result
    from src.sam_reporting import find_sam_run, load_sam_run

    root = Path(project_root).resolve()
    lock = load_protocol(root, config_path)
    destination = (root / output_dir / lock['lock_id'][:12]).resolve()
    if not destination.is_relative_to(root / 'logs'):
        raise ValueError('Release packages must stay inside the ignored logs directory')
    if destination.exists():
        raise FileExistsError(f'Package destination already exists: {destination}')
    groups = {name: [] for name in ('weights-M1.zip', 'weights-M2.zip', 'weights-M3.zip',
                                   'weights-ablations.zip', 'results.zip', 'tensorboard.zip', 'source-snapshot.zip')}
    runs, run_records = {}, []
    for model, seed in planned_pairs(lock):
        directory, summary = select_run(root, lock, model, seed)
        if directory is None:
            raise FileNotFoundError(f'Missing training run: {model}/seed{seed}')
        result = load_final_result(root, lock, model, seed)
        checkpoint = directory / 'best.pt'
        checkpoint_sha = file_sha256(checkpoint)
        if (result['metadata']['run_dir'] != directory.relative_to(root).as_posix()
                or result['metadata']['checkpoint_sha256'] != checkpoint_sha):
            raise ValueError(f'Final predictions and selected checkpoint differ: {model}/seed{seed}')
        runs[model, seed] = directory
        group = f'weights-{model}.zip' if model in ('M1', 'M2', 'M3') else 'weights-ablations.zip'
        groups[group].append(checkpoint)
        groups['results.zip'].extend(_tree(directory))
        run_records.append({'model': model, 'seed': seed, 'run_dir': directory.relative_to(root).as_posix(),
                            'best_epoch': summary['metadata']['best_epoch'], 'checkpoint_sha256': checkpoint_sha})
    validate_comparisons(root, lock, runs)
    final = final_directory(root, lock)
    sam_selection = json.loads((final / 'sam_selection.json').read_text(encoding='utf-8'))
    if sam_selection['lock_id'] != lock['lock_id']:
        raise ValueError('SAM selection belongs to another protocol')
    sam_final = load_sam_run(root, sam_selection['run_dir'])
    if set(sam_final['metadata']['splits']) != set(lock['plan']['splits']):
        raise ValueError('SAM final results do not cover both evaluation splits')
    sam_val = find_sam_run(root, split='val')
    if sam_val is None:
        raise FileNotFoundError('SAM validation run is missing')
    groups['results.zip'].extend(_tree(final))
    for sam in (sam_val, sam_final):
        groups['results.zip'].extend(_tree(sam['directory']))
    for parent in ('tables', 'figures'):
        directory = root / 'results' / parent
        groups['results.zip'].extend(p for p in directory.iterdir() if p.is_file() and p.name != '.gitkeep')
        groups['results.zip'].extend(_tree(directory / f'final_{lock["lock_id"][:12]}'))
    for directory in ('logs/dataset_statistics', 'logs/duplicate_check'):
        groups['results.zip'].extend(_tree(root / directory))
    groups['results.zip'].append(root / 'data/dataset_manifest.json')
    groups['results.zip'].extend(root / 'splits' / name for name in
                                 ('group_assignments.csv', 'excluded_kvasir.csv', 'source_fingerprints.csv', 'split_manifest.json')
                                 if (root / 'splits' / name).is_file())
    exports = export_final_tensorboard(root, config_path)
    for export in exports:
        _verify_events(export)
        groups['tensorboard.zip'].extend(_tree(export['log_dir']))
    groups['source-snapshot.zip'] = _source_files(root)
    destination.mkdir(parents=True)
    archives = {}
    for name, paths in groups.items():
        archives[name] = _write_archive(root, destination / name, paths)
        print(f'{name}: {len(archives[name]["files"])} files, {archives[name]["size"] / 1024**2:.1f} MiB', flush=True)
    manifest = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'lock_id': lock['lock_id'],
                'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip(),
                'source_snapshot': 'Current working files; includes changes not yet committed. Per-file hashes are authoritative.',
                'tensorboard_origin': 'completed_history.csv; event timestamps reflect export time',
                'runs': run_records, 'archives': archives,
                'excluded': ['Raw dataset images/masks (download from official sources)', 'last.pt (not used for final inference)',
                             'SAM original weights (download and verify with scripts.evaluate_sam --download-only)',
                             'Retired/smoke runs and results from other protocol locks']}
    manifest_path = destination / 'artifact_manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    checksums = {**{name: record['sha256'] for name, record in archives.items()},
                 'artifact_manifest.json': file_sha256(manifest_path)}
    (destination / 'SHA256SUMS.txt').write_text(''.join(f'{value}  {name}\n' for name, value in checksums.items()), encoding='utf-8')
    verify_package(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    parser.add_argument('--output-dir', default='logs/releases')
    parser.add_argument('--config', default='configs/final_evaluation.yaml')
    parser.add_argument('--verify', type=Path, help='Verify downloaded bundles instead of packaging')
    args = parser.parse_args()
    if args.verify:
        manifest = verify_package(args.verify)
        print(f'Verified {len(manifest["archives"])} archives, {len(manifest["runs"])} runs: {manifest["lock_id"]}')
    else:
        print(build_package(find_project_root(args.project_root), args.output_dir, args.config))


if __name__ == '__main__':
    main()
