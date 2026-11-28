"""Audit fixed split coverage, source integrity and protected components."""
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from PIL import __version__ as pillow_version
from .common import file_sha256
from .duplicates import HASH_PREPROCESSING, connected_components

SPLIT_DEFINITIONS = {'train': ('Kvasir-SEG', '.jpg', 'kvasir_train.txt'),
                     'val': ('Kvasir-SEG', '.jpg', 'kvasir_val.txt'),
                     'test': ('Kvasir-SEG', '.jpg', 'kvasir_test.txt'),
                     'external': ('CVC-ClinicDB', '.png', 'clinicdb_external.txt')}


def fixed_splits_exist(root, split_dir=None):
    directory = Path(split_dir) if split_dir is not None else Path(root) / 'splits'
    paths = [directory / v[2] for v in SPLIT_DEFINITIONS.values()]
    if any(p.exists() for p in paths) and not all(p.is_file() for p in paths):
        raise ValueError('Incomplete frozen splits; restore all four lists')
    return all(p.is_file() for p in paths)


def source_content_digest(manifest):
    records = {f'{name}/{path}': digest for name, spec in manifest['datasets'].items()
               for path, digest in spec['files_sha256'].items()}
    return sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def audit_fixed_splits(root, fingerprints, exact_groups, reviews, split_dir=None):
    root = Path(root)
    split_dir = Path(split_dir) if split_dir is not None else root / 'splits'
    if not split_dir.is_absolute():
        split_dir = root / split_dir
    labels, counts = {}, {}
    for split, (dataset, suffix, filename) in SPLIT_DEFINITIONS.items():
        entries = [s.partition('#')[0].strip() for s in (split_dir/filename).read_text(encoding='utf-8-sig').splitlines()]
        if any('/' in s or '\\' in s or ':' in s or (Path(s).suffix and Path(s).suffix != suffix) for s in entries if s):
            raise ValueError(f'Invalid ID or extension: {split}')
        ids = [f'{dataset}/{Path(s).stem}{suffix}' for s in entries if s]
        if not ids or len(ids) != len(set(ids)) or set(ids) & labels.keys():
            raise ValueError(f'Empty, repeated or overlapping split: {split}')
        if not set(ids) <= fingerprints.keys():
            raise ValueError(f'Unknown image in split: {split}')
        labels.update(dict.fromkeys(ids, split))
        counts[split] = len(ids)
    edges = [(g[0], member) for _, g in exact_groups for member in g[1:]]
    for row in reviews:
        if row['image_a'] not in fingerprints or row['image_b'] not in fingerprints:
            raise ValueError('Review refers to an unknown image')
        if row['decision'] in ('confirmed', 'unsure'):
            edges.append((row['image_a'], row['image_b']))
    components = connected_components(fingerprints, edges)
    kvasir = {k for k in fingerprints if k.startswith('Kvasir-SEG/')}
    clinic = {k for k in fingerprints if k.startswith('CVC-ClinicDB/')}
    excluded = {key for g in components if any(k in clinic for k in g) for key in g if key in kvasir}
    actual = {k for k,s in labels.items() if s != 'external'}
    missing = kvasir - actual - excluded
    if missing or {k for k,s in labels.items() if s == 'external'} != clinic:
        raise ValueError(f'Incomplete split coverage; missing Kvasir IDs: {sorted(missing)[:10]}')
    manifest = json.loads((root/'data/dataset_manifest.json').read_text(encoding='utf-8'))
    expected = {f'data/{key.split("/")[0]}/{kind}/{key.split("/",1)[1]}' for key in fingerprints for kind in ('images','masks')}
    recorded = {f'data/{name}/{rel}' for name,spec in manifest['datasets'].items() for rel in spec['files_sha256']}
    if expected != recorded:
        raise ValueError('Source manifest coverage differs from the image/mask pairs')
    for name,spec in manifest['datasets'].items():
        for rel,digest in spec['files_sha256'].items():
            if file_sha256(root/'data'/name/rel) != digest:
                raise ValueError(f'Source checksum mismatch: {name}/{rel}')
    conflicts = [{'image_a':a,'image_b':b,'split_a':labels[a],'split_b':labels[b]}
                 for a,b in edges if a in labels and b in labels and labels[a] != labels[b]]
    groups = [{'group':g,'splits':sorted({labels[k] for k in g if k in labels})}
              for g in components if len({labels[k] for k in g if k in labels}) > 1]
    pending = [r for r in reviews if r['scope'] != 'CVC-ClinicDB' and r['decision'] == 'pending']
    result = {'schema_version':2,'status':'provisional' if pending or groups else 'screening_checked',
              'operation':'audit_existing_splits_no_repartition','split_counts':counts,
              'coverage_valid':True,'source_files_verified':len(recorded),
              'source_content_sha256':source_content_digest(manifest),
              'hash_preprocessing':HASH_PREPROCESSING,'pillow_version':pillow_version,
              'split_directory':split_dir.resolve().relative_to(root.resolve()).as_posix(),
              'split_sha256':{v[2]:file_sha256(split_dir/v[2]) for v in SPLIT_DEFINITIONS.values()},
              'review_sha256':file_sha256(root/'splits/duplicate_review.csv'),
              'known_protected_pair_conflicts':conflicts,'protected_component_conflicts':groups,
              'cross_dataset_kvasir_still_internal':sorted(excluded & actual),
              'unresolved_internal_or_cross_pairs':len(pending),
              'review_counts':{s:dict(Counter(r['decision'] for r in reviews if r['scope']==s)) for s in sorted({r['scope'] for r in reviews})},
              'limitations':'Image-based review does not establish patient-level independence.'}
    report_name = 'step2_fixed_split_audit.json'
    for output in (root/'results/tables'/report_name,split_dir/'data_audit.json'):
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def current_review_status(root, split_dir=None):
    root = Path(root)
    split_dir = Path(split_dir) if split_dir is not None else root / 'splits'
    if not split_dir.is_absolute():
        split_dir = root / split_dir
    path = root/'splits/duplicate_review.csv'
    if path.exists():
        with path.open(encoding='utf-8-sig',newline='') as source:
            rows = list(csv.DictReader(source))
    else:
        rows = []
    pending = sum(r['scope']!='CVC-ClinicDB' and r['decision']=='pending' for r in rows)
    receipt_path = split_dir/'data_audit.json'
    receipt = json.loads(receipt_path.read_text(encoding='utf-8')) if receipt_path.exists() else {}
    current = receipt.get('hash_preprocessing')==HASH_PREPROCESSING and receipt.get('pillow_version')==pillow_version
    bound = bool(receipt) and path.exists() and receipt.get('review_sha256')==file_sha256(path)
    bound = bound and set(receipt.get('split_sha256',{}))=={v[2] for v in SPLIT_DEFINITIONS.values()}
    bound = bound and all((split_dir/name).is_file() and file_sha256(split_dir/name)==digest for name,digest in receipt.get('split_sha256',{}).items())
    manifest_path = root/'data/dataset_manifest.json'
    bound = bound and manifest_path.exists() and receipt.get('source_content_sha256')==source_content_digest(json.loads(manifest_path.read_text(encoding='utf-8')))
    return {'current_hash_method':current,'audit_matches_current_inputs':bool(bound),
            'pending_internal_or_cross':pending,'audit_status':receipt.get('status','missing'),
            'protected_component_conflict_count':len(receipt.get('protected_component_conflicts',[])) if bound else None,
            'ready_for_final_reporting':bool(current and bound and not pending and receipt.get('status')=='screening_checked')}
