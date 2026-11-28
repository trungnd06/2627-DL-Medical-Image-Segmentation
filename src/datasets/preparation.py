"""Coordinate step 2 without requiring a running Jupyter kernel or CUDA."""

from .common import find_project_root
from .statistics import scan_datasets, resolution_statistics
from .duplicates import (
    fingerprint_datasets, screen_duplicates, load_review, save_confirmed_groups,
)
from .splitting import build_split_plan, write_split_artifacts
from .reporting import write_reports
from .audit import fixed_splits_exist, audit_fixed_splits
from .statistics import assign_size_groups, save_sample_figures
from .common import save_csv, file_sha256
from .duplicates import CANDIDATE_COLUMNS
from pathlib import Path
import json


def prepare_data(project_root=None, seed=42):
    """Validate existing data and reproduce splits; never change source images."""
    root = find_project_root(project_root)
    rows = scan_datasets(root)
    resolutions = resolution_statistics(rows)
    fingerprints = fingerprint_datasets(root, rows)
    exact, candidates = screen_duplicates(root, fingerprints)
    reviews = load_review(root, candidates)
    save_confirmed_groups(root, fingerprints, exact, reviews)
    return finalize_preparation(root, rows, resolutions, fingerprints, exact, reviews, seed)


def finalize_preparation(root, rows, resolutions, fingerprints, exact, reviews, seed=42):
    """Shared notebook/CLI completion; store review decisions as reproducible inputs."""
    root = Path(root)
    if fixed_splits_exist(root):
        snapshot = root / 'splits/duplicate_review.csv'
        previous = snapshot.read_bytes() if snapshot.exists() else None
        # Keep exact historical snapshots whenever the canonical decisions change.
        import io, csv
        stream = io.StringIO(newline='')
        columns = CANDIDATE_COLUMNS + ['decision', 'note']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(reviews)
        payload = stream.getvalue().encode('utf-8-sig')
        if previous is not None and payload != previous:
            archive = root / 'splits/review_history' / ('review_' + file_sha256(snapshot)[:16] + '.csv')
            archive.parent.mkdir(parents=True, exist_ok=True)
            if not archive.exists():
                archive.write_bytes(previous)
        save_csv(snapshot, columns, reviews)
        assign_size_groups(root, rows)
        save_sample_figures(root, rows, root / 'logs/dataset_statistics')
        result = audit_fixed_splits(root, fingerprints, exact, reviews)
        (root / 'results/tables/step2_summary.json').write_text(
            json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
        return result
    plan = build_split_plan(fingerprints, exact, reviews, seed=seed)
    manifest = write_split_artifacts(root, rows, fingerprints, reviews, plan)
    return write_reports(root, rows, resolutions, reviews, plan, manifest)
