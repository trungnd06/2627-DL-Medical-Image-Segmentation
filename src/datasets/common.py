"""Paths, fixed dataset specifications and UTF-8 artifact writing."""

import csv
import io
from hashlib import sha256
from pathlib import Path

DATASET_SPECS = {"Kvasir-SEG": (".jpg", 1000), "CVC-ClinicDB": (".png", 612)}
MASK_THRESHOLD = 127
SPLIT_DEFINITIONS = {
    'train': ('Kvasir-SEG', '.jpg', 'kvasir_train.txt'),
    'val': ('Kvasir-SEG', '.jpg', 'kvasir_val.txt'),
    'test': ('Kvasir-SEG', '.jpg', 'kvasir_test.txt'),
    'external': ('CVC-ClinicDB', '.png', 'clinicdb_external.txt'),
}


def read_split_ids(path, extension):
    """Read unique stems from frozen lists; reject paths and wrong suffixes."""
    entries = [line.partition('#')[0].strip()
               for line in Path(path).read_text(encoding='utf-8-sig').splitlines()]
    ids = []
    for entry in filter(None, entries):
        if entry in ('.', '..') or Path(entry).name != entry or any(char in entry for char in '/\\:'):
            raise ValueError(f'Split entries must be filenames or IDs: {entry}')
        if '.' in entry and Path(entry).suffix.lower() != extension:
            raise ValueError(f'Unexpected image extension: {entry}')
        ids.append(Path(entry).stem)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f'{path}: empty list or duplicate IDs')
    return ids


def letterbox_geometry(source_size, target_size):
    """Centered padding for HW sizes; odd excess goes right/bottom.

    Kept independent of torch so downloading/hash screening only needs Pillow.
    Returned padding order is (left, top, right, bottom).
    """
    source_h, source_w = source_size
    target_h, target_w = target_size
    if min(source_h, source_w, target_h, target_w) <= 0:
        raise ValueError("Source and target sizes must be positive")
    scale = min(target_h / source_h, target_w / source_w)
    height = max(1, min(target_h, round(source_h * scale)))
    width = max(1, min(target_w, round(source_w * scale)))
    left, top = (target_w - width) // 2, (target_h - height) // 2
    return {"source_size": (source_h, source_w), "input_size": (target_h, target_w),
            "resized_size": (height, width),
            "padding": (left, top, target_w - width - left, target_h - height - top)}


def find_project_root(start=None):
    start = Path(start or Path.cwd()).expanduser().resolve()
    for folder in (start, *start.parents):
        if (folder / "src/datasets").is_dir() and (folder / "README.md").is_file():
            return folder
    raise FileNotFoundError(f"Không tìm thấy gốc dự án từ {start}")


def save_csv(path, columns, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8-sig", newline="")
    return path


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
