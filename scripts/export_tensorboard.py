"""Export completed training histories for local TensorBoard viewing and sharing."""

import argparse

from src.datasets.common import find_project_root
from src.experiment_logging import export_tensorboard
from src.models import EXPERIMENTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    parser.add_argument('--models', nargs='+', choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument('--output-dir', default='logs/tensorboard')
    args = parser.parse_args()
    root = find_project_root(args.project_root)
    results = export_tensorboard(root, args.models, args.output_dir)
    for result in results:
        print(f"{result['model']}: {result['log_dir'].relative_to(root)} | cached={result['cached']}")
    if not results:
        print('No completed runs match the frozen split checksums.')


if __name__ == '__main__':
    main()
