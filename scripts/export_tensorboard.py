"""Export completed training histories for local TensorBoard viewing and sharing."""

import argparse

from src.datasets.common import find_project_root
from src.experiment_logging import export_final_tensorboard, export_tensorboard
from src.models import EXPERIMENTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--models', nargs='+', choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument('--output-dir', default='logs/tensorboard')
    selection.add_argument('--final-plan', action='store_true', help='Export every locked model/seed, including repeated seeds')
    parser.add_argument('--config', default='configs/final_evaluation.yaml')
    args = parser.parse_args()
    root = find_project_root(args.project_root)
    results = (export_final_tensorboard(root, args.config, args.output_dir) if args.final_plan
               else export_tensorboard(root, args.models, args.output_dir))
    for result in results:
        print(f"{result['model']}: {result['log_dir'].relative_to(root)} | cached={result['cached']}")
    if not results:
        print('No completed runs match the frozen split checksums.')


if __name__ == '__main__':
    main()
