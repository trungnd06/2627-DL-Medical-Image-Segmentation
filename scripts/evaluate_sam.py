"""Original SAM ViT-B paired oracle-prompt evaluation, invoked explicitly."""

import argparse

from src.datasets.common import find_project_root
from src.models.sam import prepare_checkpoint
from src.sam_evaluation import protocol, run_sam_evaluation
from src.sam_reporting import plot_sam_metrics, plot_sam_predictions, report_sam
from src.utils import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    parser.add_argument('--config', default='configs/sam.yaml')
    parser.add_argument('--device', choices=('auto', 'cuda', 'cpu'))
    parser.add_argument('--splits', nargs='+', choices=('val', 'test', 'external'))
    parser.add_argument('--download', action='store_true', help='Permit downloading the original checkpoint if missing')
    parser.add_argument('--download-only', action='store_true', help='Download/verify weights without evaluating')
    parser.add_argument('--limit', type=int, help='Diagnostic images per split; excluded from full-result tables')
    parser.add_argument('--final-evaluation', action='store_true', help='Unlock test/external after locking the protocol (step 9)')
    parser.add_argument('--quiet', action='store_true')
    parser.add_argument('--report-only', metavar='RUN_DIR', help='Read an existing full run without loading SAM')
    arguments = parser.parse_args()
    root = find_project_root(arguments.project_root)
    if arguments.download_only:
        config = load_config(root / arguments.config)
        protocol(config)
        print(prepare_checkpoint(root / config['model']['checkpoint'], download=True))
        return
    if arguments.report_only:
        directory = arguments.report_only
    else:
        directory = run_sam_evaluation(root, arguments.config, splits=arguments.splits, device=arguments.device,
            download=arguments.download, limit=arguments.limit, final_evaluation=arguments.final_evaluation,
            progress=not arguments.quiet)
        print(directory)
        if arguments.limit is not None:
            print('Diagnostic output saved; excluded from the main comparison tables.')
            return
    config = load_config(root / arguments.config)
    for split in arguments.splits or config['evaluation']['splits']:
        result = report_sam(root, run_dir=directory, split=split, config_path=arguments.config)
        print(result['markdown'])
        print(plot_sam_metrics(result))
        if result['example_ids']:
            print(plot_sam_predictions(result))


if __name__ == '__main__':
    main()
