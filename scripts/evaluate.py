"""Step 9: lock protocol, train missing seeds, infer final splits or rebuild reports."""

import argparse

from src.datasets.common import find_project_root
from src.evaluation_protocol import freeze_protocol, load_protocol, train_missing_seeds, training_plan
from src.final_evaluation import evaluate_final, evaluate_final_sam
from src.final_reporting import (
    GROUPS, final_findings, final_report, plot_final_curves, plot_final_examples,
    plot_final_size_groups, plot_final_summary,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('lock', 'plan', 'train-missing', 'evaluate', 'sam', 'report'))
    parser.add_argument('--project-root', default='.')
    parser.add_argument('--config', default='configs/final_evaluation.yaml')
    parser.add_argument('--models', nargs='+', choices=('M1', 'M2', 'M3', 'A1', 'L1', 'L2', 'L3'))
    args = parser.parse_args()
    root = find_project_root(args.project_root)
    if args.action == 'lock':
        print('Locked:', freeze_protocol(root, args.config)['lock_id'])
    elif args.action == 'plan':
        print(training_plan(root, load_protocol(root, args.config)))
    elif args.action == 'train-missing':
        print(train_missing_seeds(root, config_path=args.config, models=args.models))
    elif args.action == 'evaluate':
        print(evaluate_final(root, args.config, models=args.models))
    elif args.action == 'sam':
        print(evaluate_final_sam(root, args.config))
    else:
        report = final_report(root, args.config)
        print(report['markdown'])
        print(final_findings(report))
        if report['aggregate']:
            print(plot_final_summary(report))
            print(plot_final_size_groups(report))
        print(plot_final_curves(root, report['lock']))
        for split in report['lock']['plan']['splits']:
            for group in GROUPS:
                path = plot_final_examples(root, report, split, group)
                if path is not None:
                    print(path)


if __name__ == '__main__':
    main()
