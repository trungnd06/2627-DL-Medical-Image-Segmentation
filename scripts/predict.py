"""Predict an original-size mask and overlay for an RGB image, without ground truth."""

import argparse

from src.datasets.common import find_project_root
from src.inference import predict_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default='.')
    parser.add_argument('--image', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--checkpoint-sha256')
    parser.add_argument('--output-dir', default='results/predictions')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    print(predict_image(find_project_root(args.project_root), args.image, args.checkpoint,
                        output_dir=args.output_dir, device=args.device,
                        checkpoint_sha256=args.checkpoint_sha256))


if __name__ == '__main__':
    main()
