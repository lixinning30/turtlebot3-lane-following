"""Export a training checkpoint for the ROS 2 follower."""
import argparse
from pathlib import Path

import torch

from .train import save_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    deploy = {key: state[key] for key in ('model', 'classes', 'size', 'epoch', 'metrics')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(args.output, deploy)
    print(f'Exported epoch {deploy["epoch"]} to {args.output}')


if __name__ == '__main__':
    main()
