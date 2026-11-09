"""Generate synthetic IMU for installation checks; not an accuracy benchmark."""
import argparse
from pathlib import Path

import torch


def make_example(directory, frames=90):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(20261109)
    # Small independent noise avoids classifying constant synthetic input as a transport outage.
    acc = .03 * torch.randn(frames, 10, 3, generator=generator)
    rot = torch.eye(3).repeat(frames, 10, 1, 1)
    for name, value in (('acc.pt', acc), ('rot.pt', rot)):
        with (directory / name).open('xb') as stream:
            torch.save(value, stream)
    (directory / 'SYNTHETIC.txt').write_text(
        'Synthetic 30 Hz installation input. Identity orientations and seeded acceleration noise.\n'
        'No ground truth; do not use to assess pose or translation accuracy.\n', encoding='utf-8')
    return acc, rot


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'data/example')
    args = parser.parse_args()
    make_example(args.output)
    print('Created synthetic example:', args.output)
