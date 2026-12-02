"""Install the published trained tensors in the current GSD checkpoint format.

This is a one-time installation step. The model loader accepts current parameter
names only. GE-IPA uses Rv; these tensors have not been retrained for that change.
"""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import torch

RELEASE = 'https://github.com/DaiMengzhe/ChordFlow/releases/download/v1.0.0'
SOURCES = {
    'ChordFlow': '8db99599ccdb3ebd33f17f1d2417a1b25f55515909518f4e873317c31c68fa49',
    'InduceFlow': '95c6a43abc23875338df4ac557ef979ce6f5e45e81ac083a29628f389616b2d1',
}


def install(source, destination, expected_sha256):
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f'Published checkpoint checksum does not match: {source.name}')
    weights = torch.load(source, map_location='cpu', weights_only=True)
    current = {key.replace('.aatypes_recovery.', '.gsd.'): value for key, value in weights.items()}
    if len(current) != len(weights) or not any('.gsd.' in key for key in current):
        raise ValueError('Unexpected checkpoint parameter layout')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    torch.save(current, temporary)
    check = torch.load(temporary, map_location='cpu', weights_only=True)
    if check.keys() != current.keys() or any(not torch.equal(check[k], v) for k, v in current.items()):
        raise RuntimeError('Checkpoint verification failed')
    temporary.replace(destination)
    print(f'Installed {destination}: {len(current)} tensors; values unchanged.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('ckpt'))
    parser.add_argument('--source-dir', type=Path, help='Use already downloaded v1.0.0 source files')
    args = parser.parse_args()
    source_dir = args.source_dir or args.output_dir / 'download-cache'
    source_dir.mkdir(parents=True, exist_ok=True)
    for name, checksum in SOURCES.items():
        source = source_dir / f'{name}.ckpt'
        if not source.exists():
            if args.source_dir:
                raise FileNotFoundError(source)
            partial = source.with_suffix('.download')
            with urlopen(f'{RELEASE}/{name}.ckpt', timeout=120) as response, partial.open('wb') as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            partial.replace(source)
        destination = args.output_dir / f'{name}.ckpt'
        if source.resolve() == destination.resolve():
            raise ValueError('Source and output directories must differ')
        install(source, destination, checksum)


if __name__ == '__main__':
    main()
