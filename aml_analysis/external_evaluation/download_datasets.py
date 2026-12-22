#!/usr/bin/env python3
"""Download GSE124413 metadata and the supplementary EPIC beta matrix."""
import argparse
from pathlib import Path
from gse124413 import BASE, download

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=BASE / 'raw')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    download(args.data_dir, args.force)
