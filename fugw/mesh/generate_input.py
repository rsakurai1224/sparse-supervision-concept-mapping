#!/usr/bin/env python3
"""Generate FUGW inputs from cached OpenAI term/definition embeddings.

Run from fugw/mesh:
  python generate_input.py
  python generate_input.py --embedding-dir openai --output-dir input

Reads preferred_term.npy and definition.npy; makes no API calls.
index_*.csv contains zero-based embedding row indices (rows.tsv order),
not source_row values from the original TSV. dist_*.csv preserves the original
script's dot-product similarity convention, despite its 'dist' filename.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 52
FILENAMES = ['truepairs1_0', 'truepairs0_8', 'truepairs0_6',
             'truepairs0_4', 'truepairs0_2']
SOURCE_GROUPS = [0, 2, 4, 6, 8]
TARGET_GROUPS = [[0, 2, 4, 6, 8], [0, 2, 4, 6, 7],
                 [0, 2, 4, 5, 7], [0, 2, 3, 5, 7], [0, 1, 3, 5, 7]]


def validate_array(path):
    a = np.load(path, mmap_mode='r', allow_pickle=False)
    if a.ndim != 2 or not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f'{path}: expected a 2D floating-point embedding array')
    if not a.shape[1]:
        raise ValueError(f'{path}: empty embedding dimension')
    for start in range(0, len(a), 4096):
        if not np.isfinite(a[start:start + 4096]).all():
            raise ValueError(f'{path}: non-finite embedding values')
    return a


def write_inputs(output, side, name, ids, embeddings, block_rows):
    prefix = f'{side}_{name}.csv'
    pd.DataFrame(ids).to_csv(output / ('index_' + prefix), index=False, header=False)
    features = np.asarray(embeddings[ids], dtype=np.float32)
    pd.DataFrame(features).to_csv(output / ('feat_' + prefix), index=False, header=False)
    # Stream similarity rows to avoid keeping a full N x N matrix in RAM.
    target = output / ('dist_' + prefix)
    temporary = target.with_suffix('.csv.part')
    with temporary.open('w', encoding='utf-8', newline='') as f:
        for start in range(0, len(ids), block_rows):
            similarities = features[start:start + block_rows] @ features.T
            pd.DataFrame(similarities).to_csv(f, index=False, header=False)
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-r', '--random_seed', '--random-seed', type=int, default=RANDOM_SEED)
    parser.add_argument('--embedding-dir', type=Path, default=Path('embeddings/openai'),
                        help='Directory containing the two OpenAI NPY files')
    parser.add_argument('--output-dir', type=Path, default=Path('input'))
    parser.add_argument('--block-rows', type=int, default=256)
    args = parser.parse_args()
    if args.block_rows < 1:
        parser.error('--block-rows must be positive')
    terms = validate_array(args.embedding_dir / 'preferred_term.npy')
    definitions = validate_array(args.embedding_dir / 'definition.npy')
    if terms.shape != definitions.shape:
        raise ValueError(f'Term/definition shapes must match: {terms.shape}, {definitions.shape}')
    if len(terms) < 10:
        raise ValueError('At least 10 aligned rows are required for the ten-group split')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Match the original pandas sample order and shuffle both arrays by ROW.
    order = pd.Series(np.arange(len(terms))).sample(
        frac=1, random_state=args.random_seed).to_numpy()
    groups = np.array_split(order, 10)
    source_ids = np.concatenate([groups[j] for j in SOURCE_GROUPS])
    for name, target_groups in zip(FILENAMES, TARGET_GROUPS):
        target_ids = np.concatenate([groups[j] for j in target_groups])
        write_inputs(args.output_dir, 'source', name, source_ids, terms, args.block_rows)
        write_inputs(args.output_dir, 'target', name, target_ids, definitions, args.block_rows)
        overlap = len(np.intersect1d(source_ids, target_ids))
        print(f'{name}: source={len(source_ids)}, target={len(target_ids)}, '
              f'shared={overlap}, shared/source={overlap / len(source_ids):.6f}, '
              f'shared/target={overlap / len(target_ids):.6f}')
    print(f'Done! Outputs: {args.output_dir.resolve()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
