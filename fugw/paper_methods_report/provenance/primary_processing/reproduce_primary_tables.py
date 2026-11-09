#!/usr/bin/env python3
"""Reconstruct mapping vocabularies and GWAS rows; audit against archived inputs.
Requires pandas and numpy. Run from any directory; --data-dir is the parent data/.
Does not reconstruct Informa development-status scores, which are unused here.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    data, out = args.data_dir, args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[3]
    names = ['Informa Pharma Consulting Tohoku University PP data pull .csv',
             'gProfiler_hsapiens_2025-8-27 13-08-36.csv',
             'gwas_catalog_v1.0.2-associations_e112_r2024-06-17.tsv',
             'informa_gene_trait20251212_final.tsv',
             'informa_gene_trait20260715_final.tsv',
             'gwas_catalog_gene_trait20250828_final.tsv', 'trait_dic.tsv',
             'trait_nt/Informa_index.csv', 'trait_nt/GWAScatalog_index.csv']
    report = {'inputs': {name: {'sha256': digest(data / name),
                                'bytes': (data / name).stat().st_size} for name in names},
              'pandas': pd.__version__, 'numpy': np.__version__}
    raw = pd.read_csv(data / names[0], low_memory=False)
    a = raw[['Drug Disease', 'Target Entrez Gene ID', 'Global Status']].drop_duplicates()
    a = a.dropna(subset=['Drug Disease', 'Target Entrez Gene ID'])
    for col in ['Drug Disease', 'Target Entrez Gene ID']:
        a = a.assign(**{col: a[col].str.split('\n')}).explode(col)
    a = a.drop_duplicates()
    conversion = pd.read_csv(data / names[1])[['initial_alias', 'name']]
    conversion.columns = ['Target Entrez Gene ID', 'gene']
    a = a.merge(conversion, on='Target Entrez Gene ID', how='inner')
    pairs = a.rename(columns={'Drug Disease': 'trait'})[['trait', 'gene']]
    pairs = pairs.dropna().drop_duplicates().sort_values(['trait', 'gene']).reset_index(drop=True)
    for name in names[3:5]:
        archived = pd.read_csv(data / name, sep='\t')
        pd.testing.assert_frame_equal(pairs, archived[['trait', 'gene']].sort_values(
            ['trait', 'gene']).reset_index(drop=True))
    pairs.to_csv(out / 'informa_gene_trait_pairs.tsv', sep='\t', index=False)
    report['Informa'] = {'raw_rows': len(raw), 'gene_trait_pairs': len(pairs),
                        'traits': int(pairs.trait.nunique()),
                        'status_num_reconstructed': False}
    raw = pd.read_csv(data / names[2], sep='\t', low_memory=False)
    a = raw[['MAPPED_TRAIT', 'MAPPED_GENE', 'PVALUE_MLOG']].drop_duplicates()
    a = a[a.MAPPED_GENE.str.contains(' - ') == False]
    a = a.dropna(subset=['MAPPED_TRAIT', 'MAPPED_GENE'])
    for sep in ['; ', ', ']:
        a = a.assign(MAPPED_GENE=a.MAPPED_GENE.str.split(sep)).explode('MAPPED_GENE')
    a['PVALUE_MLOG'] = a.PVALUE_MLOG / 8
    a = a.rename(columns={'MAPPED_TRAIT': 'trait', 'MAPPED_GENE': 'gene',
                          'PVALUE_MLOG': 'weight'}).reset_index(drop=True)
    a['source'] = 'gwas_catalog'
    archived = pd.read_csv(data / names[5], sep='\t')
    pd.testing.assert_frame_equal(a.drop(columns='weight'), archived.drop(columns='weight'))
    np.testing.assert_allclose(a.weight, archived.weight, rtol=1e-12, atol=1e-12, equal_nan=True)
    a.to_csv(out / 'gwas_gene_trait.tsv', sep='\t', index=False)
    report['GWAScatalog'] = {'raw_rows': len(raw), 'derived_rows': len(a),
                            'traits': int(a.trait.nunique()),
                            'max_weight_absolute_difference': float((a.weight-archived.weight).abs().max())}
    global_dic = pd.read_csv(data / 'trait_dic.tsv', sep='\t', header=None)
    for name, terms in [('Informa', set(pairs.trait)), ('GWAScatalog', set(a.trait))]:
        # Preserve historical global IDs and dictionary order rather than reindexing.
        dictionary = global_dic[global_dic[1].isin(terms)].reset_index(drop=True)
        historical = pd.read_csv(root / 'informa_gwascatalog/input' / f'{name}_trait_dic.tsv',
                                 sep='\t', header=None)
        pd.testing.assert_frame_equal(dictionary, historical)
        indices = pd.read_csv(data / f'trait_nt/{name}_index.csv', header=None)[0]
        assert dictionary[0].tolist() == indices.tolist()
        dictionary.to_csv(out / f'{name}_trait_dic.tsv', sep='\t', index=False, header=False)
        report[name]['dictionary_rows_and_order_verified'] = True
    (out / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
