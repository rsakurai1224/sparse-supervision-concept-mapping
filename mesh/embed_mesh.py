#!/usr/bin/env python3
"""Embed MeSH preferred_term and definition separately (never concatenate).

Install: pip install numpy pandas openai tiktoken FlagEmbedding
Run from fugw/mesh:
  export OPENAI_API_KEY='...'
  python embed_mesh.py
  python embed_mesh.py --models bgem3 --device cuda:0

Outputs in embeddings/{openai,bgem3}/:
  preferred_term.npy, definition.npy: float32, L2-normalized, aligned to rows.tsv
  rows.tsv: cleaned input with source_row (zero-based data row before cleaning)
  metadata.json: settings, input fingerprint, versions and timestamp
  cache.sqlite: exact-text cache, committed after each successful batch
Same command resumes from cache; changed texts are computed individually.
OpenAI calls incur API charges. BGE-M3 weights are downloaded on first use.
No instructions are added to either field. Overlength inputs raise errors rather
than silently truncate. An index column from pandas to_csv is ignored.
"""
import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def load_rows(path):
    df = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    required = ['preferred_term', 'definition']
    if not set(required).issubset(df.columns):
        raise ValueError('Required TSV columns: preferred_term, definition')
    df = df[required].copy()
    df.insert(0, 'source_row', np.arange(len(df)))
    # Trim only outside whitespace; preserve case and internal punctuation.
    for col in required:
        df[col] = df[col].str.strip()
    df = df[(df.preferred_term != '') & (df.definition != '')]
    df = df.drop_duplicates(required).reset_index(drop=True)
    if df.empty:
        raise ValueError('No nonempty term/definition pairs')
    return df


def normalized(vecs, dim):
    a = np.asarray(vecs, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != dim or not np.isfinite(a).all():
        raise ValueError(f'Invalid embedding shape/values: {a.shape}; expected dim={dim}')
    norm = np.linalg.norm(a, axis=1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError('Zero-length embedding')
    return a / norm


def atomic_json(path, data):
    tmp = path.with_suffix('.json.part')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def run_model(df, args, kind):
    out = args.output / kind
    out.mkdir(parents=True, exist_ok=True)
    texts = list(dict.fromkeys(df.preferred_term.tolist() + df.definition.tolist()))
    if kind == 'openai':
        import tiktoken
        model_id, dim = 'text-embedding-3-small', 1536
        settings = dict(model=model_id, dimensions=dim, normalization='l2', instruction=None)
        tokenizer = tiktoken.encoding_for_model(model_id)
        lengths = [len(tokenizer.encode(t, disallowed_special=())) for t in texts]
        max_length = 8191  # conservative bound below the documented 8192
    else:
        # Set before importing HF/Transformers; their cache constants are initialized at import.
        os.environ['HF_HOME'] = str(args.hf_home)
        from transformers import AutoTokenizer
        model_id, dim = args.bge_model, 1024
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Fingerprint weights/config files from downloaded snapshot, including local models.
        from transformers.utils.hub import cached_file
        config = cached_file(model_id, 'config.json')
        commit = getattr(tokenizer, 'init_kwargs', {}).get('_commit_hash')
        # HF snapshot path carries the immutable revision even if tokenizer omits it.
        parts = Path(config).parts
        if 'snapshots' in parts:
            commit = parts[parts.index('snapshots') + 1]
        if not commit:
            local = Path(model_id)
            digest = hashlib.sha256()
            if not local.is_dir():
                raise ValueError('Cannot determine BGE model revision')
            for p in sorted(local.rglob('*')):
                if p.is_file():
                    digest.update(str(p.relative_to(local)).encode())
                    with p.open('rb') as f:
                        for chunk in iter(lambda: f.read(1048576), b''):
                            digest.update(chunk)
            commit = digest.hexdigest()
        settings = dict(model=model_id, revision=commit, dimensions=dim,
                        normalization='l2', instruction=None, fp16=args.fp16,
                        max_length=args.bge_max_length)
        lengths = []
        for start in range(0, len(texts), 512):
            tokenized = tokenizer(texts[start:start+512], truncation=False,
                                  padding=False, return_length=True)
            lengths.extend(tokenized['length'])
        max_length = args.bge_max_length
    for i, length in enumerate(lengths):
        if length > max_length:
            raise ValueError(f'{kind}: input #{i} has {length} tokens > {max_length}; '
                             'no truncation performed')
    config_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    db = sqlite3.connect(out / 'cache.sqlite')
    try:
        db.execute('CREATE TABLE IF NOT EXISTS vectors '
                   '(config TEXT, text TEXT, vector BLOB, PRIMARY KEY(config,text))')
        existing = {t for (t,) in db.execute('SELECT text FROM vectors WHERE config=?', (config_key,))}
        pending = [i for i,t in enumerate(texts) if t not in existing]
        logging.info('%s: %d unique texts; %d cached; %d pending',kind,len(texts),
                     len(texts)-len(pending),len(pending))
        if pending:
            if kind == 'openai':
                if not os.environ.get('OPENAI_API_KEY'):
                    raise ValueError('Set OPENAI_API_KEY for OpenAI embeddings')
                from openai import OpenAI
                client = OpenAI(max_retries=6, timeout=180)
            else:
                from FlagEmbedding import BGEM3FlagModel
                # Load the same snapshot used for token length validation.
                resolved_model = str(Path(config).parent) if 'snapshots' in parts else model_id
                model = BGEM3FlagModel(resolved_model, use_fp16=args.fp16, devices=args.device)
            cursor = 0
            while cursor < len(pending):
                ids, total = [], 0
                cap = args.openai_batch_size if kind == 'openai' else args.bge_batch_size
                while cursor < len(pending) and len(ids) < cap:
                    idx = pending[cursor]
                    if kind == 'openai' and ids and total + lengths[idx] > 250000:
                        break
                    ids.append(idx)
                    total += lengths[idx]
                    cursor += 1
                batch = [texts[i] for i in ids]
                if kind == 'openai':
                    response = client.embeddings.create(model=model_id, input=batch,
                                                        dimensions=dim, encoding_format='float')
                    data = sorted(response.data, key=lambda item: item.index)
                    if [x.index for x in data] != list(range(len(batch))):
                        raise ValueError('OpenAI response indices do not match batch')
                    vectors = [x.embedding for x in data]
                else:
                    vectors = model.encode(batch, batch_size=args.bge_batch_size,
                                           max_length=args.bge_max_length,
                                           return_dense=True, return_sparse=False,
                                           return_colbert_vecs=False)['dense_vecs']
                vectors = normalized(vectors, dim)
                if len(vectors) != len(batch):
                    raise ValueError('Wrong number of embedding vectors')
                with db:
                    db.executemany('INSERT OR REPLACE INTO vectors VALUES (?,?,?)',
                                   [(config_key,t,v.astype('<f4').tobytes())
                                    for t,v in zip(batch,vectors)])
                logging.info('%s: completed %d/%d pending texts',kind,cursor,len(pending))
        # Write arrays with bounded memory and atomic replacement.
        for column in ['preferred_term', 'definition']:
            target = out / (column + '.npy')
            tmp = target.with_suffix('.npy.part')
            a = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.float32, shape=(len(df), dim))
            for i,t in enumerate(df[column]):
                blob = db.execute('SELECT vector FROM vectors WHERE config=? AND text=?',
                                  (config_key,t)).fetchone()
                if blob is None:
                    raise RuntimeError('Incomplete cache')
                v = np.frombuffer(blob[0], dtype='<f4')
                if v.size != dim:
                    raise RuntimeError('Invalid cached vector dimension')
                a[i] = v
            a.flush()
            del a
            tmp.replace(target)
        rows = out / 'rows.tsv'
        tmp = rows.with_suffix('.tsv.part')
        df.to_csv(tmp, sep='\t', index=False)
        tmp.replace(rows)
        versions = {}
        for package in ['numpy','pandas','openai','tiktoken','FlagEmbedding','torch','transformers']:
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        atomic_json(out / 'metadata.json', dict(settings=settings, config_key=config_key,
                    rows=len(df), unique_texts=len(texts), input_file=str(args.input.resolve()),
                    input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                    rows_sha256=hashlib.sha256(rows.read_bytes()).hexdigest(),
                    created_at_utc=datetime.now(timezone.utc).isoformat(), versions=versions))
    finally:
        db.close()


def main():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', type=Path, default=here/'mesh2026_term_def.tsv')
    p.add_argument('--output', type=Path, default=here/'embeddings')
    p.add_argument('--models', nargs='+', choices=['openai','bgem3'], default=['openai','bgem3'])
    p.add_argument('--openai-batch-size', type=int, default=128)
    p.add_argument('--bge-batch-size', type=int, default=16)
    p.add_argument('--bge-max-length', type=int, default=8192)
    p.add_argument('--bge-model', default='BAAI/bge-m3', help='HF model ID or local model directory')
    p.add_argument('--hf-home', type=Path, default=Path('/media/NAS/cache/huggingface'),
                   help='Hugging Face cache root for BGE-M3')
    p.add_argument('--device', default='cuda:0', help='BGE device, e.g. cuda:0 or cpu')
    p.add_argument('--fp16', action='store_true', help='Use BGE FP16 (default: FP32)')
    a = p.parse_args()
    if not 1 <= a.openai_batch_size <= 2048 or a.bge_batch_size < 1:
        p.error('Invalid batch size')
    if not 2 <= a.bge_max_length <= 8192:
        p.error('BGE max length must be between 2 and 8192')
    if a.fp16 and a.device == 'cpu':
        p.error('Use FP32 on CPU (omit --fp16)')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    df = load_rows(a.input)
    logging.info('Loaded %d distinct nonempty term/definition pairs',len(df))
    for kind in dict.fromkeys(a.models):
        run_model(df,a,kind)


if __name__ == '__main__':
    main()
