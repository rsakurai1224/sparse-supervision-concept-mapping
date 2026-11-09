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
OpenAI defaults to discounted Batch API: submit, then rerun later to collect.
Same command resumes saved jobs/cache without resubmitting active inputs.
Use --openai-mode sync only for immediate results at standard pricing.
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
import uuid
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


def openai_batches(client, db, out, key, texts, lengths, args, model_id, dim):
    """Submit once, collect on rerun. Persist exact text mapping for changed inputs."""
    directory = out / 'batch_jobs' / key
    directory.mkdir(parents=True, exist_ok=True)
    terminal = {'completed', 'failed', 'expired', 'cancelled'}
    active_texts = set()
    failures = []
    for path in sorted(directory.glob('*.json')):
        state = json.loads(path.read_text())
        if state.get('collected'):
            continue
        if not state.get('batch_id'):
            raise RuntimeError(f'Uncertain submission in {path}. Check OpenAI Batch dashboard; '
                               'record batch_id there before rerunning to avoid duplicate charges.')
        job = client.batches.retrieve(state['batch_id'])
        state['status'] = job.status
        logging.info('Batch %s: %s', job.id, job.status)
        if job.status not in terminal:
            active_texts.update(t for batch in state['requests'].values() for t in batch)
            atomic_json(path, state)
            continue
        successful = set()
        if job.output_file_id:
            content = client.files.content(job.output_file_id).text
            for line in content.splitlines():
                result = json.loads(line)
                cid = result['custom_id']
                response = result.get('response') or {}
                if response.get('status_code') != 200:
                    continue
                batch = state['requests'][cid]
                data = sorted(response['body']['data'], key=lambda x: x['index'])
                if [x['index'] for x in data] != list(range(len(batch))):
                    raise ValueError('Batch output indices mismatch')
                vecs = normalized([x['embedding'] for x in data], dim)
                with db:
                    db.executemany('INSERT OR REPLACE INTO vectors VALUES (?,?,?)',
                                   [(key,t,v.astype('<f4').tobytes()) for t,v in zip(batch,vecs)])
                successful.add(cid)
        if job.error_file_id:
            (directory / (job.id + '.errors.jsonl')).write_text(
                client.files.content(job.error_file_id).text, encoding='utf-8')
        state['collected'] = True
        state['failed_requests'] = [cid for cid in state['requests'] if cid not in successful]
        atomic_json(path, state)
    for path in directory.glob('*.json'):
        state = json.loads(path.read_text())
        for cid in state.get('failed_requests', []):
            failures.extend(state['requests'][cid])
    existing = {t for (t,) in db.execute('SELECT text FROM vectors WHERE config=?', (key,))}
    pending = [i for i,t in enumerate(texts) if t not in existing and t not in active_texts]
    if not args.retry_failed:
        failed_set = set(failures)
        pending = [i for i in pending if texts[i] not in failed_set]
    # <=50,000 embedding inputs, <=190MB JSONL per job, <=250k tokens/request.
    while pending:
        requests, lines, count, size = {}, [], 0, 0
        while pending and count < args.openai_job_inputs:
            ids, tokens = [], 0
            for idx in pending[:min(args.openai_batch_size, args.openai_job_inputs-count)]:
                if ids and tokens + lengths[idx] > 250000:
                    break
                ids.append(idx)
                tokens += lengths[idx]
            cid = f'req-{len(lines):06d}'
            batch = [texts[i] for i in ids]
            line = json.dumps(dict(custom_id=cid, method='POST', url='/v1/embeddings',
                                  body=dict(model=model_id, input=batch, dimensions=dim,
                                            encoding_format='float')), ensure_ascii=False) + '\n'
            nbytes = len(line.encode('utf-8'))
            if lines and size + nbytes > 190_000_000:
                break
            requests[cid] = batch
            lines.append(line)
            size += nbytes
            count += len(ids)
            del pending[:len(ids)]
        name = uuid.uuid4().hex
        input_path = directory / (name + '.jsonl')
        input_path.write_text(''.join(lines), encoding='utf-8')
        path = directory / (name + '.json')
        state = dict(requests=requests, status='uploading', batch_id=None)
        atomic_json(path, state)
        with input_path.open('rb') as f:
            uploaded = client.files.create(file=f, purpose='batch')
        state['input_file_id'] = uploaded.id
        atomic_json(path, state)
        # Disable automatic retries on paid job creation; uncertain submission needs reconciliation.
        job = client.with_options(max_retries=0).batches.create(
            input_file_id=uploaded.id, endpoint='/v1/embeddings', completion_window='24h',
            metadata={'mesh_submission': name})
        state.update(batch_id=job.id, status=job.status)
        atomic_json(path, state)
        active_texts.update(t for batch in requests.values() for t in batch)
        logging.info('Submitted %s: %d inputs, %d characters', job.id, count,
                     sum(len(t) for batch in requests.values() for t in batch))
    existing = {t for (t,) in db.execute('SELECT text FROM vectors WHERE config=?', (key,))}
    missing = sum(t not in existing for t in texts)
    if missing:
        logging.info('%d texts incomplete. Rerun the same command later to collect results; '
                     'failed requests require --retry-failed. No NPY export yet.', missing)
        return False
    return True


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
        cache_dir = args.hf_home / 'hub'
        os.environ['HF_HUB_CACHE'] = str(cache_dir)
        os.environ['HUGGINGFACE_HUB_CACHE'] = str(cache_dir)
        from huggingface_hub import snapshot_download
        model_id, dim = args.bge_model, 1024
        if Path(model_id).is_dir():
            resolved_model = model_id
        else:
            resolved_model = snapshot_download(
                repo_id=model_id, cache_dir=str(cache_dir), revision=args.bge_revision,
                allow_patterns=['*.json', '*.txt', '*.model', '*.safetensors', '*.bin'],
                force_download=args.bge_force_download)
        if not any((Path(resolved_model)/f).is_file() for f in
                   ['model.safetensors', 'pytorch_model.bin',
                    'model.safetensors.index.json', 'pytorch_model.bin.index.json']):
            raise OSError(f'No model weights in {resolved_model}. '
                          'Use --bge-force-download for a remote model or a complete local model.')
        from transformers import AutoTokenizer
        model_id, dim = args.bge_model, 1024
        tokenizer = AutoTokenizer.from_pretrained(resolved_model, local_files_only=True)
        # Fingerprint weights/config files from downloaded snapshot, including local models.
        from transformers.utils.hub import cached_file
        config = cached_file(resolved_model, 'config.json', local_files_only=True)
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
                # resolved_model includes downloaded weights, not just tokenizer/config
                model = BGEM3FlagModel(resolved_model, use_fp16=args.fp16, devices=args.device)
            if kind == 'openai' and args.openai_mode == 'batch':
                if not openai_batches(client, db, out, config_key, texts, lengths, args, model_id, dim):
                    return
                pending = []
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
    p.add_argument('--openai-mode', choices=['batch','sync'], default='batch')
    p.add_argument('--openai-job-inputs', type=int, default=10000,
                   help='Inputs per paid batch job (max 50000); lower for account queue limits')
    p.add_argument('--retry-failed', action='store_true', help='Resubmit failed/expired inputs only')
    p.add_argument('--bge-revision', default='main')
    p.add_argument('--bge-force-download', action='store_true')
    p.add_argument('--openai-batch-size', type=int, default=128)
    p.add_argument('--bge-batch-size', type=int, default=16)
    p.add_argument('--bge-max-length', type=int, default=8192)
    p.add_argument('--bge-model', default='BAAI/bge-m3', help='HF model ID or local model directory')
    p.add_argument('--hf-home', type=Path, default=Path('/media/NAS/cache/huggingface'),
                   help='Hugging Face cache root for BGE-M3')
    p.add_argument('--device', default='cuda:0', help='BGE device, e.g. cuda:0 or cpu')
    p.add_argument('--fp16', action='store_true', help='Use BGE FP16 (default: FP32)')
    a = p.parse_args()
    if not 1 <= a.openai_job_inputs <= 50000:
        p.error('OpenAI job inputs must be 1..50000')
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
