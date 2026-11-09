#!/usr/bin/env python3
"""Embed the shared simulation text inventory with configurable real models.
Network/model inference occurs only when this entry point is explicitly run.
Each text is cached separately; API batches completed before interruption survive.
"""
from pathlib import Path
import argparse,hashlib,json,os,sqlite3
from importlib.metadata import version,PackageNotFoundError
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent

def atomic_json(path,value):
    temp=path.with_suffix(path.suffix+".part")
    temp.write_text(json.dumps(value,indent=2)+"\n")
    temp.replace(path)

def identity(config,max_length):
    return hashlib.sha256(json.dumps(dict(config=config,max_length=max_length,normalize='row_l2',version=1),sort_keys=True).encode()).hexdigest()

def resolve_snapshot(config, cache_dir, revision, local_only):
    """Reuse complete local weights from existing project pipeline caches first."""
    from huggingface_hub import snapshot_download
    candidates=[Path(cache_dir),Path('/data1/huggingface/hubhub'),Path('/media/NAS/cache/huggingface/hub')]
    home=os.environ.get('HF_HOME')
    if home:candidates += [Path(home)/'hub',Path(home)/'hubhub']
    name='models--'+config['model_id'].replace('/','--')
    for cache in dict.fromkeys(candidates):
        model=cache/name
        reference=revision or 'main'
        ref=model/'refs'/reference
        commit=ref.read_text().strip() if ref.is_file() else reference
        snapshot=model/'snapshots'/commit
        weights=any((snapshot/f).is_file() for f in ['model.safetensors','pytorch_model.bin','model.safetensors.index.json','pytorch_model.bin.index.json'])
        if weights and (snapshot/'config.json').is_file():return str(snapshot.resolve())
    return snapshot_download(config['model_id'],revision=revision,local_files_only=local_only,
        cache_dir=str(cache_dir),allow_patterns=['*.json','*.txt','*.model','*.safetensors','*.bin','*.pt','*.py'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--design-dir',type=Path,default=BASE/'design');p.add_argument('--output-dir',type=Path,default=BASE/'embeddings');p.add_argument('--registry',type=Path,default=BASE/'config/models.json');p.add_argument('--models',nargs='+');p.add_argument('--device',default='cpu');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--max-length',type=int,default=512);p.add_argument('--local-files-only',action='store_true');p.add_argument('--trust-remote-code',action='store_true');p.add_argument('--hf-cache-dir',type=Path,default=BASE/'cache/huggingface/hub');p.add_argument('--num-threads',type=int,default=2)
    a=p.parse_args()
    import torch
    if a.num_threads<1:p.error('num-threads must be positive')
    torch.set_num_threads(a.num_threads)
    torch.set_num_interop_threads(1)
    registry=json.loads(a.registry.read_text());names=a.models or list(registry)
    if set(names)-set(registry):p.error(f'Unknown models: {set(names)-set(registry)}')
    if a.batch_size<1 or a.max_length<1:p.error('Invalid batch size/length')
    texts=pd.read_csv(a.design_dir/'texts.tsv',sep='\t',keep_default_na=False)
    assert texts.text_key.is_unique
    for alias in names:
        config=registry[alias];directory=a.output_dir/alias;directory.mkdir(parents=True,exist_ok=True)
        key=identity(config,a.max_length);db=sqlite3.connect(directory/'cache.sqlite')
        db.execute('CREATE TABLE IF NOT EXISTS embeddings (identity TEXT, text_key TEXT, vector BLOB, PRIMARY KEY(identity,text_key))')
        cached={r[0]:np.frombuffer(r[1],dtype=np.float32).copy() for r in db.execute('SELECT text_key,vector FROM embeddings WHERE identity=?',(key,))}
        pending=texts[~texts.text_key.isin(cached)]
        metadata=dict(alias=alias,config=config,identity=key,max_length=a.max_length,normalization='row_l2',n_texts=len(texts),source='simulation design texts only; no IDs',device=a.device)
        # Freeze the resolved snapshot for subsequent resumes of an unpinned registry.
        old=directory/'metadata.json';previous=json.loads(old.read_text()) if old.exists() else {}
        if previous and previous['identity']!=key:p.error(f'{alias}: config changed; choose a fresh output directory')
        if config['backend']=='openai':
            metadata['service']='OpenAI API';metadata['snapshot_revision']=None
            if len(pending):
                from openai import OpenAI
                client=OpenAI(max_retries=6,timeout=180)
                def encode(batch):
                    kwargs=dict(model=config['model_id'],input=batch,encoding_format='float')
                    if config.get('dimensions'):kwargs['dimensions']=config['dimensions']
                    response=client.embeddings.create(**kwargs)
                    ordered=sorted(response.data,key=lambda z:z.index)
                    if [item.index for item in ordered]!=list(range(len(batch))):raise ValueError('OpenAI response indices do not match input')
                    return np.asarray([item.embedding for item in ordered],dtype=np.float32)
        else:
            from huggingface_hub import snapshot_download
            revision=previous.get('resolved_revision') or config.get('revision')
            if len(pending):
                snapshot=resolve_snapshot(config,a.hf_cache_dir,revision,a.local_files_only)
                metadata.update(snapshot_path=str(snapshot),resolved_revision=Path(snapshot).name)
                backend=config['backend']
                if backend=='sentence_transformer':
                    from sentence_transformers import SentenceTransformer
                    model=SentenceTransformer(snapshot,device=a.device,trust_remote_code=a.trust_remote_code)
                    model.max_seq_length=a.max_length
                    metadata['default_prompt_name']=getattr(model,'default_prompt_name',None)
                    prefix=config.get('input_prefix','')
                    if not isinstance(prefix,str):raise ValueError('input_prefix must be a string')
                    metadata['input_prefix']=prefix
                    def encode(batch):return model.encode([prefix+t for t in batch],batch_size=a.batch_size,normalize_embeddings=True,show_progress_bar=False)
                elif backend=='bge_m3':
                    from FlagEmbedding import BGEM3FlagModel
                    model=BGEM3FlagModel(snapshot,use_fp16=False,devices=[a.device])
                    def encode(batch):return model.encode(batch,batch_size=a.batch_size,max_length=a.max_length,return_dense=True,return_sparse=False,return_colbert_vecs=False)['dense_vecs']
                elif backend=='transformers_last4':
                    import torch
                    from transformers import AutoTokenizer,AutoModel
                    tokenizer=AutoTokenizer.from_pretrained(snapshot,trust_remote_code=a.trust_remote_code)
                    model=AutoModel.from_pretrained(snapshot,trust_remote_code=a.trust_remote_code).to(a.device).eval()
                    def encode(batch):
                        token=tokenizer(batch,padding=True,truncation=True,max_length=a.max_length,return_tensors='pt').to(a.device)
                        with torch.inference_mode():
                            out=model(**token,output_hidden_states=True)
                            hidden=torch.stack(out.hidden_states[-4:]).mean(0)
                            mask=token.attention_mask.unsqueeze(-1)
                            return ((hidden*mask).sum(1)/mask.sum(1)).cpu().numpy()
                else:raise ValueError(f'Unknown backend: {backend}')
            elif previous:metadata.update(previous)
        metadata['library_versions']={}
        for package in ['numpy','torch','transformers','sentence-transformers','FlagEmbedding','openai','huggingface-hub']:
            try:metadata['library_versions'][package]=version(package)
            except PackageNotFoundError:pass
        # Write resolved revision before inference, so interrupted resumes use the same snapshot.
        atomic_json(old,metadata)
        for start in range(0,len(pending),a.batch_size):
            batch=pending.iloc[start:start+a.batch_size]
            values=np.asarray(encode(batch.text.tolist()),dtype=np.float32)
            if values.ndim!=2 or len(values)!=len(batch) or not np.isfinite(values).all():raise ValueError('Invalid embeddings')
            norms=np.linalg.norm(values,axis=1,keepdims=True)
            if (norms<=0).any():raise ValueError('Zero embedding')
            values=values/norms
            for text_key,vector in zip(batch.text_key,values):
                db.execute('INSERT OR REPLACE INTO embeddings VALUES (?,?,?)',(key,text_key,vector.tobytes()));cached[text_key]=vector
            db.commit();print(f'{alias}: {min(start+a.batch_size,len(pending))}/{len(pending)} uncached texts',flush=True)
        matrix=np.stack([cached[k] for k in texts.text_key])
        export=directory/'embeddings.npz'
        unchanged=False
        if export.exists():
            try:
                with np.load(export,allow_pickle=False) as existing:
                    unchanged=(np.array_equal(existing['text_keys'],texts.text_key.to_numpy(dtype=str)) and np.array_equal(existing['vectors'],matrix))
            except (OSError,ValueError,EOFError):pass
        if not unchanged:
            temporary=directory/'embeddings.npz.part'
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,text_keys=texts.text_key.to_numpy(dtype=str),vectors=matrix)
            temporary.replace(export)
        db.close();metadata.update(n_texts=len(texts),dimensions=matrix.shape[1]);atomic_json(old,metadata)
        print(f'Saved {alias}: {matrix.shape}',flush=True)
if __name__=='__main__':main()
