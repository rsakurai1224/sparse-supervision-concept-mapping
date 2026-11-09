"""Prepare MeSH CODER-English embeddings and mappings for the comparison.

Requires a verified local snapshot of GanjinZero/UMLSBert_ENG. No API calls.
Run embed, inputs, mappings, then compare_additional_embeddings.py --model umlsbert.
"""
from pathlib import Path
import argparse,hashlib,json,os,sqlite3,subprocess,sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def embed(args):
    import torch
    from transformers import AutoModel,AutoTokenizer
    if args.model_dir is None:raise SystemExit('--model-dir must point to a verified CODER English snapshot')
    snapshot=args.model_dir.resolve()
    config=json.loads((snapshot/'config.json').read_text())
    weight_files=[p for p in snapshot.iterdir() if p.suffix in ['.bin','.safetensors']]
    if not weight_files:raise SystemExit('No local model weights found')
    out=BASE/'embeddings/umlsbert';out.mkdir(parents=True,exist_ok=True)
    rows=pd.read_csv(BASE/'embeddings/openai/rows.tsv',sep='\t',keep_default_na=False)
    # Preserve the exact cleaned MeSH inventory and order used by both prior models.
    texts=list(dict.fromkeys(rows.preferred_term.tolist()+rows.definition.tolist()))
    settings=dict(model_id='GanjinZero/UMLSBert_ENG',local_snapshot=str(snapshot),
        source_file_sha256={p.name:sha(p) for p in [snapshot/'config.json',*weight_files]},
        rows_sha256=sha(BASE/'embeddings/openai/rows.tsv'),max_length=512,
        pooling='last four hidden layers averaged, attention-mask mean pooling; row L2 normalized',
        dtype='float32',no_instruction=True,source_rows=len(rows))
    metadata=out/'metadata.json'
    if metadata.exists():assert json.loads(metadata.read_text())['settings']==settings
    metadata.write_text(json.dumps(dict(settings=settings,status='running'),indent=2))
    torch.set_num_threads(args.threads)
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    model=AutoModel.from_pretrained(snapshot,local_files_only=True).eval().to(args.device)
    # A locally cached different UMLSBert model must not silently replace CODER.
    state_files=[p for p in weight_files if p.name=='pytorch_model.bin']
    if state_files:
        state=torch.load(state_files[0],map_location='cpu',weights_only=True)
        if any('tui_type_embeddings' in k for k in state):
            raise SystemExit('Checkpoint has semantic-type embedding weights; verify identity. Refusing to label it CODER English.')
        del state
    db=sqlite3.connect(out/'cache.sqlite')
    db.execute('CREATE TABLE IF NOT EXISTS embeddings (text TEXT PRIMARY KEY, vector BLOB)')
    cached={r[0] for r in db.execute('SELECT text FROM embeddings')}
    pending=[t for t in texts if t not in cached]
    # Sorting by length reduces padding without changing exported row order.
    pending.sort(key=len)
    for start in range(0,len(pending),args.batch_size):
        batch=pending[start:start+args.batch_size]
        token=tokenizer(batch,padding=True,truncation=True,max_length=512,return_tensors='pt').to(args.device)
        with torch.inference_mode():
            result=model(**token,output_hidden_states=True)
            hidden=torch.stack(result.hidden_states[-4:]).mean(0)
            mask=token.attention_mask.unsqueeze(-1)
            values=((hidden*mask).sum(1)/mask.sum(1)).cpu().numpy().astype(np.float32)
        assert np.isfinite(values).all()
        values/=np.linalg.norm(values,axis=1,keepdims=True)
        db.executemany('INSERT INTO embeddings VALUES (?,?)',[(t,v.tobytes()) for t,v in zip(batch,values)])
        db.commit();print(f'umlsbert embeddings: {min(start+args.batch_size,len(pending))}/{len(pending)}',flush=True)
    vectors={t:np.frombuffer(v,dtype=np.float32) for t,v in db.execute('SELECT text,vector FROM embeddings')}
    for column in ['preferred_term','definition']:
        np.save(out/f'{column}.npy',np.stack([vectors[t] for t in rows[column]]),allow_pickle=False)
    (out/'rows.tsv').write_bytes((BASE/'embeddings/openai/rows.tsv').read_bytes())
    db.close();metadata.write_text(json.dumps(dict(settings=settings,status='completed',unique_texts=len(texts),tokenizer_lowercase=getattr(tokenizer,'do_lower_case',None)),indent=2))


def mapping_jobs():
    from itertools import product
    return list(product([0,.1,.5,.9],[1,10,50],[.001,.0001,.00001],
                        ['0_2','0_4','0_6','0_8','1_0']))


def mappings(args):
    from concurrent.futures import ThreadPoolExecutor
    from queue import Queue, Empty
    from threading import Lock, Event
    inp=BASE/'input/umlsbert';out=BASE/'output/umlsbert'
    logs=BASE/'embedding_comparison/umlsbert/mapping_logs';logs.mkdir(parents=True,exist_ok=True)
    gpus=(args.gpus if args.gpus is not None else ['1','2','3']) if args.device.startswith('cuda') else [None]
    if len(set(gpus)) != len(gpus):raise ValueError('GPU IDs must be unique')
    pending=Queue()
    for job in mapping_jobs():pending.put(job)
    lock=Lock();failed=Event();states={};errors=[]

    def record(key,state,gpu,error=None,checksum=None):
        with lock:
            states[key]=dict(state=state,gpu=gpu,error=error,csv_sha256=checksum)
            value=dict(status='running',updated_at_utc=datetime.now(timezone.utc).isoformat(),
                gpu_pool=gpus,jobs=dict(states),expected_fugw_mappings=len(mapping_jobs()),
                completed_fugw_mappings=sum(x['state'] in ['completed','reused'] for x in states.values()))
            if errors:value['status']='failed'
            elif len(states)==len(mapping_jobs()) and all(x['state'] in ['completed','reused'] for x in states.values()):
                value['status']='all_mappings_completed'
            target=logs.parent/'status.json';temporary=target.with_suffix('.tmp')
            temporary.write_text(json.dumps(value,indent=2));temporary.replace(target)

    def worker(gpu):
        env=dict(os.environ,OMP_NUM_THREADS=str(args.threads),
                 OPENBLAS_NUM_THREADS=str(args.threads),MKL_NUM_THREADS=str(args.threads))
        device=args.device
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES']=str(gpu)
            device='cuda:0'  # The worker sees only its assigned physical GPU.
        while not failed.is_set():
            try:alpha,rho,eps,ratio=pending.get_nowait()
            except Empty:return
            pattern=f'alpha{alpha:.2f}_rho{rho}_eps{eps:.0e}'
            name=f'feat_source_truepairs{ratio}_to_feat_target_truepairs{ratio}'
            key=f'{pattern}/{ratio}'
            destination=out/pattern;destination.mkdir(parents=True,exist_ok=True)
            csv=destination/f'{name}.csv';pkl=destination/f'{name}.pkl'
            try:
                if csv.exists():
                    frame=pd.read_csv(csv)
                    if len(frame)!=15480 or not np.isfinite(frame[['pi_score','c_source','m_source']]).all().all():
                        raise ValueError('Invalid candidate CSV: '+str(csv))
                    record(key,'reused',gpu,checksum=sha(csv));continue
                record(key,'mapping_running',gpu)
                with (logs/f'{pattern}_{ratio}.log').open('a') as log:
                    log.write(f'\n[RUN START] {datetime.now(timezone.utc).isoformat()} GPU={gpu}\n');log.flush()
                    if not pkl.exists():
                        subprocess.run([sys.executable,'-u',str(BASE/'fugw_cpu_v8.py'),
                            '-ff1',str(inp/f'feat_source_truepairs{ratio}.csv'),
                            '-ff2',str(inp/f'feat_target_truepairs{ratio}.csv'),
                            '-fg1',str(inp/f'dist_source_truepairs{ratio}.csv'),
                            '-fg2',str(inp/f'dist_target_truepairs{ratio}.csv'),
                            '-a',str(alpha),'-r',str(rho),'-e',str(eps),
                            '--device',device,'--output_dir',str(out)],
                            env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    if not pkl.exists():raise RuntimeError('Missing mapping: '+str(pkl))
                    record(key,'extracting_candidates',gpu)
                    subprocess.run([sys.executable,'-u',str(BASE/'fugw_extract_1to1.py'),
                        '--pkl',str(pkl),'--out_csv',str(csv),
                        '--src_labels',str(inp/f'index_source_truepairs{ratio}.csv'),
                        '--tgt_labels',str(inp/f'index_target_truepairs{ratio}.csv'),
                        '--label_col','0'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                frame=pd.read_csv(csv)
                if len(frame)!=15480 or not np.isfinite(frame[['pi_score','c_source','m_source']]).all().all():
                    raise ValueError('Invalid extracted candidate CSV: '+str(csv))
                record(key,'completed',gpu,checksum=sha(csv))
                print(f'[DONE] GPU={gpu} {key}',flush=True)
            except Exception as error:
                with lock:errors.append(f'{key}: {type(error).__name__}: {error}')
                failed.set();record(key,'failed',gpu,error=str(error));return
            finally:pending.task_done()

    # One worker owns each GPU for its entire lifetime. It returns to the queue
    # only after both transport and extraction finish, so GPU jobs cannot overlap.
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures=[pool.submit(worker,gpu) for gpu in gpus]
        for future in futures:future.result()
    if errors:raise RuntimeError('Mapping failed; completed results retained. '+errors[0])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['embed','inputs','mappings'])
    p.add_argument('--model-dir',type=Path);p.add_argument('--device',default='cuda:0');p.add_argument('--gpus',nargs='+',help='Physical GPU IDs; default: 1 2 3 for CUDA');p.add_argument('--threads',type=int,default=16);p.add_argument('--batch-size',type=int,default=16)
    a=p.parse_args()
    if a.stage=='embed':embed(a)
    elif a.stage=='inputs':subprocess.run([sys.executable,str(BASE/'generate_input.py'),'--embedding-dir',str(BASE/'embeddings/umlsbert'),'--output-dir',str(BASE/'input/umlsbert')],check=True)
    else:mappings(a)
