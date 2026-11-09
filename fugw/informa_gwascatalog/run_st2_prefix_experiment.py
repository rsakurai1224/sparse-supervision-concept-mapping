#!/usr/bin/env python3
"""Isolated ST2 prefix experiment for Informa--GWAS, with strict label coverage."""
import os
for name in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(name,'1')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from types import SimpleNamespace
import argparse,hashlib,json,subprocess,sys,time
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent
SIM=BASE.parent/'simulation'
VARIANTS={'no_prefix':('st2_none','st2_none'),'clustering':('st2_clustering','st2_clustering'),'query_document':('st2_query','st2_document')}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def key(text):return hashlib.sha256(text.encode()).hexdigest()
def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.part');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)
def read_terms(side):
    frame=pd.read_csv(BASE/'input'/f'{side}_trait_dic.tsv',sep='\t',header=None,names=['trait_id','text'],keep_default_na=False,dtype=str)
    if frame.trait_id.duplicated().any() or frame.text.eq('').any():raise ValueError('Invalid trait inventory')
    return frame

def prepare(args):
    root=args.output_dir;root.mkdir(parents=True,exist_ok=True)
    previous=json.loads((SIM/'embeddings/modernbertST2/metadata.json').read_text())
    source=read_terms('Informa');target=read_terms('GWAScatalog')
    registry={alias:dict(backend='sentence_transformer',model_id=previous['config']['model_id'],revision=previous['resolved_revision'],input_prefix=prefix) for alias,prefix in [('st2_none',''),('st2_clustering','clustering: '),('st2_query','search_query: '),('st2_document','search_document: ')]}
    old=json.loads((BASE/'mesh_style_analysis/config.json').read_text())
    patterns=[dict(pattern=v['pattern'],alpha=v['alpha'],rho=v['rho'],epsilon=v['epsilon']) for v in old['inputs'] if v['embedding']=='modernbertST2'] if args.grid=='historical' else [dict(pattern=f'alpha{a:.2f}_rho1_eps1e-03',alpha=a,rho=1.,epsilon=.001) for a in [0,.1,.5,.9]]
    config=dict(model_id=previous['config']['model_id'],revision=previous['resolved_revision'],variants=VARIANTS,registry=registry,grid=args.grid,patterns=patterns,seeds=old['seeds'],original_analysis_config_sha256=sha(BASE/'mesh_style_analysis/config.json'),source_sha256=sha(BASE/'input/Informa_trait_dic.tsv'),target_sha256=sha(BASE/'input/GWAScatalog_trait_dic.tsv'),script_sha256=sha(__file__),embedding_code_sha256=sha(SIM/'embed_conditions.py'),fugw_code_sha256=sha(BASE/'fugw_cpu_v7.py'),evaluation_code_sha256=sha(BASE/'run_mesh_style_analysis.py'),normalization='legacy Informa protocol: row L2 embedding, column L2 features, within-side cosine geometry/max; NOT simulation unit-energy rescaling',solver='sinkhorn',solver_params=dict(nits_bcd=10,nits_uot=1000,tol_bcd=None,tol_uot=None,tol_loss=None),max_length=512,dimensions=768,device='cpu',source_rows=len(source),target_rows=len(target),references='exact ordered text pairs; unanimous existing labels; conflict/new pairs require adjudication; yes positive, related/no negative')
    config=json.loads(json.dumps(config));path=root/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:raise ValueError('Config/code/input changed; choose a fresh --output-dir')
    atomic_json(path,config);atomic_json(root/'registry.json',registry)
    for side,frame in [('source',source),('target',target)]:
        directory=root/'design'/side;directory.mkdir(parents=True,exist_ok=True)
        inventory=frame[['text']].drop_duplicates();inventory.insert(0,'text_key',inventory.text.map(key));inventory.to_csv(directory/'texts.tsv',sep='\t',index=False)
        frame.to_csv(directory/'traits.tsv',sep='\t',index=False)
    directory=root/'design'/'all';directory.mkdir(parents=True,exist_ok=True)
    inventory=pd.concat([source[['text']],target[['text']]]).drop_duplicates();inventory.insert(0,'text_key',inventory.text.map(key));inventory.to_csv(directory/'texts.tsv',sep='\t',index=False)
    atomic_json(root/'inventory.json',dict(source_rows=len(source),target_rows=len(target),unique_source_texts=int(source.text.nunique()),unique_target_texts=int(target.text.nunique()),unique_all_texts=len(inventory)))
    return config

def embed(args):
    config=prepare(args);jobs=[]
    for alias in config['registry']:
        role='source' if alias=='st2_query' else 'target' if alias=='st2_document' else 'all'
        command=[sys.executable,str(SIM/'embed_conditions.py'),'--registry',str(args.output_dir/'registry.json'),'--models',alias,'--design-dir',str(args.output_dir/'design'/role),'--output-dir',str(args.output_dir/'embeddings'),'--local-files-only','--batch-size','32','--num-threads',str(args.threads)]
        stream=(args.output_dir/f'embed_{alias}.log').open('w');jobs.append((alias,subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT),stream))
    failures=[]
    for alias,process,stream in jobs:
        code=process.wait();stream.close();print('Embedding ended',alias,code,flush=True)
        if code:failures.append(alias)
    if failures:raise RuntimeError('Embedding failed: '+str(failures))
    prepare_matrices(args)

def prepare_matrices(args):
    root=args.output_dir;source=read_terms('Informa');target=read_terms('GWAScatalog')
    hashes={alias:sha(root/'embeddings'/alias/'embeddings.npz') for pair in VARIANTS.values() for alias in pair}
    p=root/'embedding_hashes.json'
    if p.exists() and json.loads(p.read_text())!=hashes:raise ValueError('Embedding exports changed')
    atomic_json(p,hashes)
    for variant,pair in VARIANTS.items():
        directory=root/'matrices'/variant;directory.mkdir(parents=True,exist_ok=True)
        if (directory/'checkpoint.json').exists():
            saved=json.loads((directory/'checkpoint.json').read_text())
            if all(sha(directory/n)==d for n,d in saved.items()):continue
        for role,frame,alias in [('source',source,pair[0]),('target',target,pair[1])]:
            values=np.load(root/'embeddings'/alias/'embeddings.npz',allow_pickle=False);lookup=dict(zip(values['text_keys'],values['vectors']))
            vectors=np.stack([lookup[key(t)] for t in frame.text]);geometry=vectors@vectors.T
            if not np.isfinite(geometry).all() or not np.allclose(geometry,geometry.T,atol=1e-6):raise ValueError('Invalid within-side geometry')
            np.save(directory/f'{role}_features.npy',vectors);np.save(directory/f'{role}_geometry.npy',geometry)
        atomic_json(directory/'checkpoint.json',{name:sha(directory/name) for name in ['source_features.npy','target_features.npy','source_geometry.npy','target_geometry.npy']})
        print('Prepared matrices',variant,flush=True)

def map_one(payload):
    root,variant,pattern,threads=payload;root=Path(root)
    os.environ['OPENBLAS_NUM_THREADS']=str(threads)
    import torch
    from threadpoolctl import threadpool_limits
    from fugw.mappings import FUGW
    from scipy.optimize import linear_sum_assignment
    torch.set_num_threads(threads)
    directory=root/'mapping'/variant/pattern['pattern'];directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/'checkpoint.json'
    if checkpoint.exists():
        saved=json.loads(checkpoint.read_text())
        if all(sha(directory/n)==d for n,d in saved.items()):return dict(status='completed',variant=variant,pattern=pattern['pattern'])
    start=time.monotonic()
    try:
        with threadpool_limits(limits=threads):
            p=root/'matrices'/variant
            x=np.load(p/'source_features.npy');y=np.load(p/'target_features.npy');ds=np.load(p/'source_geometry.npy');dt=np.load(p/'target_geometry.npy')
            x=x/(np.linalg.norm(x,axis=0,keepdims=True)+1e-8);y=y/(np.linalg.norm(y,axis=0,keepdims=True)+1e-8)
            ds=ds/(ds.max()+1e-8);dt=dt/(dt.max()+1e-8)
            mapping=FUGW(alpha=pattern['alpha'],rho=pattern['rho'],eps=pattern['epsilon'])
            mapping.fit(x.T,y.T,ds,dt,solver='sinkhorn',device='cpu',verbose=False,solver_params=dict(nits_bcd=10,nits_uot=1000))
            plan=mapping.pi.numpy()
            if not np.isfinite(plan).all() or (plan<0).any() or plan.sum()<=0:raise ValueError('Invalid or zero-mass transport plan')
            losses={k:float(v[-1]) for k,v in mapping.loss.items()}
            if not all(np.isfinite(v) for v in losses.values()):raise ValueError('Invalid final loss')
            # Same C/M definition as the existing Informa pipeline, including alpha=0.
            from fugw_cpu_v7 import node_structural_contributions_source,node_mass_mismatch_kl
            c=node_structural_contributions_source(plan,ds,dt);c*=losses['gromov_wasserstein']/(c.sum()+1e-12)
            mass=node_mass_mismatch_kl(plan,rho=pattern['rho'])
            rows,cols=linear_sum_assignment(-np.log(np.maximum(plan.astype(float),1e-12)))
            source=read_terms('Informa');target=read_terms('GWAScatalog')
            out=pd.DataFrame(dict(source_idx=rows,source_id=source.trait_id.to_numpy()[rows],source_label=source.text.to_numpy()[rows],target_idx=cols,target_id=target.trait_id.to_numpy()[cols],target_label=target.text.to_numpy()[cols],pi_score=plan[rows,cols],c_source=c[rows],m_source=mass[rows]))
            if not np.isfinite(out[['pi_score','c_source','m_source']]).all().all():raise ValueError('Nonfinite candidate features')
            # Existing analysis uses score-ranked row order; preserve that convention.
            out=out.sort_values('pi_score',ascending=False).reset_index(drop=True);out.to_csv(directory/'candidates.csv',index=False)
            np.save(directory/'transport.npy',plan)
            atomic_json(directory/'diagnostics.json',dict(variant=variant,**pattern,losses=losses,transport_mass=float(plan.sum()),elapsed_seconds=time.monotonic()-start,n_source=len(source),n_target=len(target),candidate_count=len(out),loss_steps=list(map(int,mapping.loss_steps))))
            atomic_json(checkpoint,{name:sha(directory/name) for name in ['candidates.csv','transport.npy','diagnostics.json']})
            return dict(status='completed',variant=variant,pattern=pattern['pattern'],elapsed_seconds=time.monotonic()-start)
    except Exception as error:
        failure=dict(status='failed',variant=variant,pattern=pattern['pattern'],error=repr(error));atomic_json(directory/'failure.json',failure);return failure

def mapping(args):
    config=prepare(args);prepare_matrices(args)
    # Alternate variants within alpha to expose failures early, without using labels.
    tasks=[(str(args.output_dir),variant,pattern,args.threads) for pattern in config['patterns'] for variant in VARIANTS]
    results=[];atomic_json(args.output_dir/'mapping_status.json',dict(status='running',total=len(tasks),finished=0))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(map_one,payload) for payload in tasks]):
            results.append(future.result());status=dict(status='running',total=len(tasks),finished=len(results),failed=sum(r['status']=='failed' for r in results),results=results)
            atomic_json(args.output_dir/'mapping_status.json',status);print(results[-1],flush=True)
    status['status']='failed' if status['failed'] else 'completed';atomic_json(args.output_dir/'mapping_status.json',status)
    if status['failed']:raise RuntimeError('Some FUGW runs failed; see mapping_status.json')

def labels(args):
    root=args.output_dir;reference=json.loads((BASE/'mesh_style_analysis/config.json').read_text())
    votes={};provenance=[]
    for item in reference['inputs']:
        path=Path(item['path'])
        if sha(path)!=item['sha256']:raise ValueError('Historical reference changed: '+str(path))
        frame=pd.read_csv(path,usecols=['source_label','target_label','relation'],keep_default_na=False)
        for source,target,relation in frame.itertuples(index=False,name=None):
            relation=relation.strip().lower()
            if relation in ['yes','related','no']:votes.setdefault((source,target),set()).add(relation)
        provenance.append(dict(path=str(path),sha256=item['sha256']))
    agreed={pair:next(iter(v)) for pair,v in votes.items() if len(v)==1}
    conflicts={pair:sorted(v) for pair,v in votes.items() if len(v)>1}
    # New adjudications override cached conflicts only when a valid explicit result exists.
    adjudicated={}
    for path in sorted((root/'judge_queue').glob('*/pairs_llmjudge_openai.csv')):
        frame=pd.read_csv(path,keep_default_na=False)
        for row in frame.itertuples():
            if row.relation in ['yes','related','no'] and (not hasattr(row,'status_type') or str(row.status_type) in ['0','0.0','']):
                pair=(row.source_label,row.target_label)
                if pair in adjudicated and adjudicated[pair]!=row.relation:raise ValueError('Conflicting new adjudications')
                adjudicated[pair]=row.relation
    coverage=[];unknown={}
    for path in sorted((root/'mapping').glob('*/*/candidates.csv')):
        variant=path.parent.parent.name;pattern=path.parent.name;frame=pd.read_csv(path,keep_default_na=False)
        relations=[];origins=[]
        for source,target in frame[['source_label','target_label']].itertuples(index=False,name=None):
            pair=(source,target)
            if pair in adjudicated:relations.append(adjudicated[pair]);origins.append('new_adjudication')
            elif pair in agreed:relations.append(agreed[pair]);origins.append('existing_unanimous')
            else:relations.append('');origins.append('conflict' if pair in conflicts else 'unseen');unknown[pair]=origins[-1]
        frame['relation']=relations;frame['reference_origin']=origins
        directory=root/'judged'/variant/pattern;directory.mkdir(parents=True,exist_ok=True);frame.to_csv(directory/'candidates_llmjudge_openai.csv',index=False)
        coverage.append(dict(variant=variant,pattern=pattern,total=len(frame),known=sum(bool(v) for v in relations),unknown=sum(not v for v in relations)))
    if not coverage:raise ValueError('No mapping candidates available')
    table=pd.DataFrame(coverage);table.to_csv(root/'label_coverage.csv',index=False)
    pairs=pd.DataFrame([dict(pair_id=key(json.dumps(pair,ensure_ascii=False)),source_label=pair[0],target_label=pair[1],reason=reason) for pair,reason in sorted(unknown.items())],columns=['pair_id','source_label','target_label','reason'])
    digest=key(pairs.to_csv(index=False))[:16];directory=root/'judge_queue'/digest;directory.mkdir(parents=True,exist_ok=True);pairs.to_csv(directory/'pairs.csv',index=False)
    sys.path.insert(0,str(BASE/'medical_relation_cli'))
    from batch_openai_cli import make_jsonl
    if len(pairs):make_jsonl(directory/'pairs.csv',directory/'requests_preview.jsonl','gpt-5.2',512)
    atomic_json(root/'judge_queue_current.json',dict(queue_dir=str(directory.resolve()),csv=str((directory/'pairs.csv').resolve()),unique_pending_pairs=len(pairs),unseen_pairs=int(pairs.reason.eq('unseen').sum()),conflicting_pairs=int(pairs.reason.eq('conflict').sum())))
    atomic_json(root/'label_provenance.json',dict(historical_inputs=provenance,policy='Reuse only unanimous exact ordered label pairs; never transfer by source row or assume unlabeled=no',new_adjudicated_pairs=len(adjudicated)))
    status=dict(status='ready_for_evaluation' if int(table.unknown.sum())==0 else 'awaiting_reference_labels',candidate_rows=int(table.total.sum()),known_rows=int(table.known.sum()),unknown_rows=int(table.unknown.sum()),unique_pending_pairs=len(pairs),api_key_present=bool(os.getenv('OPENAI_API_KEY')))
    atomic_json(root/'label_status.json',status);print(json.dumps(status,indent=2),flush=True);return status

def wait_for_judge_queue(args):
    """Do not submit a missing or partial queue while mapping is still running."""
    path=args.output_dir/'judge_queue_current.json'
    deadline=time.monotonic()+getattr(args,'wait_timeout',86400)
    last_message=0.
    while True:
        status_path=args.output_dir/'mapping_status.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get('status')=='failed':
            raise SystemExit('FUGW計算に失敗があります。mapping_status.jsonを確認してください。判定は送信していません。')
        mapping_ready=(not status or status.get('status')=='completed')
        if mapping_ready and path.is_file():return json.loads(path.read_text())
        progress=f"{status.get('finished',0)}/{status.get('total','?')}"
        message=f'判定キューはまだ準備中です（FUGW完了 {progress}）。送信していません。'
        if not getattr(args,'wait_ready',False):
            raise SystemExit(message+' キュー生成を待って送信するには judge-submit --wait-ready を使ってください。')
        if time.monotonic()>=deadline:raise SystemExit(message+' 待機時間の上限に達しました。再実行で待機を再開できます。')
        if time.monotonic()-last_message>=60:
            print(message,flush=True);last_message=time.monotonic()
        time.sleep(10)

def judge_submit(args):
    current=wait_for_judge_queue(args)
    if not current['unique_pending_pairs']:print('No pending judgments');return
    directory=Path(current['queue_dir']);workdir=directory/'batch'
    if list(workdir.glob('openai_batch_job_history_*.csv')):raise ValueError('This queue was already submitted; use judge-poll')
    sys.path.insert(0,str(BASE/'medical_relation_cli'));from batch_openai_cli import submit
    submit(directory,workdir,'gpt-5.2',512)

def judge_poll(args):
    current=wait_for_judge_queue(args);directory=Path(current['queue_dir'])
    histories=sorted((directory/'batch').glob('openai_batch_job_history_*.csv'))
    if not histories:raise ValueError('No submitted batch for current queue')
    sys.path.insert(0,str(BASE/'medical_relation_cli'));from batch_openai_cli import poll_and_merge
    for history in histories:poll_and_merge(history)
    labels(args)

def evaluate(args):
    config=prepare(args);label_status=labels(args)
    expected=len(VARIANTS)*len(config['patterns'])
    if len(list((args.output_dir/'mapping').glob('*/*/checkpoint.json')))!=expected:raise ValueError('Mapping incomplete')
    if label_status['unknown_rows']:
        print('Evaluation pending: complete the reference labels; no unlabeled-as-negative or coverage-biased partial evaluation.',flush=True);return False
    old=json.loads((BASE/'mesh_style_analysis/config.json').read_text());settings={k:v for k,v in old.items() if k not in ['inputs','script_sha256','shared_code_sha256','versions','model_exclusion_note']}
    settings.update(output_dir=args.output_dir/'evaluation',embedding_models=list(VARIANTS),n_jobs=args.workers)
    namespace=SimpleNamespace(**settings);namespace.output_dir.mkdir(parents=True,exist_ok=True)
    items=[]
    for variant in VARIANTS:
        for pattern in config['patterns']:
            path=args.output_dir/'judged'/variant/pattern['pattern']/'candidates_llmjudge_openai.csv'
            items.append(dict(path=str(path.resolve()),sha256=sha(path),embedding=variant,**pattern))
    provenance=json.loads(json.dumps(dict(settings=settings,inputs=items),default=str));path=namespace.output_dir/'config.json'
    if path.exists() and json.loads(path.read_text())!=provenance:raise ValueError('Evaluation settings/reference changed; use a fresh evaluation directory')
    atomic_json(path,provenance)
    from run_mesh_style_analysis import run_input,summarize
    records=[];audits=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(run_input,(namespace,item)) for item in items]):
            result,audit=future.result();records.extend(result);audits.append(audit)
    summarize(records,audits,namespace,items)
    atomic_json(args.output_dir/'evaluation_status.json',dict(status='completed',records=len(records),inputs=len(items)));return True

def report(args):
    root=args.output_dir;parts=['# Informa–GWAS catalog: ModernBERT ST2 prefix実験','', '同じNomic snapshotでno_prefix、両側clustering: 、source search_query: / target search_document: を比較する。既存の結果や入力は変更しない。医学概念の正誤予測を検証する目的であり、FUGWの完全対応能力の証明を目的としない。','']
    if (root/'config.json').exists():
        c=json.loads((root/'config.json').read_text());parts.append(f'Informa {c["source_rows"]}用語 → GWAS catalog {c["target_rows"]}用語。{len(c["patterns"])} FUGW設定/入力形式、元Informaの列正規化とsolver反復設定を維持。simulationのunit-energy規約とは異なる。')
    for filename in ['inventory.json','mapping_status.json','label_status.json','judge_queue_current.json','evaluation_status.json']:
        path=root/filename
        if path.exists():
            value=json.loads(path.read_text());value.pop('results',None);parts+=['',f'## {filename}','','```json',json.dumps(value,ensure_ascii=False,indent=2),'```']
    parts+=['', '既存LLM判定は完全一致の用語ペアかつ全記録が一致した場合だけ再利用する。新規ペア・判定が競合するペアは別キューで再判定する。未知をnoと見なしたり、判定済み部分だけで本比較を行ったりしない。新しいLLM参照判定は専門家のgold standardではない。','', '## 再開手順','', '```bash','bash informa_gwascatalog/run_st2_prefix_experiment.sh labels','bash informa_gwascatalog/run_st2_prefix_experiment.sh judge-submit','bash informa_gwascatalog/run_st2_prefix_experiment.sh judge-poll','bash informa_gwascatalog/run_st2_prefix_experiment.sh evaluate','```','', 'APIキーは環境変数OPENAI_API_KEYからのみ取得する。キーを含む既存run.shは実行しない。Batchは非同期であり、judge-pollは完了後に再実行する。']
    (root/'summary_ja.md').write_text('\n'.join(parts)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['all','prepare','embed','mapping','labels','judge-submit','judge-poll','evaluate','report'],nargs='?',default='all');p.add_argument('--grid',choices=['focused','historical'],default='focused');p.add_argument('--output-dir',type=Path,default=BASE/'st2_prefix_experiment');p.add_argument('--workers',type=int,default=4);p.add_argument('--threads',type=int,default=8);p.add_argument('--wait-ready',action='store_true',help='Wait for all FUGW runs and the label queue before submitting/polling');p.add_argument('--wait-timeout',type=int,default=86400,help='Maximum queue wait in seconds');args=p.parse_args();args.output_dir=args.output_dir.resolve()
    if min(args.workers,args.threads)<1:p.error('workers and threads must be positive')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    if args.stage=='all':
        embed(args);mapping(args);status=labels(args)
        if status['unknown_rows']==0:evaluate(args)
        report(args)
    elif args.stage=='prepare':prepare(args)
    elif args.stage=='embed':embed(args)
    elif args.stage=='mapping':mapping(args)
    elif args.stage=='labels':labels(args)
    elif args.stage=='judge-submit':judge_submit(args)
    elif args.stage=='judge-poll':judge_poll(args)
    elif args.stage=='evaluate':evaluate(args)
    report(args)
if __name__=='__main__':main()
