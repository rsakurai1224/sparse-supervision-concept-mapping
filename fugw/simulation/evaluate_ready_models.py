#!/usr/bin/env python3
"""Evaluate each requested real model as its complete embedding export appears.
Each model has an isolated resumable output; a combined report covers only
completed models and explicitly records requested versus unavailable models.
"""
from pathlib import Path
import argparse,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
BASE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',nargs='+',required=True);p.add_argument('--n-jobs',type=int,default=3);p.add_argument('--wait-seconds',type=int,default=3600);p.add_argument('--poll-seconds',type=int,default=10);p.add_argument('--results-root',type=Path,default=BASE/'results_by_model_unit_energy');p.add_argument('--tol-uot',type=float);p.add_argument('--tol-bcd',type=float);p.add_argument('--tol-loss',type=float)
    a=p.parse_args();requested=list(json.loads((BASE/'config/models.json').read_text()));jobs={};complete={};pending=set(a.models);start=time.monotonic();logs=BASE/'logs';logs.mkdir(exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/fugw-simulation-report')
    def run(model):
        with (logs/f'evaluate_{model}.log').open('w') as output:
            command=[sys.executable,str(BASE/'run_simulation.py'),'--models',model,'--output-dir',str(a.results_root/model)]
            for option in ['tol_uot','tol_bcd','tol_loss']:
                if getattr(a,option) is not None:command.extend(['--'+option.replace('_','-'),str(getattr(a,option))])
            result=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT,env=env)
        return result.returncode
    with ThreadPoolExecutor(max_workers=a.n_jobs) as pool:
        while pending or jobs:
            for model in sorted(pending.copy()):
                if (BASE/'embeddings'/model/'embeddings.npz').exists():
                    jobs[model]=pool.submit(run,model);pending.remove(model);print('Queued evaluation:',model,flush=True)
            for model,future in list(jobs.items()):
                if future.done():
                    complete[model]=future.result();del jobs[model];print('Evaluation ended:',model,complete[model],flush=True)
            status=dict(requested_models=requested,active_models=a.models,unavailable_models=sorted(set(requested)-set(a.models)),results_root=str(a.results_root.resolve()),waiting_for_embeddings=sorted(pending),evaluating=sorted(jobs),exit_codes=complete,status='running')
            (BASE/'local_execution_status.json').write_text(json.dumps(status,indent=2)+'\n')
            if pending and time.monotonic()-start>a.wait_seconds:
                print('Embedding wait timeout:',sorted(pending),flush=True);break
            if pending or jobs:time.sleep(a.poll_seconds)
    successful=[m for m,code in complete.items() if code==0]
    if successful:
        root=a.results_root.parent/(a.results_root.name+'_available');root.mkdir(exist_ok=True)
        summary=pd.concat([pd.read_csv(a.results_root/m/'evaluation_summary.csv') for m in successful],ignore_index=True)
        summary.to_csv(root/'evaluation_summary.csv',index=False)
        completion=dict(status='completed',models=successful,requested_models=requested,unavailable_models=sorted(set(requested)-set(successful)),records=len(summary),scope='available model subset; not an eight-model completion claim')
        (root/'completion.json').write_text(json.dumps(completion,indent=2)+'\n')
        subprocess.run([sys.executable,str(BASE/'summarize_results.py'),'--results-dir',str(root)],check=True,env=env)
    status.update(status='completed_available_models',waiting_for_embeddings=sorted(pending),evaluating=[])
    (BASE/'local_execution_status.json').write_text(json.dumps(status,indent=2)+'\n')
if __name__=='__main__':main()
