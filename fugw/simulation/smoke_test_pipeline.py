#!/usr/bin/env python3
"""Exercise CLI, real CPU FUGW, resume and report with a synthetic embedding fixture.
This is a software check, NOT a comparison of real embedding models.
"""
from pathlib import Path
import hashlib,json,subprocess,sys,tempfile
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent

def main():
    with tempfile.TemporaryDirectory(prefix='fugw-simulation-smoke-') as tmp:
        root=Path(tmp);design=root/'design'
        subprocess.run([sys.executable,str(BASE/'build_conditions.py'),'--output-dir',str(design),'--n-concepts','60','--cohort-seeds','101','--fractions','1'],check=True)
        conditions=pd.read_csv(design/'conditions.csv');conditions=conditions[conditions.kind.isin(['identity','definition'])];conditions.to_csv(design/'conditions.csv',index=False)
        concepts=pd.read_csv(design/'cohort101/concepts.tsv',sep='\t');rng=np.random.default_rng(10)
        vectors={}
        for row in concepts.itertuples():
            latent=rng.normal(size=12)
            for field,noise in [('preferred_term',0),('definition',1.5),('selected_synonym',.6)]:
                text=getattr(row,field);v=latent+noise*rng.normal(size=12);v=v/np.linalg.norm(v)
                vectors[hashlib.sha256(text.encode()).hexdigest()]=v
        directory=root/'embeddings/synthetic_fixture';directory.mkdir(parents=True)
        np.savez_compressed(directory/'embeddings.npz',text_keys=np.array(list(vectors)),vectors=np.stack(list(vectors.values())).astype('float32'))
        results=root/'results'
        command=[sys.executable,str(BASE/'run_simulation.py'),'--design-dir',str(design),'--embedding-dir',str(root/'embeddings'),'--output-dir',str(results),'--models','synthetic_fixture','--alphas','0','.5','--label-seeds','42','--cs','.1','1','--nits-bcd','3','--nits-uot','100']
        subprocess.run(command,check=True)
        first=(results/'evaluation_summary.csv').read_bytes()
        subprocess.run(command,check=True)
        # Parsed values are stable even if CSV round-tripping changes float formatting.
        pd.testing.assert_frame_equal(pd.read_csv(results/'evaluation_summary.csv'),pd.read_csv(__import__('io').BytesIO(first)),check_exact=False,rtol=1e-12,atol=1e-12)
        subprocess.run([sys.executable,str(BASE/'summarize_results.py'),'--results-dir',str(results)],check=True)
        done=json.loads((results/'completion.json').read_text());done.update(test_only=True,real_embedding_models_evaluated=False,resume_checked=True,report_checked=True)
        (BASE/'smoke_test_status.json').write_text(json.dumps(done,indent=2)+'\n')
        print(json.dumps(done,indent=2))
if __name__=='__main__':main()
