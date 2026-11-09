#!/usr/bin/env python3
"""Read-only run inventory with a JSON progress snapshot; never exposes secrets."""
from pathlib import Path
import json,sqlite3
from datetime import datetime,timezone
import pandas as pd
BASE=Path(__file__).resolve().parent

def main():
    execution_path=BASE/'local_execution_status.json'
    execution=json.loads(execution_path.read_text()) if execution_path.exists() else {}
    names=list(json.loads((BASE/'config/models.json').read_text()));n=len(pd.read_csv(BASE/'design/texts.tsv',sep='\t'));conditions=len(pd.read_csv(BASE/'design/conditions.csv'));state={}
    for m in names:
        p=BASE/'embeddings'/m;count=0
        if (p/'cache.sqlite').exists():
            db=sqlite3.connect(f'file:{p/"cache.sqlite"}?mode=ro',uri=True);count=db.execute('SELECT count(*) FROM embeddings').fetchone()[0];db.close()
        root=BASE/'results_by_model_convergence'/m;complete=root/'completion.json';status=json.loads(complete.read_text()).get('status') if complete.exists() else 'not_started'
        if execution.get('exit_codes',{}).get(m)==1 and status!='completed':status='failed'
        state[m]=dict(cached_texts=count,required_texts=n,embeddings_complete=(p/'embeddings.npz').exists(),completed_fugw_conditions=len(list(root.rglob('checkpoint.json'))),expected_fugw_conditions=conditions*4,evaluation_status=status)
    result=dict(updated_utc=datetime.now(timezone.utc).isoformat(),models=state,full_eight_model_complete=all(v['evaluation_status']=='completed' for v in state.values()),known_execution_blockers={m:reason for m,reason in {'clinicalbert':'Last download attempt: DNS resolution failure','umlsbert':'Last download attempt: DNS resolution failure','openai':'Earlier API attempt lacked credentials; see current embeddings status'}.items() if not state[m]['embeddings_complete']})
    (BASE/'progress_snapshot.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
