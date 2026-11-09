#!/usr/bin/env python3
"""Build exact-concept, 100%-overlap paired text conditions from MeSH only."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def norm(text):return ' '.join(str(text).split()).casefold()

def build(catalog,out,n,seeds,fractions,categories):
    source=pd.read_csv(catalog,sep='\t',keep_default_na=False)
    eligible=source[source.eligible_same_concept_synonym.astype(str).str.lower().eq('true') &
                    source.eligible_unambiguous_definition.astype(str).str.lower().eq('true')].copy()
    eligible['trees']=eligible.tree_numbers_json.map(json.loads)
    # Same immediate tree parent defines related distractor clusters, not synonyms.
    parents={}
    for r in eligible.itertuples():
        for tree in r.trees:
            if tree[0] in categories and '.' in tree:
                parents.setdefault(tree.rsplit('.',1)[0],set()).add(r.concept_ui)
    parents={k:sorted(v) for k,v in parents.items() if len(v)>=3}
    if not parents:raise ValueError('No eligible hierarchy clusters')
    indexed=eligible.set_index('concept_ui',drop=False)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    config=dict(catalog=str(Path(catalog).resolve()),catalog_sha256=sha(catalog),n=n,seeds=seeds,fractions=fractions,categories=categories,version=1)
    config_path=out/'design.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:raise ValueError('Design changed; choose fresh output directory')
    conditions=[];text_rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed);chosen=[];used=set();assignments={}
        for parent in rng.permutation(sorted(parents)):
            available=[c for c in parents[parent] if c not in used]
            if len(available)<3:continue
            # Limit cluster size to allow several concept groups per cohort.
            for c in rng.permutation(available)[:min(12,n-len(chosen))]:
                chosen.append(c);used.add(c);assignments[c]=parent
            if len(chosen)==n:break
        if len(chosen)!=n:raise ValueError(f'Only {len(chosen)} eligible concepts for requested {n}')
        cohort=indexed.loc[chosen].copy().reset_index(drop=True)
        cohort['cluster_parent']=[assignments[c] for c in chosen]
        # Synonyms must not collide with another selected preferred name, definition or synonym.
        aliases={}
        for r in cohort.itertuples():
            for text in [r.preferred_term,r.definition,*json.loads(r.synonyms_json)]:
                aliases.setdefault(norm(text),set()).add(r.concept_ui)
        synonym=[]
        for r in cohort.itertuples():
            options=[s for s in json.loads(r.synonyms_json) if len(aliases[norm(s)])==1]
            if not options:raise ValueError(f'No unambiguous synonym in cohort for {r.concept_ui}; select another cohort seed')
            synonym.append(str(rng.choice(options)))
        cohort['selected_synonym']=synonym
        directory=out/f'cohort{seed}';directory.mkdir(exist_ok=True)
        cohort.to_csv(directory/'concepts.tsv',sep='\t',index=False)
        order=rng.permutation(n);target_order=rng.permutation(n)
        src=pd.DataFrame(dict(row=np.arange(n),concept_ui=cohort.concept_ui,mesh_ui=cohort.mesh_ui,text=cohort.preferred_term))
        src.to_csv(directory/'source.tsv',sep='\t',index=False)
        scenarios=[('identity',0.)]+[(kind,f) for kind in ['synonym','definition'] for f in fractions if f>0]
        for kind,fraction in scenarios:
            count=int(round(n*fraction));changed=np.zeros(n,dtype=bool);changed[order[:count]]=True
            text=cohort.preferred_term.to_numpy(dtype=object).copy()
            if kind!='identity':text[changed]=cohort['selected_synonym' if kind=='synonym' else 'definition'].to_numpy()[changed]
            target=pd.DataFrame(dict(concept_ui=cohort.concept_ui,mesh_ui=cohort.mesh_ui,text=text,changed=changed)).iloc[target_order].reset_index(drop=True)
            if target.text.map(norm).duplicated().any():raise ValueError(f'Target text collision in cohort {seed}, {kind}, {fraction}; choose another seed')
            target.insert(0,'row',np.arange(n));name=f'{kind}_{fraction:g}'
            target_path=directory/f'target_{name}.tsv';target.to_csv(target_path,sep='\t',index=False)
            truth=src[['row','concept_ui','mesh_ui']].rename(columns={'row':'source_row'}).merge(target[['row','concept_ui','mesh_ui']].rename(columns={'row':'target_row'}),on=['concept_ui','mesh_ui'],validate='one_to_one')
            truth.to_csv(directory/f'truth_{name}.tsv',sep='\t',index=False)
            assert len(truth)==n and target.concept_ui.is_unique
            conditions.append(dict(cohort_seed=int(seed),condition=name,kind=kind,changed_fraction=fraction,n=n,source=str((directory/'source.tsv').resolve()),target=str(target_path.resolve()),source_sha256=sha(directory/'source.tsv'),target_sha256=sha(target_path)))
            for value in [*src.text,*target.text]:text_rows.append(value)
    pd.DataFrame(conditions).to_csv(out/'conditions.csv',index=False)
    # Stable text keys exclude IDs: IDs are never sent to embedding models.
    unique=sorted(set(text_rows))
    pd.DataFrame(dict(text_key=[hashlib.sha256(t.encode()).hexdigest() for t in unique],text=unique)).to_csv(out/'texts.tsv',sep='\t',index=False)
    config_path.write_text(json.dumps(config,indent=2)+'\n')
    print(f'{len(conditions)} conditions; {n} concepts/cohort; {len(unique)} unique texts; output={out}')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--catalog',type=Path,default=BASE/'data/mesh_concepts.tsv');p.add_argument('--output-dir',type=Path,default=BASE/'design');p.add_argument('--n-concepts',type=int,default=240);p.add_argument('--cohort-seeds',nargs='+',type=int,default=[101,102,103]);p.add_argument('--fractions',nargs='+',type=float,default=[.25,.5,.75,1]);p.add_argument('--categories',default='C')
    a=p.parse_args()
    if a.n_concepts<20 or any(not 0<=f<=1 for f in a.fractions):p.error('Invalid size/fractions')
    build(a.catalog,a.output_dir,a.n_concepts,a.cohort_seeds,sorted(set(a.fractions)),a.categories)
if __name__=='__main__':main()
