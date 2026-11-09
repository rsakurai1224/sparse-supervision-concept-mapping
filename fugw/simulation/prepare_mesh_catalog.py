#!/usr/bin/env python3
"""Build a provenance-preserving simulation catalog from local MeSH exports.
No generated text, embeddings, network calls, FUGW, or model fitting.
"""
from pathlib import Path
import argparse
import hashlib
import json
import pandas as pd

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def norm(s):return ' '.join(str(s).split()).casefold()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir',type=Path,default=Path('/data1/replication_king_nelson/mesh/mesh_latest'))
    parser.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'data')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    records=pd.read_csv(args.source_dir/'mesh_records.csv',dtype=str,keep_default_na=False)
    assert not records.mesh_ui.duplicated().any()
    descriptors=records[records.record_type.eq('descriptor')].copy()
    eligible=descriptors[descriptors.definition.str.strip().ne('') & descriptors.concept_ui.ne('')].copy()
    assert not eligible.concept_ui.duplicated().any()
    preferred=eligible.set_index('mesh_ui').concept_ui.to_dict()
    parts=[];term_rows=0
    for chunk in pd.read_csv(args.source_dir/'mesh_terms.csv',dtype=str,keep_default_na=False,chunksize=100000):
        term_rows+=len(chunk)
        selected=chunk[chunk.record_type.eq('descriptor') & chunk.mesh_ui.isin(preferred)].copy()
        selected=selected[selected.concept_ui.eq(selected.mesh_ui.map(preferred)) & selected.preferred_concept.eq('Y')]
        parts.append(selected)
    terms=pd.concat(parts,ignore_index=True)
    terms['normalized_text']=terms.term.map(norm)
    owners=terms.groupby('normalized_text').concept_ui.nunique()
    terms['ambiguous_across_preferred_concepts']=terms.normalized_text.map(owners).gt(1)
    terms['same_as_preferred']=terms.normalized_text.eq(terms.preferred_term.map(norm))
    terms['usable_synonym']=(~terms.ambiguous_across_preferred_concepts & ~terms.same_as_preferred &
                             ~terms.is_permuted_term.eq('Y') & terms.term.str.strip().ne(''))
    usable=terms[terms.usable_synonym].drop_duplicates(['concept_ui','normalized_text'])
    synonyms=usable.groupby('concept_ui').term.apply(list).to_dict()
    eligible['synonyms_json']=eligible.concept_ui.map(lambda c:json.dumps(synonyms.get(c,[]),ensure_ascii=False))
    eligible['n_usable_synonyms']=eligible.concept_ui.map(lambda c:len(synonyms.get(c,[])))
    eligible['eligible_same_concept_synonym']=eligible.n_usable_synonyms.gt(0)
    # Flag preferred names and definitions reused across concept IDs; retain for audit.
    for col in ['preferred_term','definition']:
        normalized=eligible[col].map(norm)
        eligible[f'{col}_ambiguous']=normalized.duplicated(keep=False)
    eligible['eligible_unambiguous_definition']=~eligible.preferred_term_ambiguous & ~eligible.definition_ambiguous
    eligible.to_csv(args.output_dir/'mesh_concepts.tsv',sep='\t',index=False)
    terms.to_csv(args.output_dir/'mesh_preferred_concept_terms.tsv',sep='\t',index=False)
    # Explicit tree placements, not automatically asserted pairwise synonym relations.
    placements=[]
    for row in descriptors.itertuples(index=False):
        for tree in json.loads(row.tree_numbers_json):
            placements.append(dict(mesh_ui=row.mesh_ui,concept_ui=row.concept_ui,tree_number=tree,
                                   parent_tree_number=tree.rsplit('.',1)[0] if '.' in tree else '',
                                   category=tree[0]))
    pd.DataFrame(placements).to_csv(args.output_dir/'mesh_tree_placements.tsv',sep='\t',index=False)
    counts=dict(records_total=len(records),descriptor_records=len(descriptors),
                supplemental_records=int(records.record_type.eq('supplemental').sum()),
                descriptors_with_definition=len(eligible),input_term_rows=term_rows,
                preferred_concept_term_rows=len(terms),usable_synonym_rows=len(usable),
                concepts_with_usable_synonyms=int(eligible.eligible_same_concept_synonym.sum()),
                concepts_with_unambiguous_definition=int(eligible.eligible_unambiguous_definition.sum()),
                preferred_name_ambiguous_concepts=int(eligible.preferred_term_ambiguous.sum()),
                definition_ambiguous_concepts=int(eligible.definition_ambiguous.sum()),
                tree_placements=len(placements))
    provenance=dict(source_dir=str(args.source_dir.resolve()),counts=counts,
       sources={name:dict(sha256=digest(args.source_dir/name),bytes=(args.source_dir/name).stat().st_size)
                for name in ['mesh_records.csv','mesh_terms.csv','mesh_manifest.json']},
       policy=dict(identity='mesh_ui AND preferred concept_ui',
                   definitions='original own-concept ScopeNote; no generated or inherited definitions',
                   synonyms='same preferred concept only; exclude permuted terms, identical standard name and ambiguous strings',
                   ambiguity='casefold + whitespace normalization; not complete semantic adjudication',
                   supplementary='excluded from initial catalog; no ScopeNote in supplied export',
                   hierarchy='original descriptor tree placements, retained for cohort selection; no synonym inference'))
    (args.output_dir/'provenance.json').write_text(json.dumps(provenance,indent=2,ensure_ascii=False)+'\n')
    assert len(eligible)>0 and len(usable)>0
    assert usable.concept_ui.eq(usable.mesh_ui.map(preferred)).all()
    print(json.dumps(counts,indent=2))
if __name__=='__main__':main()
