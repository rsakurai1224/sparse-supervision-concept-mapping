"""Current embedding policy: keep clinicalmodernbert, exclude duplicate modernbert."""
import pandas as pd
ACTIVE_MODELS=('BCmodernbertST','bgem3dense','clinicalbert','clinicalmodernbert',
               'modernbertST1','modernbertST2','openai','umlsbert')

def exclude_duplicate_model(frame):
    mask=pd.Series(False,index=frame.index)
    for column in ['embedding','model','feat_model','pkl_filename','input_file','source_file','filename']:
        if column in frame:
            text=frame[column].fillna('').astype(str)
            mask |= text.eq('modernbert') | text.str.contains(r'(?:^|[/_])modernbert(?:[/_.]|$)',regex=True)
    # Legacy numbered aggregate: result5 is modernbert, result4 is clinicalmodernbert.
    if 'result' in frame:mask |= frame['result'].fillna('').astype(str).str.lower().eq('result5')
    return frame.loc[~mask].copy()
