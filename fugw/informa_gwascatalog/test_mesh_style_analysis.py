from pathlib import Path
import argparse
import json
import tempfile
import unittest

import numpy as np
import pandas as pd
from run_mesh_style_analysis import read_input, run_input, digest, make_split


def arguments(output):
    return argparse.Namespace(output_dir=output, eval_frac=.2, eval_seed=2026,
        seeds=[42], sample_fracs=[.05], comparison_frac=.05, cv_folds=5, cv_seed=2026,
        model_seed=2026, stages=['nonlinear'], models=['logistic'], nonlinear_features=['pi','C','M'],
        precision_ks=[10,50,100], cs=[1.], class_weight='balanced')


class MeshStyleTests(unittest.TestCase):
    def test_strict_labels_and_unknown_exclusion_preserve_row_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'input.csv'
            pd.DataFrame(dict(relation=['yes','related','no',None]*4,
                pi_score=np.arange(16),c_source=np.ones(16),m_source=np.ones(16))).to_csv(p,index=False)
            frame,audit=read_input(p)
            self.assertEqual(audit['n_excluded'],4)
            self.assertEqual(frame.row_id.tolist(),[v for v in range(16) if v%4!=3])
            self.assertEqual(frame.reference_label.tolist(),[1,0,0]*4)

    def test_training_prevalence_and_adaptive_cv(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'input.csv';args=arguments(root/'results')
            evaluation,training=make_split(120,.2,2026,[42],[.05])
            y=np.zeros(120,dtype=int);y[training[(42,.05)][:2]]=1;y[evaluation[:12]]=1
            rng=np.random.default_rng(3)
            pd.DataFrame(dict(relation=np.where(y,'yes','related'),
                pi_score=y+rng.normal(0,.5,120),c_source=rng.random(120),m_source=rng.random(120))).to_csv(p,index=False)
            item=dict(path=str(p),sha256=digest(p),embedding='test',pattern='alpha0.50_rho1_eps1e-03',alpha=.5,rho=1.,epsilon=.001)
            records,_=run_input((args,item))
            fitted=[r for r in records if r['learner']=='logistic']
            self.assertEqual({r['effective_cv_folds'] for r in fitted},{2})
            self.assertEqual({r['status'] for r in fitted},{'completed'})
            prediction=pd.read_csv(next((root/'results').rglob('predictions.csv')))
            self.assertAlmostEqual(prediction.calibrated_probability.mean(),1/3)
            self.assertAlmostEqual(prediction.reference_label.mean(),.5)
            before={p:p.stat().st_mtime_ns for p in (root/'results').rglob('predictions.csv')}
            run_input((args,item))
            self.assertEqual(before,{p:p.stat().st_mtime_ns for p in before})

    def test_insufficient_labels_are_explicitly_skipped(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=root/'input.csv';args=arguments(root/'results')
            pd.DataFrame(dict(relation=['yes']+['no']*119,
                pi_score=np.linspace(0,1,120),c_source=np.ones(120),m_source=np.ones(120))).to_csv(p,index=False)
            item=dict(path=str(p),sha256=digest(p),embedding='test',pattern='alpha0.50_rho1_eps1e-03',alpha=.5,rho=1.,epsilon=.001)
            records,_=run_input((args,item))
            fitted=[r for r in records if r['learner']=='logistic']
            self.assertEqual(len(fitted),1)
            self.assertEqual(fitted[0]['status'],'skipped')
            self.assertFalse(list((root/'results').rglob('predictions.csv')))
            second,_=run_input((args,item))
            self.assertEqual([r['status'] for r in second],['completed','skipped'])


if __name__=='__main__':unittest.main()
