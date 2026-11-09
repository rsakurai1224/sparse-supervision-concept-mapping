"""Small local checks: no downloaded weights and no paid API requests."""
from pathlib import Path
import importlib.util,json,tempfile,unittest
import numpy as np
import pandas as pd
from build_conditions import build
from run_simulation import fugw_candidates,evaluate,split_rows,COMBINATIONS,normalize_features
from summarize_results import summarize
BASE=Path(__file__).resolve().parent

class SimulationTests(unittest.TestCase):
    def test_design_truth_and_nested_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            build(BASE/'data/mesh_concepts.tsv',root,24,[101],[.25,.5,1],'C')
            conditions=pd.read_csv(root/'conditions.csv')
            original=pd.read_csv(root/'cohort101/source.tsv',sep='\t')
            previous=set()
            for item in conditions[conditions.kind.eq('definition')].itertuples():
                target=pd.read_csv(item.target,sep='\t')
                truth=pd.read_csv(root/f'cohort101/truth_{item.condition}.tsv',sep='\t')
                self.assertEqual(set(original.concept_ui),set(target.concept_ui))
                for pair in truth.itertuples():self.assertEqual(original.iloc[pair.source_row].concept_ui,target.iloc[pair.target_row].concept_ui)
                changed=set(target[target.changed].concept_ui)
                self.assertTrue(previous<=changed);previous=changed
                self.assertEqual(len(changed),round(24*item.changed_fraction))
    def test_feature_energy_is_dimension_independent_and_preserves_scale(self):
        rng=np.random.default_rng(18)
        for shape in [(24,768),(240,1024),(240,1536)]:
            x=rng.normal(size=shape)
            old=normalize_features(x,'column');new=normalize_features(x)
            self.assertAlmostEqual(float(np.mean(np.sum(new**2,axis=1))),1.,places=12)
            self.assertTrue(np.allclose(new,old/np.sqrt(np.mean(np.sum(old**2,axis=1)))))
        with self.assertRaises(ValueError):normalize_features(np.zeros((24,12)))

    def test_real_fugw_identity_and_alpha_zero(self):
        rng=np.random.default_rng(8);x=rng.normal(size=(24,12));x/=np.linalg.norm(x,axis=1,keepdims=True)
        order=rng.permutation(len(x));ids=np.arange(len(x)).astype(str)
        candidates,info=fugw_candidates(x,x[order],ids,ids[order],0,1,.001,5,200)
        self.assertTrue(candidates.reference_label.eq(1).all())
        self.assertTrue(np.allclose(candidates.c_source,0))
        self.assertAlmostEqual(info['geometry_spearman'],1)
        self.assertTrue(np.isfinite(candidates.m_source).all())
    def test_paired_probability_evaluation_and_report(self):
        rng=np.random.default_rng(4);n=100;y=rng.integers(2,size=n)
        d=pd.DataFrame(dict(source_row=np.arange(n),target_row=np.arange(n),reference_label=y,pi_score=y+rng.normal(size=n),c_source=1-y+rng.normal(size=n),m_source=1-y+rng.normal(size=n)))
        context=dict(model='synthetic_test_fixture',cohort_seed=101,condition='definition_1',kind='definition',changed_fraction=1.,alpha=.5,rho=1.,epsilon=.001,candidate_positive_rate=y.mean(),geometry_spearman=.6,loss_total=.1)
        metrics,predictions,fits=evaluate(d,[42,43],.4,.4,[.1,1],3,context)
        self.assertEqual(set(fits.feature_set),set(COMBINATIONS))
        for seed in [42,43]:
            train,test=split_rows(n,.4,.4,seed);self.assertFalse(set(train)&set(test))
            p=predictions[(predictions.label_seed==seed)&predictions.stage.eq('calibrated')]
            for _,g in p.groupby('feature_set'):self.assertAlmostEqual(g.probability.mean(),y[train].mean(),places=9)
            self.assertEqual(set(p.source_row),set(test))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);metrics.to_csv(root/'evaluation_summary.csv',index=False)
            (root/'completion.json').write_text(json.dumps(dict(status='completed',models=['synthetic_test_fixture'])))
            summarize(root)
            paired=pd.read_csv(root/'report/paired_gains_by_label_seed.csv')
            self.assertEqual(len(paired),8)
            row=paired.iloc[0]
            same=metrics[(metrics.label_seed==row.label_seed)&metrics.stage.eq('calibrated')].set_index('feature_set')
            self.assertAlmostEqual(row.brier_gain,same.loc['pi','brier']-same.loc['pi+C','brier'])
    def test_one_class_training_is_explicit_skip(self):
        n=30;d=pd.DataFrame(dict(source_row=np.arange(n),target_row=np.arange(n),reference_label=np.ones(n,dtype=int),pi_score=np.ones(n),c_source=np.zeros(n),m_source=np.zeros(n)))
        metrics,predictions,fits=evaluate(d,[42],.4,.4,[1],3,{})
        self.assertEqual(metrics.status.eq('skipped').sum(),7)
        self.assertTrue(predictions.empty and fits.empty)

if __name__=='__main__':unittest.main()
