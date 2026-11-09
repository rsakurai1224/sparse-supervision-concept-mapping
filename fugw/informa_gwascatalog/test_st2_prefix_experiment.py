"""Small CPU checks for prefix pipeline; no downloads or API calls."""
from pathlib import Path
import json,tempfile,unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import run_st2_prefix_experiment as pipeline
REAL_BASE=Path(__file__).resolve().parent

class PrefixTests(unittest.TestCase):
    def test_rectangular_mapping_has_correct_source_ids_and_finite_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'base';(base/'input').mkdir(parents=True)
            rng=np.random.default_rng(9);source=rng.normal(size=(12,8)).astype('float32');source/=np.linalg.norm(source,axis=1,keepdims=True)
            target=np.concatenate([source,rng.normal(size=(3,8)).astype('float32')]);target/=np.linalg.norm(target,axis=1,keepdims=True)
            pd.DataFrame([[str(i),f'source {i}'] for i in range(12)]).to_csv(base/'input/Informa_trait_dic.tsv',sep='\t',header=False,index=False)
            pd.DataFrame([[str(i),f'target {i}'] for i in range(15)]).to_csv(base/'input/GWAScatalog_trait_dic.tsv',sep='\t',header=False,index=False)
            out=root/'output';p=out/'matrices'/'no_prefix';p.mkdir(parents=True)
            for role,vectors in [('source',source),('target',target)]:
                np.save(p/f'{role}_features.npy',vectors);np.save(p/f'{role}_geometry.npy',vectors@vectors.T)
            pattern=dict(pattern='alpha0.50_rho1_eps1e-03',alpha=.5,rho=1.,epsilon=.001)
            with patch.object(pipeline,'BASE',base):result=pipeline.map_one((str(out),'no_prefix',pattern,1))
            self.assertEqual(result['status'],'completed',result)
            folder=out/'mapping/no_prefix'/pattern['pattern'];c=pd.read_csv(folder/'candidates.csv')
            self.assertEqual(len(c),12);self.assertEqual(c.source_idx.nunique(),12);self.assertEqual(c.target_idx.nunique(),12)
            self.assertTrue(np.isfinite(c[['pi_score','c_source','m_source']]).all().all())
            self.assertTrue((c.source_id==c.source_idx).all())
            plan=np.load(folder/'transport.npy');self.assertEqual(plan.shape,(12,15))
            # Resume verifies hashes and does not recompute.
            with patch.object(pipeline,'BASE',base):again=pipeline.map_one((str(out),'no_prefix',pattern,1))
            self.assertEqual(again['status'],'completed')

    def test_missing_queue_explains_running_mapping_without_api_submission(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'mapping_status.json').write_text(json.dumps(dict(status='running',finished=0,total=12)))
            with self.assertRaisesRegex(SystemExit,'--wait-ready'):
                pipeline.wait_for_judge_queue(SimpleNamespace(output_dir=root,wait_ready=False))
            (root/'mapping_status.json').write_text(json.dumps(dict(status='completed',finished=12,total=12)))
            queue=dict(queue_dir=str(root/'queue'),unique_pending_pairs=3)
            (root/'judge_queue_current.json').write_text(json.dumps(queue))
            self.assertEqual(pipeline.wait_for_judge_queue(SimpleNamespace(output_dir=root)),queue)

    def test_unanimous_pairs_only_and_missing_never_becomes_negative(self):
        import sys
        from types import SimpleNamespace
        sys.path.insert(0,str(REAL_BASE/'medical_relation_cli'))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/'base';(base/'mesh_style_analysis').mkdir(parents=True)
            records=[]
            for i,relations in enumerate([['yes','no'],['yes','related']]):
                path=base/f'ref{i}.csv';pd.DataFrame(dict(source_label=['a','b'],target_label=['x','y'],relation=relations)).to_csv(path,index=False)
                records.append(dict(path=str(path),sha256=pipeline.sha(path)))
            (base/'mesh_style_analysis/config.json').write_text(json.dumps(dict(inputs=records)))
            out=root/'output';folder=out/'mapping/no_prefix/alpha0.10_rho1_eps1e-03';folder.mkdir(parents=True)
            pd.DataFrame(dict(source_label=['a','b','c'],target_label=['x','y','z'])).to_csv(folder/'candidates.csv',index=False)
            with patch.object(pipeline,'BASE',base):status=pipeline.labels(SimpleNamespace(output_dir=out))
            self.assertEqual(status['known_rows'],1);self.assertEqual(status['unknown_rows'],2)
            data=pd.read_csv(out/'judged/no_prefix/alpha0.10_rho1_eps1e-03/candidates_llmjudge_openai.csv',keep_default_na=False)
            self.assertEqual(data.relation.tolist(),['yes','','']);self.assertEqual(data.reference_origin.tolist(),['existing_unanimous','conflict','unseen'])

if __name__=='__main__':unittest.main()
