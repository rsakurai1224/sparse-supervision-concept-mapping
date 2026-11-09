"""Small recovery tests; never run a real dense FUGW optimization."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import fugw_cpu_v8 as pipeline


class FakeMapping:
    calls=0
    def __init__(self,alpha,rho,eps):self.alpha=alpha
    def fit(self,source,target,*args,**kwargs):
        type(self).calls+=1
        self.pi=torch.full((source.shape[1],target.shape[1]),1/(source.shape[1]*target.shape[1]))
        self.loss={k:[v] for k,v in dict(total=.1,gromov_wasserstein=0. if self.alpha==0 else .02,
                   wasserstein=.1,regularization=0.,marginal_constraint_dim1=0.,marginal_constraint_dim2=0.).items()}


class RecoveryTests(unittest.TestCase):
    def test_resume_after_diagnostic_failure_and_reject_changed_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);x=np.asarray([[1.,0.],[0.,1.],[1.,1.]],dtype=np.float32)
            paths=[]
            for name,array in [('s',x),('t',x),('ds',x@x.T),('dt',x@x.T)]:
                path=root/(name+'.csv');np.savetxt(path,array,delimiter=',');paths.append(str(path))
            checkpoint=str(root/'transport.checkpoint')
            FakeMapping.calls=0
            with patch.object(pipeline,'FUGW',FakeMapping),patch.object(
                pipeline,'node_structural_contributions_source',side_effect=AssertionError('Unnecessary alpha=0 structural work')):
                with patch.object(pipeline,'node_mass_mismatch_kl',side_effect=RuntimeError('simulated interruption')):
                    with self.assertRaisesRegex(RuntimeError,'simulated interruption'):
                        pipeline.compute_fugw_from_embeddings_fugw(*paths,alpha=0.,rho=1.,eps=.001,device='cpu',transport_checkpoint=checkpoint)
                self.assertTrue(Path(checkpoint).exists())
                result=pipeline.compute_fugw_from_embeddings_fugw(*paths,alpha=0.,rho=1.,eps=.001,device='cpu',transport_checkpoint=checkpoint)
                self.assertEqual(FakeMapping.calls,1)
                np.testing.assert_array_equal(result['C_source'],np.zeros(3))
                self.assertTrue(np.isfinite(result['M_source']).all())
                with self.assertRaisesRegex(ValueError,'differ'):
                    pipeline.compute_fugw_from_embeddings_fugw(*paths,alpha=0.,rho=10.,eps=.001,device='cpu',transport_checkpoint=checkpoint)


if __name__=='__main__':unittest.main()
