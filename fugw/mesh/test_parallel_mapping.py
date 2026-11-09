"""Test GPU scheduling and restart behavior without GPUs or dense transport."""
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
import prepare_umlsbert_comparison as pipeline


class ParallelMappingTests(unittest.TestCase):
    def test_gpu_ownership_parallelism_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);active={};maximum={};global_max=[0];lock=threading.Lock();calls=[]
            jobs=[(0,1,.001,ratio) for ratio in ['0_2','0_4','0_6','0_8','1_0']]
            args=SimpleNamespace(gpus=['1','2','3'],device='cuda:0',threads=1)
            def run(command,**kwargs):
                self.assertEqual(command[0],sys.executable)
                gpu=kwargs['env']['CUDA_VISIBLE_DEVICES']
                with lock:
                    active[gpu]=active.get(gpu,0)+1
                    maximum[gpu]=max(maximum.get(gpu,0),active[gpu])
                    global_max[0]=max(global_max[0],sum(active.values()));calls.append(command)
                try:
                    if command[2].endswith('fugw_cpu_v8.py'):
                        self.assertEqual(command[command.index('--device')+1],'cuda:0')
                        ratio=Path(command[command.index('-ff1')+1]).stem.removeprefix('feat_source_')
                        path=base/'output/umlsbert/alpha0.00_rho1_eps1e-03'/f'feat_source_{ratio}_to_feat_target_{ratio}.pkl'
                        path.write_bytes(b'fake checkpoint for scheduling test')
                        time.sleep(.08)
                    else:
                        output=Path(command[command.index('--out_csv')+1])
                        pd.DataFrame({'pi_score':[.01]*15480,'c_source':[0.]*15480,'m_source':[0.]*15480}).to_csv(output,index=False)
                finally:
                    with lock:active[gpu]-=1
            with patch.object(pipeline,'BASE',base),patch.object(pipeline,'mapping_jobs',return_value=jobs),patch.object(pipeline.subprocess,'run',side_effect=run):
                pipeline.mappings(args)
                self.assertEqual(len(calls),10)
                self.assertGreater(global_max[0],1)
                self.assertTrue(all(value==1 for value in maximum.values()))
                pipeline.mappings(args)
                self.assertEqual(len(calls),10)
            status=json.loads((base/'embedding_comparison/umlsbert/status.json').read_text())
            self.assertEqual(status['status'],'all_mappings_completed')
            self.assertEqual(status['completed_fugw_mappings'],5)

    def test_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            base=Path(directory);args=SimpleNamespace(gpus=['2'],device='cuda:0',threads=1)
            with patch.object(pipeline,'BASE',base),patch.object(pipeline,'mapping_jobs',return_value=[(0,1,.001,'0_2')]),patch.object(
                pipeline.subprocess,'run',side_effect=subprocess.CalledProcessError(9,['fake'])):
                with self.assertRaisesRegex(RuntimeError,'Mapping failed'):pipeline.mappings(args)
            status=json.loads((base/'embedding_comparison/umlsbert/status.json').read_text())
            self.assertEqual(status['status'],'failed')
            self.assertEqual(status['completed_fugw_mappings'],0)


if __name__=='__main__':unittest.main()
