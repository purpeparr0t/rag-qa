"""Isolated diagnostic test of the actual R5 formal candidate execution path."""
import random
import uuid
import numpy as np
import torch
import pandas as pd
import G6_R5_Formal_Experiment as formal
from G6_R5_Integrated_Runner import ExperimentInputs, SharedModelPool, read_json
from ragqa.evaluation import canonical_hash, atomic_json

class SimulatedInterruption(RuntimeError):
    pass

class DiagnosticInputs(ExperimentInputs):
    def questions_for_stage(self, stage):
        assert stage == 'FULL'
        return super().questions_for_stage(stage)[:3]

class InterruptPool(SharedModelPool):
    def create_generator(self, cfg):
        generator = super().create_generator(cfg)
        original = generator.answer
        calls = 0
        def interrupted(*args, **kwargs):
            nonlocal calls
            calls += 1
            # First call is warm-up, next two are measured predictions.
            if calls == 4:
                raise SimulatedInterruption('Intentional diagnostic interruption')
            return original(*args, **kwargs)
        generator.answer = interrupted
        return generator

def main():
    assert __debug__
    random.seed(formal.SEED)
    np.random.seed(formal.SEED)
    torch.manual_seed(formal.SEED)
    torch.set_num_threads(formal.THREADS)
    inputs = DiagnosticInputs()
    # Never write into the formal experiment directory.
    session = uuid.uuid4().hex[:12]
    formal.OUT = formal.ROOT / 'Runtime_Recovery_Tests' / session
    formal.OUT.mkdir(parents=True, exist_ok=False)
    fingerprint = 'DIAGNOSTIC_ONLY_' + session
    print('Diagnostic directory:', formal.OUT, flush=True)
    pool = SharedModelPool()
    summaries = []
    for cid in ('C01', 'C05', 'C09', 'C12'):
        summary = formal.run_candidate(inputs, pool, cid, 'FULL', fingerprint, session)
        assert summary['n_questions'] == 3
        summaries.append(summary)
    assert pool.model_loads == 1
    print('Runtime: 12/12 predictions; one model load: PASS', flush=True)
    # Separate directory and session for interruption/recovery.
    runtime_dir = formal.OUT
    formal.OUT = runtime_dir / 'Recovery'
    formal.OUT.mkdir()
    del pool
    cid = 'C09'
    path = formal.OUT / 'FULL' / cid / 'G6-FULL-C09-win-batool-v1.checkpoint.json'
    interrupted_pool = InterruptPool()
    try:
        formal.run_candidate(inputs, interrupted_pool, cid, 'FULL', fingerprint, session + '-interrupted')
    except SimulatedInterruption:
        print('Intentional interruption caught: PASS', flush=True)
    else:
        raise AssertionError('Expected interruption did not occur')
    before = read_json(path)
    assert len(before['results']) == 2
    assert before['results_sha256'] == canonical_hash(before['results'])
    del interrupted_pool
    recovery_pool = SharedModelPool()
    summary = formal.run_candidate(inputs, recovery_pool, cid, 'FULL', fingerprint, session + '-resumed')
    after = read_json(path)
    assert after['status'] == 'complete'
    assert len(after['results']) == 3
    assert after['results'][:2] == before['results']
    assert after['results_sha256'] == canonical_hash(after['results'])
    assert summary['n_questions'] == 3
    # Compare recovered predictions to uninterrupted C09 predictions.
    reference = read_json(runtime_dir / 'FULL' / cid / 'G6-FULL-C09-win-batool-v1.checkpoint.json')
    for a,b in zip(reference['results'], after['results']):
        for key in ('qid','prediction','em','f1','contains'):
            assert a['evaluation'][key] == b['evaluation'][key], key
    print('Recovery: 2 saved + 1 resumed; predictions and scores reproduced: PASS')
    report = {'stage':'G6.5-R5.6','status':'PASS','runtime_predictions':12,'recovery_predictions':3,'runtime_model_loads':1,'saved_predictions_preserved':2,'resumed_predictions':1,'evidence_alignment':True,'formal_generation_started':False,'held_out_test_evaluated':False,'diagnostic_only':True}
    atomic_json(runtime_dir / 'Runtime_Recovery_Report.json', report)
    print(report)
    print('G6.5-R5.6 STATUS: PASS')

if __name__ == '__main__':
    main()
