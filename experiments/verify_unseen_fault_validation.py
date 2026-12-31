"""Verify campaign protocol and independently recompute core results."""
import sys,json,hashlib
from pathlib import Path
from collections import Counter
import pandas as pd
root=Path(sys.argv[1]).resolve();p=Path(sys.argv[2]).resolve()
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
protocol=json.loads((p/'protocol.json').read_text());summary=json.loads((p/'summary.json').read_text())
assert summary['complete'] and summary['protocol_sha256']==sha(p/'protocol.json')
assert protocol['model_sha256']==sha(p/'frozen_models.joblib')
assert protocol['script_sha256']==sha(Path(__file__).with_name('unseen_fault_validation.py'))
assert protocol['evidence_policy_sha256']==sha(Path(__file__).parents[1]/'rca-engine/evidence_policy.py')
for name,h in {**protocol['training_sha256'],**protocol['source_sha256']}.items():assert sha(root/name)==h
assert sha(root/'rca-engine/artifacts/model_v2/six_cause_model_bundle_v2.joblib')==protocol['deployed_v2_sha256']
y=pd.read_csv(root/'datasets/model_v2/labels_train.csv').set_index('trial_id')
m=pd.Series(False,index=y.index)
for name,n in protocol['excluded_pair_rows'].items():
 sub=y[name.split('+')].eq(1).all(axis=1)&y.sum(axis=1).eq(2)
 assert int(sub.sum())==n
 m|=sub
assert set(y.index[m])==set(protocol['heldout_trial_ids'])
assert len(y[~m])==protocol['train_rows_matched']==276
records=[json.loads(line) for line in (p/'trials.jsonl').read_text().splitlines()]
assert len(records)==len(protocol['schedule'])==summary['valid']==38
assert len(set(r['trial_id'] for r in records))==38
for r,scheduled in zip(records,protocol['schedule']):
 assert r['valid'] and r['processes_stopped'] and r['schedule']==scheduled
 assert protocol['locked_utc']<=r['start_utc']<=r['end_utc']<=summary['finished_utc']
 truth=sorted(f'cause_{s}_{scheduled[s]}' for s in ['inventory','payment'] if scheduled[s]!='normal')
 assert r['truth']==truth
 assert len(r['http_observations'])==scheduled['budget']
 for svc in ['inventory','payment']:
  observed=[x[svc] for x in r['http_observations'] if x[svc] is not None]
  assert len(observed)==r['observations'][svc]['n']==r['observations'][svc]['metric_count']
  assert sum(z.startswith('5') for z in observed)==r['observations'][svc]['e']
 assert r['observations']['payment']['n']==sum(x['inventory'].startswith('2') for x in r['http_observations'])
 assert not(set(r['v2_gated']['insufficient_evidence_causes'])&set(r['v2_gated']['detected_causes']))
for group in ['all','primary','control','boundary']:
 subset=[r for r in records if group=='all' or r['schedule']['group']==group]
 for arm,v in summary['metrics'][group].items():
  exact=tp=fp=fn=0
  for r in subset:
   t=set(r['truth']);p_=set(r['predictions'][arm]);exact+=t==p_;tp+=len(t&p_);fp+=len(p_-t);fn+=len(t-p_)
  assert (v['n'],v['exact'],v['tp'],v['fp'],v['fn'])==(len(subset),exact,tp,fp,fn)
 a=summary['abstention'][group]
 assert a['abstained_labels']==sum(len(r['v2_gated']['insufficient_evidence_causes']) for r in subset)
 assert a['abstained_true_labels']==sum(len(set(r['truth'])&set(r['v2_gated']['insufficient_evidence_causes'])) for r in subset)
 assert a['abstained_trials']==sum(bool(r['v2_gated']['insufficient_evidence_causes']) for r in subset)
assert json.loads((p/'restoration.json').read_text())['verified']
print(f"Verified {len(records)} trials, {sum(len(r['http_observations']) for r in records)} real HTTP requests, pair exclusions, source/model/protocol hashes, schedule, exact-match/TP/FP/FN, abstentions, metric conservation and restoration.")
