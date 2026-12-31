"""Replay fixed V4 masks, report abstention separately from detection accuracy.
Usage: python experiments/evaluate_evidence_gate.py PROJECT OUTPUT
"""
import json,sys
from pathlib import Path
import numpy as np,joblib
project=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,str(project/'experiments'))
sys.path.insert(0,str(project/'rca-engine'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rca-engine'))
import final_research_evaluation as f
from evidence_policy import apply_evidence_policy
rows,info=f.read_campaign(f.CAMPAIGNS['v4'])
assert len(rows)==100 and info['test_run_ids']==['9c51ca08-aeec-586a-89e0-1356ceea1fbb']
bundle=joblib.load(project/'rca-engine'/'artifacts'/f.BUNDLES['V2'])
results={};detail=[]
for condition in ['none','payment_histogram_missing','downstream_outcomes_missing','both']:
 masked=f.distort(rows,condition)
 y,z,p=f.vectors(masked,bundle)
 gated=[];abstained=[]
 for row,raw,prob in zip(masked,z,p):
  pred={'model_name':'V2','cause_predictions':{c:{'detected':bool(a),'probability':float(b),'threshold':float(bundle['models'][c]['threshold'])} for c,a,b in zip(f.CAUSES,raw,prob)}}
  result=apply_evidence_policy(pred,row['telemetry'],row['request_outcomes'])
  gated.append([c in result['detected_causes'] for c in f.CAUSES]);abstained.append([c in result['insufficient_evidence_causes'] for c in f.CAUSES])
  detail.append({'trial_id':row['trial_id'],'mask':condition,'raw_detected':[c for c,a in zip(f.CAUSES,raw) if a],'gated_detected':result['detected_causes'],'abstained':result['insufficient_evidence_causes']})
 g=np.array(gated,dtype=bool);a=np.array(abstained,dtype=bool)
 results[condition]={'raw':f.metrics(y,z),'gated_detection_set':f.metrics(y,g),'coverage':{'total_label_decisions':int(a.size),'abstained_labels':int(a.sum()),'abstained_true_labels':int((a&y).sum()),'abstained_negative_labels':int((a&~y).sum()),'trials_with_abstentions':int(a.any(axis=1).sum()),'complete_decision_exact_matches':int(((g==y).all(axis=1)&~a.any(axis=1)).sum()),'raw_false_positive_labels_suppressed':int((z&~y&a).sum()),'raw_true_positive_labels_suppressed':int((z&y&a).sum())}}
(out/'summary.json').write_text(json.dumps({'cohort':info,'results':results},indent=2)+'\n')
(out/'decisions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in detail))
for c,v in results.items():print(c,v['raw']['exact_matches'],v['gated_detection_set']['exact_matches'],v['coverage'])
