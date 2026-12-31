"""Prospective additional-pair holdout local-process experiment on unchanged MicroserviceRCA services.
Usage: python prospective.py PROJECT NEW_OUTPUT
No Docker, network calls outside localhost, or Gemini. Freeze protocol/models before collection.
"""
from pathlib import Path
import sys,os,hashlib,json,random,time,subprocess,socket,contextlib,uuid,platform,datetime
from collections import Counter
import pandas as pd,numpy as np,requests,joblib,sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from prometheus_client.parser import text_string_to_metric_families
from scipy.stats import binomtest
root=Path(sys.argv[1]).resolve();out=Path(sys.argv[2]).resolve();out.mkdir(parents=True,exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,obj): (out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
features_path=root/'datasets/model_v2/features_train.csv';labels_path=root/'datasets/model_v2/labels_train.csv'
X=pd.read_csv(features_path).set_index('trial_id');Y=pd.read_csv(labels_path).set_index('trial_id').loc[X.index]
assert len(X)==309 and len(Y.columns)==6
causes=list(Y.columns);services=['inventory','payment']
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'rca-engine'))
sys.path.append(str(root/'rca-engine'))
from evidence_policy import apply_evidence_policy
from inference import RootCausePredictor
v2path=root/'rca-engine/artifacts/model_v2/six_cause_model_bundle_v2.joblib'
v2=RootCausePredictor(v2path)
pairs=[('inventory','latency','payment','error'),('inventory','intermittent_error','payment','latency'),('inventory','intermittent_error','payment','intermittent_error')]
holdout_mask=pd.Series(False,index=Y.index)
removed={}
for si,fi,sp,fp in pairs:
 labels={f'cause_{si}_{fi}',f'cause_{sp}_{fp}'}
 match=Y[list(labels)].eq(1).all(axis=1)&Y.sum(axis=1).eq(2)
 removed['+'.join(sorted(labels))]=int(match.sum())
 holdout_mask|=match
keep=~holdout_mask
assert all(Y.loc[keep,c].nunique()==2 for c in causes)
print('Exact pair exclusions',removed,'kept',int(keep.sum()),flush=True)
def train_block(s,rate):
 p='outcome_order_downstream_outcomes_'+s+'_';n=X[p+'responses_received'].fillna(0);e=X[p+'http_5xx'].fillna(0)
 return np.c_[X[s+'_avg_latency_s'].fillna(0),X[p+'client_timeouts'].fillna(0)>0,(e/n.where(n>0)).fillna(0) if rate else e,n>0]
models={}
for arm in ['count_rf','rate_rf','rate_tree','rate_rf_full']:
 for c in causes:
  s=c.split('_')[1]
  m=DecisionTreeClassifier(max_depth=3,min_samples_leaf=2,random_state=42) if arm=='rate_tree' else RandomForestClassifier(n_estimators=400,min_samples_leaf=2,class_weight='balanced_subsample',random_state=42,n_jobs=1)
  models[(arm,c)]=m.fit(train_block(s,arm!='count_rf') if arm=='rate_rf_full' else train_block(s,arm!='count_rf')[keep.to_numpy()],Y[c] if arm=='rate_rf_full' else Y.loc[keep,c])
joblib.dump(models,out/'frozen_models.joblib',compress=3)
schedule=[]
profiles=[
 ('latency_payment_error','latency','error',0,0,.22,0,'primary'),
 ('inventory_error_rate_payment_latency','intermittent_error','latency',.27,0,0,.24,'primary'),
 ('asymmetric_intermittent','intermittent_error','intermittent_error',.55,.14,0,0,'primary'),
 ('normal','normal','normal',0,0,0,0,'control'),
 ('weak_inventory_error','intermittent_error','normal',.05,0,0,0,'control'),
 ('weak_payment_error','normal','intermittent_error',0,.05,0,0,'control'),
 ('blocked_payment_fault','error','latency',0,0,0,.24,'boundary'),
 ('blocked_payment_normal','error','normal',0,0,0,0,'boundary'),
]
for name,im,pm,ir,pr,il,pl,group in profiles:
 for budget in [12,30]:
  for rep in range(3 if group=='primary' else 2):
   schedule.append(dict(profile=name,inventory=im,payment=pm,irate=ir,prate=pr,idelay=il,pdelay=pl,budget=budget,rep=rep+1,group=group))
rng=random.Random(20261225);rng.shuffle(schedule)
for i,m in enumerate(schedule):
 m.update(trial_order=i+1,inventory_seed=rng.randrange(2**32),payment_seed=rng.randrange(2**32))
protocol=dict(locked_utc=now(),research_question='Compose additional fault pairs at new budgets; test matched training holdouts and explicit evidence abstention',primary='18 new primary trials; compare count_rf/rate_rf/rate_tree with all exact target pairs removed from common historical training, at fixed 0.5. Compare original deployed V2 and full-training rate_rf_full descriptively; fixed rules, no tuning; report all trials.',secondary='12 controls including weak 5% intermittent faults; 8 zero-exposure trials (latent Payment fault vs normal Payment); report strict exact-match and label-wise metrics; separately report evidence coverage and abstention, never count abstention as correct detection.',plan='38 trials; fresh real HTTP service processes, sequential 12/30 request budgets, fixed latency .22/.24 s, random seeded ordering, metrics endpoint counters not Prometheus window estimates. No Docker or Gemini. Primary 3x2x3, controls 3x2x2, boundary 2x2x2.',acceptance='No outcome-based exclusion; technical errors retained and stop without retries. Verify actual configured modes/delays, count conservation, final normal restoration.',preprocessing='Observed handler latency, counts or proportions, response presence, timeout flag; V2 actual predictor on exact counter deltas and request outcome headers (zero-exposure outcome key absent as in archive). Preserve original V2 threshold. Gate uses only observed outcomes and metrics and never ground truth.',schedule=schedule,train_rows_total=len(X),train_rows_matched=int(keep.sum()),excluded_pair_rows=removed,heldout_trial_ids=Y.index[holdout_mask].tolist(),training_sha256={str(p.relative_to(root)):sha(p) for p in [features_path,labels_path]},source_sha256={f'services/{s}/main.py':sha(root/f'services/{s}/main.py') for s in ['order']+services},deployed_v2_sha256=sha(v2path),model_sha256=sha(out/'frozen_models.joblib'),script_sha256=sha(Path(__file__)),evidence_policy_sha256=sha(Path(__file__).resolve().parent.parent/'rca-engine'/'evidence_policy.py'),environment={'python':platform.python_version(),'sklearn':sklearn.__version__,'requests':requests.__version__,'platform':platform.platform()})
write('protocol.json',protocol)
print('LOCKED',sha(out/'protocol.json'),len(schedule),'trials',flush=True)
# Real local services, actual code and environmental controls. Use no inherited application secrets.
def free_port():
 with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
ports={s:free_port() for s in ['order']+services}
assert len(set(ports.values()))==3
urls={s:'http://127.0.0.1:'+str(port) for s,port in ports.items()}
sess=requests.Session();sess.trust_env=False
def get(s,path):return sess.get(urls[s]+path,timeout=10)
def launch(s,mode='normal',rate=0,seed=0,delay=0):
 env={k:v for k,v in os.environ.items() if k in ['PATH','HOME','PYTHONPATH','PYTHONHOME','LANG','LC_ALL','LD_LIBRARY_PATH']}
 env.update(PYTHONUNBUFFERED='1',NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
 if s=='order': env.update(INVENTORY_URL=urls['inventory']+'/stock',PAYMENT_URL=urls['payment']+'/pay')
 elif s=='inventory':env.update(INVENTORY_FAULT_MODE=mode,INVENTORY_FAILURE_RATE=str(rate),INVENTORY_FAULT_DELAY_MIN=str(delay),INVENTORY_FAULT_DELAY_MAX=str(delay))
 else:env.update(FAULT_MODE=mode,FAILURE_RATE=str(rate),FAULT_DELAY_MIN=str(delay),FAULT_DELAY_MAX=str(delay))
 code='import main,random,uvicorn;random.seed('+str(seed)+');uvicorn.run(main.app,host="127.0.0.1",port='+str(ports[s])+',log_level="error",access_log=False)'
 with (out/'service.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,'-c',code],cwd=root/f'services/{s}',env=env,stdout=log,stderr=log)
 try:
  end=time.monotonic()+12
  while time.monotonic()<end:
   if p.poll() is not None:raise RuntimeError(f'{s} exited {p.returncode}')
   try:
    r=get(s,'/health'); h=r.json()
    if r.status_code==200:
     assert h['status']=='healthy'
     if s!='order':assert h['fault_mode']==mode and h['failure_rate']==rate and h['delay_min']==delay and h['delay_max']==delay
     return p,h
   except (requests.RequestException,ValueError):pass
   time.sleep(.08)
  raise RuntimeError(f'{s} did not become ready')
 except BaseException:
  p.terminate();p.wait(timeout=8);raise
def stop(p):
 if p.poll() is None:
  p.terminate()
  try:p.wait(timeout=8)
  except subprocess.TimeoutExpired:p.kill();p.wait()
def metric_snapshot(s,path):
 r=get(s,'/metrics');r.raise_for_status()
 vals={'count':0.,'sum':0.,'status':{}}
 for fam in text_string_to_metric_families(r.text):
  for sm in fam.samples:
   if sm.labels.get('handler')!=path or sm.labels.get('method')!='GET':continue
   if sm.name=='http_request_duration_seconds_count':vals['count']+=sm.value
   elif sm.name=='http_request_duration_seconds_sum':vals['sum']+=sm.value
   elif sm.name=='http_requests_total':vals['status'][sm.labels['status']]=sm.value
 return vals
paths={'order':'/order','inventory':'/stock','payment':'/pay'}
def observed(m):
 a={}
 for s in services:a[s]={'responses':Counter(),'attempted':0,'timeouts':0,'other':0}
 orders=Counter();requests_log=[]
 for _ in range(m['budget']):
  r=get('order','/order');h=r.headers;orders[str(r.status_code)]+=1
  downstream={s:h.get('X-'+s.capitalize()+'-Status') for s in services}
  failed=h.get('X-Downstream-Service')
  if failed in services:downstream[failed]=h.get('X-Downstream-Outcome')
  for s,v in downstream.items():
   if v is None:continue
   a[s]['attempted']+=1
   if v.isdigit():a[s]['responses'][v]+=1
   elif v=='timeout':a[s]['timeouts']+=1
   else:a[s]['other']+=1
  requests_log.append({'order_status':r.status_code,'inventory':downstream['inventory'],'payment':downstream['payment']})
  assert downstream['inventory'] is not None and r.status_code in [200,502,504]
 return a,orders,requests_log
def summarize(a,before,after):
 obs={}
 for s in services:
  n=sum(a[s]['responses'].values());e=sum(v for k,v in a[s]['responses'].items() if 500<=int(k)<600);cnt=after[s]['count']-before[s]['count'];sm=after[s]['sum']-before[s]['sum']
  assert cnt==n and a[s]['other']==0 and a[s]['timeouts']==0 and a[s]['attempted']==n,(s,n,cnt,a[s])
  status=after[s]['status'];prior=before[s]['status']
  for group in ['2xx','5xx']:
   actual=sum(v for k,v in a[s]['responses'].items() if k[0]==group[0])
   measured=sum(v-prior.get(k,0) for k,v in status.items() if k.startswith(group[0]))
   assert actual==measured,(s,group,actual,measured)
  obs[s]=dict(n=n,e=e,avg_latency_s=sm/cnt if cnt else None,timeout=a[s]['timeouts'],attempted=a[s]['attempted'],metric_count=cnt,metric_sum_s=sm)
 return obs
def infer(obs):
 scores={};pred={}
 for arm in ['count_rf','rate_rf','rate_tree','rate_rf_full']:
  scores[arm]={}
  for c in causes:
   o=obs[c.split('_')[1]];n=o['n'];e=o['e']
   z=[[o['avg_latency_s'] or 0,int(o['timeout']>0),e if arm=='count_rf' else e/n if n else 0,int(n>0)]]
   scores[arm][c]=float(models[(arm,c)].predict_proba(z)[0][1])
  pred[arm]=[c for c in causes if scores[arm][c]>=.5]
 rules=[]
 for s,o in obs.items():
  if (o['avg_latency_s'] or 0)>.05 or o['timeout']:rules.append('cause_'+s+'_latency')
  if o['n'] and o['n']==o['e']:rules.append('cause_'+s+'_error')
  elif o['e']:rules.append('cause_'+s+'_intermittent_error')
 pred['rules']=sorted(rules)
 return pred,scores
def make_payload(obs,orders,requests_log,before,after):
 def outcome(c):
  n=sum(c.values())
  return dict(attempted=n,responses_received=n,http_2xx=sum(v for k,v in c.items() if k.startswith('2')),http_3xx=0,http_4xx=0,http_5xx=sum(v for k,v in c.items() if k.startswith('5')),other_status=0,client_errors=0,client_timeouts=0,http_status_codes=dict(c))
 telemetry={}
 for svc in ['order']+services:
  n=after[svc]['count']-before[svc]['count'];e=sum(v-before[svc]['status'].get(k,0) for k,v in after[svc]['status'].items() if k.startswith('5'))
  assert n==(sum(orders.values()) if svc=='order' else obs[svc]['n'])
  assert e==(sum(v for k,v in orders.items() if k.startswith('5')) if svc=='order' else obs[svc]['e'])
  telemetry[svc]=dict(avg_latency_s=(after[svc]['sum']-before[svc]['sum'])/n if n else None,error_count=e if n else None,error_ratio=e/n if n else None,http_request_count=n if n else None,request_count=n if n else None)
 ro=outcome(orders);ro['downstream_outcomes']={svc:outcome(Counter(r[svc] for r in requests_log if r[svc] is not None)) for svc in services if obs[svc]['n']}
 return telemetry,{'order':ro}

records=[];order=None;error=None
try:
 order,_=launch('order')
 for m in schedule:
  procs=[];stage='launch'
  rec={'trial_id':str(uuid.uuid4()),'schedule':m,'start_utc':now(),'valid':False}
  try:
   health={}
   for s in services:
    p,h=launch(s,m[s],m['irate' if s=='inventory' else 'prate'],m[s+'_seed'],m['idelay' if s=='inventory' else 'pdelay']);procs.append(p);health[s]=h
   rec['health']=health;stage='measurement'
   before={s:metric_snapshot(s,paths[s]) for s in ['order']+services}
   a,orders,requests_log=observed(m)
   after={s:metric_snapshot(s,paths[s]) for s in ['order']+services}
   obs=summarize(a,before,after)
   # Validate outcome identity conservation, not expected fault outcomes.
   assert obs['inventory']['n']==m['budget'] and obs['payment']['n']==sum(v for k,v in a['inventory']['responses'].items() if k.startswith('2'))
   truth=sorted('cause_'+s+'_'+m[s] for s in services if m[s]!='normal')
   pred,scores=infer(obs)
   telemetry,outcomes=make_payload(obs,orders,requests_log,before,after)
   original=v2.predict(telemetry,outcomes)
   pred['deployed_v2']=original['detected_causes']
   gated=apply_evidence_policy(original,telemetry,outcomes)
   pred['v2_evidence_gate']=gated['detected_causes']
   rec.update(observations=obs,order_status=dict(orders),http_observations=requests_log,metrics_before=before,metrics_after=after,truth=truth,predictions=pred,scores=scores,v2_raw=original,v2_gated=gated,telemetry=telemetry,request_outcomes=outcomes,valid=True)
  except BaseException as ex:
   rec.update(error=f'{stage}: {type(ex).__name__}: {ex}')
   raise
  finally:
   for p in reversed(procs):stop(p)
   rec['end_utc']=now();rec['processes_stopped']=all(p.poll() is not None for p in procs)
   records.append(rec)
   with (out/'trials.jsonl').open('a') as f:f.write(json.dumps(rec,allow_nan=False)+'\n')
  print('trial',m['trial_order'],m['profile'],m['budget'], 'valid',flush=True)
 # Restore and verify normal after campaign. No external containers touched.
 procs=[];normal={}
 try:
  for s in services:
   p,h=launch(s);procs.append(p);normal[s]=h
  assert get('order','/order').status_code==200
  write('restoration.json',dict(verified=True,health=normal,order_status=200,utc=now()))
 finally:
  for p in reversed(procs):stop(p)
except BaseException as e:
 error=f'{type(e).__name__}: {e}';print(error,flush=True)
finally:
 if order:stop(order)
 sess.close()
# Score all valid rows; incomplete run means protocol unsuccessful, no cherry picking.
valid=[r for r in records if r['valid']]
rows=[]
for r in valid:
 m=r['schedule'];row={k:m[k] for k in ['trial_order','profile','group','budget','rep']}
 row['trial_id']=r['trial_id'];row['truth']=';'.join(r['truth'])
 for s,o in r['observations'].items():
  for k,v in o.items():row[s+'_'+k]=v
 for arm,p in r['predictions'].items():row[arm]=';'.join(sorted(p));row[arm+'_exact']=set(p)==set(r['truth'])
 rows.append(row)
pd.DataFrame(rows).to_csv(out/'predictions.csv',index=False)
def stat(rs,arm):
 n=len(rs);tp=fp=fn=correct=0;pl={c:dict(support=0,tp=0,fp=0,fn=0) for c in causes}
 for r in rs:
  y=set(r['truth']);p=set(r['predictions'][arm]);correct+=y==p;tp+=len(y&p);fp+=len(p-y);fn+=len(y-p)
  for c,d in pl.items():d['support']+=c in y;d['tp']+=c in y&p;d['fp']+=c in p-y;d['fn']+=c in y-p
 return dict(n=n,exact=int(correct),micro_f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,tp=tp,fp=fp,fn=fn,per_label=pl)
summary={}
for g,rs in [('all',valid)]+[(g,[r for r in valid if r['schedule']['group']==g]) for g in ['primary','control','boundary']]+[(f'primary_budget_{b}',[r for r in valid if r['schedule']['group']=='primary' and r['schedule']['budget']==b]) for b in [12,30]]:
 summary[g]={arm:stat(rs,arm) for arm in ['count_rf','rate_rf','rate_tree','rate_rf_full','rules','deployed_v2','v2_evidence_gate']}
for profile in sorted({r['schedule']['profile'] for r in valid}):
 summary[profile]={arm:stat([r for r in valid if r['schedule']['profile']==profile],arm) for arm in ['count_rf','rate_rf','rate_tree','rate_rf_full','rules','deployed_v2','v2_evidence_gate']}
abstention={}
for group in ['all','primary','control','boundary']:
 subset=[r for r in valid if group=='all' or r['schedule']['group']==group]
 abstained=[(r,c) for r in subset for c in r['v2_gated']['insufficient_evidence_causes']]
 abstention[group]=dict(trials=len(subset),abstained_trials=sum(bool(r['v2_gated']['insufficient_evidence_causes']) for r in subset),label_decisions=len(subset)*len(causes),abstained_labels=len(abstained),abstained_true_labels=sum(c in r['truth'] for r,c in abstained),abstained_negative_labels=sum(c not in r['truth'] for r,c in abstained))
primary=[r for r in valid if r['schedule']['group']=='primary'];discord=[0,0]
for r in primary:
 ce=set(r['predictions']['count_rf'])==set(r['truth']);re=set(r['predictions']['rate_rf'])==set(r['truth']);discord[0]+=re and not ce;discord[1]+=ce and not re
write('summary.json',dict(complete=len(valid)==len(schedule) and error is None,attempts=len(records),valid=len(valid),error=error,protocol_sha256=sha(out/'protocol.json'),finished_utc=now(),metrics=summary,abstention=abstention,paired_primary=dict(rate_only=discord[0],count_only=discord[1],exact_binomial_p=binomtest(discord[0],sum(discord)).pvalue if sum(discord) else 1.0)))
print('RESULT',json.dumps({g:{a:(s['exact'],s['n'],s['micro_f1']) for a,s in am.items()} for g,am in summary.items()}),flush=True)
if error:sys.exit(1)
