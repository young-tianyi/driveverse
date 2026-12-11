import json,re,hashlib,time,random
def pairs(items):
 out={}
 for k,v in items:
  if k in out:raise ValueError('duplicate JSON key')
  out[k]=v
 return out
def reject(v):raise ValueError('nonfinite JSON')
def tokens(text):
 text=text.strip()
 if text.startswith('```'):
  m=re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```',text,re.S)
  if not m:raise ValueError('Ambiguous fence')
  text=m.group(1)
 values=[];i=0
 while i<len(text):
  if text[i].isspace() or text[i] in '{}[],:':i+=1;continue
  if text[i]=='"':
   v,end=json.JSONDecoder(strict=False).raw_decode(text,i);assert isinstance(v,str);values.append(('s',v));i=end;continue
  m=re.match(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|true|false|null',text[i:])
  if not m:raise ValueError('Unknown content token')
  values.append(('v',m.group(0)));i+=len(m.group(0))
 return values
def parse(text,original=None):
 raw=text;text=text.strip()
 if text.startswith('```'):
  m=re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```',text,re.S)
  if not m:raise ValueError('Ambiguous fence')
  text=m.group(1)
 answer=json.loads(text,object_pairs_hook=pairs,parse_constant=reject)
 if original is not None and tokens(original)!=tokens(text):raise ValueError('Correction changed original content tokens')
 return answer,dict(original_sha256=hashlib.sha256((original if original is not None else raw).encode()).hexdigest(),normalized_sha256=hashlib.sha256(text.encode()).hexdigest(),normalized_text=text,content_preserved=True)
def schema(cur):
 ids=[v['id'] for v in cur['search']['candidates'] if v['status']=='available'];assert ids
 p=dict(decision=dict(type='integer',enum=[cur['decision']]),observation_sha256=dict(type='string',enum=[cur['observation_sha256']]),candidate_id=dict(type='string',enum=ids),public_basis=dict(type='string'),next_check=dict(type='string'))
 return dict(type='object',properties=p,required=list(p),additionalProperties=False)
def validate(a,cur):
 assert isinstance(a,dict) and set(a)=={'decision','observation_sha256','candidate_id','public_basis','next_check'},'Response fields'
 assert type(a['decision']) is int and a['decision']==cur['decision'] and a['observation_sha256']==cur['observation_sha256'],'Wrong causal observation'
 for key in ['candidate_id','public_basis','next_check']:assert isinstance(a[key],str) and a[key].strip() and len(a[key])<=1500,'Invalid metadata'
 values=[q for q in cur['search']['candidates'] if q['id']==a['candidate_id'] and q['status']=='available'];assert len(values)==1,'Invalid candidate'
 return values[0]
def recover(prompt,image,folder,policy,absolute_deadline,event,output_schema,invoke=None,sleep=time.sleep,clock=time.monotonic):
 if invoke is None:
  raise ValueError('recover() requires an explicit invoke callable')
 from pathlib import Path
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);start=clock()
 for n in range(1,policy['max_attempts_per_decision']+1):
  remaining=min(policy['max_elapsed_seconds_per_decision']-(clock()-start),absolute_deadline-time.time())
  if remaining<1:raise TimeoutError('Bounded recovery deadline exhausted')
  r=invoke(prompt,image,folder/('attempt-%02d'%n),timeout=min(policy['per_attempt_timeout_seconds'],remaining),schema=output_schema);event(n,r)
  if r['success']:return r
  if not r['retryable']:raise RuntimeError('Nonrecoverable model transport/configuration failure; receipt retained')
  if n==policy['max_attempts_per_decision']:break
  remaining=min(policy['max_elapsed_seconds_per_decision']-(clock()-start),absolute_deadline-time.time())
  backoff=policy['backoff_seconds'][min(n-1,len(policy['backoff_seconds'])-1)]*(1+random.uniform(-.15,.15))
  if remaining<=backoff:raise TimeoutError('Bounded recovery time exhausted')
  sleep(backoff)
 raise TimeoutError('Bounded recovery attempts exhausted')
