"""Index committed aggregate results across idea branches without merging code."""
from pathlib import Path
import subprocess,json,hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def git(*args,cwd=ROOT):
 return subprocess.check_output(['git',*args],cwd=cwd,text=True).strip()

def main():
 oldpath=ROOT/'reports/research_index.json';index=json.loads(oldpath.read_text())
 existing={e['name']:e for e in index.get('entries',[])};snapshots={};commits={}
 # Existing canonical branch attribution wins over inherited copies of a result.
 trees=[]
 for block in git('worktree','list','--porcelain').split('\n\n'):
  fields=dict(line.split(' ',1) for line in block.splitlines() if ' ' in line)
  if 'branch' not in fields:continue
  trees.append((Path(fields['worktree']),fields['branch'].removeprefix('refs/heads/'),fields['HEAD']))
 for folder,branch,commit in trees:
  commits[branch]=commit
  names=git('ls-tree','-r','--name-only','HEAD','--','reports',cwd=folder).splitlines()
  for name in names:
   if not name.endswith('.json') or '/registry_runs/' in name or name.endswith(('research_index.json','experiment_registry.json')):continue
   try:d=json.loads(git('show',f'HEAD:{name}',cwd=folder))
   except (ValueError,subprocess.CalledProcessError):continue
   if not isinstance(d,dict) or d.get('status','complete')!='complete' or 'pooled' not in d or len(d.get('folds',[]))!=3:continue
   key=d['name'];previous=existing.get(key)
   if previous and previous['branch']!=branch:continue
   protocol=d.get('protocol',d.get('cv_config',{}))
   entry={'name':key,'branch':branch,'commit':commit,'result_file':name,'pooled':d['pooled'],'fold_f1':[f['f1'] for f in d['folds']],'protocol_sha256':hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest(),'protocol_version':d.get('params',{}).get('protocol_version',protocol.get('protocol_version','cv_v1')),'status':'complete'}
   existing[key]=entry;snapshots[key]=d
 index['entries']=sorted(existing.values(),key=lambda d:d['pooled']['f1'],reverse=True)
 index['updated_at']=datetime.now(ZoneInfo('Europe/Paris')).isoformat();index['branch_commits']=commits
 versions=sorted(set(e.get('protocol_version','cv_v1') for e in index['entries']))
 index['champions_by_protocol']={v:next(e for e in index['entries'] if e.get('protocol_version','cv_v1')==v) for v in versions}
 index['local_champion']=index['champions_by_protocol'].get('cv_v1',index['entries'][0])
 index['active_ideas']=[{'branch':b,'status':'running_until_committed_results'} for _,b,_ in trees if b.startswith('experiment/') and not any(e['branch']==b for e in index['entries'])]
 oldpath.write_text(json.dumps(index,indent=2)+'\n')
 pd.DataFrame([{'name':e['name'],'branch':e['branch'],'commit':e['commit'],'f1':e['pooled']['f1'],'precision':e['pooled']['precision'],'recall':e['pooled']['recall'],'seconds':e['pooled']['seconds'],'protocol_version':e.get('protocol_version','cv_v1'),'result_file':e['result_file']} for e in index['entries']]).to_csv(ROOT/'reports/research_comparison.csv',index=False)
 out=ROOT/'reports/registry_runs';out.mkdir(exist_ok=True)
 for name,d in snapshots.items():(out/f'{name}.json').write_text(json.dumps(d,indent=2)+'\n')
 print('Indexed',len(index['entries']),'completed configurations from',len(commits),'branches; champion',index['local_champion']['name'])

if __name__=='__main__':main()
