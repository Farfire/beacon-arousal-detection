"""Indexing results must not promote exploratory candidates or lose decisions."""
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest

spec=importlib.util.spec_from_file_location('refresh_registry',Path(__file__).resolve().parents[1]/'experiments/refresh_registry.py')
registry=importlib.util.module_from_spec(spec);spec.loader.exec_module(registry)

class RegistryPreservation(unittest.TestCase):
 def test_refresh_keeps_approvals_and_decisions(self):
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);(root/'reports').mkdir()
   approved={'name':'approved','pooled':{'f1':.7}}
   public={'name':'public','public_f1':.745}
   existing={'name':'candidate','branch':'experiment/test','commit':'old','outcome':'not_promoted','next_step':'independent nights'}
   original={'entries':[existing],'local_champion':approved,'public_champion':public,'champions_by_protocol':{'cv_v1':approved}}
   index=root/'reports/research_index.json';index.write_text(json.dumps(original))
   result={'name':'candidate','status':'complete','pooled':dict(f1=.9,precision=.9,recall=.9,seconds=10),'folds':[dict(f1=.9)]*3,'params':{'protocol_version':'new_unapproved_protocol'}}
   def fake_git(*args,**kwargs):
    if args[0]=='worktree':return f'worktree {root}\nHEAD abc123\nbranch refs/heads/experiment/test'
    if args[0]=='ls-tree':return 'reports/candidate.json'
    if args[0]=='show':return json.dumps(result)
    raise AssertionError(args)
   with patch.object(registry,'ROOT',root),patch.object(registry,'git',fake_git):registry.main()
   actual=json.loads(index.read_text())
   for field in ('local_champion','public_champion','champions_by_protocol'):self.assertEqual(actual[field],original[field])
   self.assertEqual(actual['entries'][0]['outcome'],'not_promoted')
   self.assertEqual(actual['entries'][0]['next_step'],'independent nights')
   self.assertEqual(actual['entries'][0]['commit'],'abc123')
   self.assertNotIn('new_unapproved_protocol',actual['champions_by_protocol'])

if __name__=='__main__':unittest.main()
