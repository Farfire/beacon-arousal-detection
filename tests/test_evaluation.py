import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from beacon.evaluation import CONFIG,calibrate,metrics
class EvaluationTests(unittest.TestCase):
 def test_night_separation_and_coverage(self):
  validation=[]
  for fold in CONFIG['folds']:
   a,b,c=map(set,[fold['fit'],fold['calibration'],fold['validation']])
   self.assertFalse(a&b or a&c or b&c);self.assertEqual(a|b|c,set(range(10)));validation+=fold['validation']
  self.assertEqual(sorted(validation),list(range(10)))
 def test_calibration_finds_separation(self):
  y=np.array([0,0,1,1]);s=np.array([.1,.2,.7,.8]);t=calibrate(y,s)
  self.assertEqual(metrics(y,(s>=t).astype(int))['f1'],1.)
 def test_pooled_metric_is_not_fold_mean(self):
  a=metrics(np.array([1]),np.array([1]))['f1'];b=metrics(np.array([1]*9),np.zeros(9,dtype=int))['f1']
  pooled=metrics(np.ones(10,dtype=int),np.array([1]+[0]*9))['f1']
  self.assertNotEqual(pooled,(a+b)/2)
if __name__=='__main__':unittest.main()
