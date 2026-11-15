"""Preregistered size-three grayscale morphology after unchanged smooth5 HGB."""
from multiscale import *
import json, hashlib, platform, time
import scipy, sklearn
from scipy.ndimage import minimum_filter1d, maximum_filter1d
from beacon.evaluation import CONFIG
OUT=ROOT/'reports/event_duration'
FITTED={}

def opening(s):
    return maximum_filter1d(minimum_filter1d(s,3,mode='nearest'),3,mode='nearest')

def transform(s,variant):
    if variant=='closing_opening3':
        s=minimum_filter1d(maximum_filter1d(s,3,mode='nearest'),3,mode='nearest')
    return opening(s)

class DurationClassifier:
    def __init__(self,seed,variant): self.seed=seed;self.variant=variant
    def fit(self,x,y):
        # Identical features/sample/seed across operators; reuse only within this process.
        if self.seed not in FITTED:
            model=builder(self.seed);model.fit(x,y);FITTED[self.seed]=model
        self.model=FITTED[self.seed]
        return self
    def predict_proba(self,x):
        s=uniform_filter1d(self.model.predict_proba(x)[:,1],5,mode='nearest')
        s=transform(s,self.variant)
        return np.column_stack([1-s,s])

def check_equivalence():
    rng=np.random.default_rng(42); cases=[]
    for length in range(1,8):
        for gap in range(1,5):
            cases.append(np.r_[np.zeros(5),np.ones(length)*.8,np.zeros(gap),np.ones(4)*.6,np.zeros(5)])
            cases.append(np.r_[np.ones(length)*.8,np.zeros(gap),np.ones(4)*.6])
    cases += [rng.uniform(size=100) for _ in range(20)]
    checks=0
    for s in cases:
        for t in [0.,.2,.5,.6,.8,1.]:
            for variant in ['opening3','closing_opening3']:
                b=(s>=t).astype(float)
                assert np.array_equal(transform(s,variant)>=t,transform(b,variant)>=.5)
                checks+=1
    # Interior length 1/2 events removed; >=3 retained. Boundary runs can survive.
    for n in range(1,8):
        s=np.r_[np.zeros(5),np.ones(n),np.zeros(5)]
        assert int(opening(s).sum())==(n if n>=3 else 0)
    assert opening(np.r_[1.,1.,np.zeros(5)]).sum()==2
    result={'threshold_equivalence_checks':checks,'interior_event_lengths_checked':list(range(1,8)), 'status':'passed','boundary_caveat':'nearest extension can preserve edge-touching runs shorter than 3 seconds; closing can also bridge edge-adjacent gaps.'}
    (OUT/'tests.json').write_text(json.dumps(result,indent=2)+'\n')

def main():
    OUT.mkdir(parents=True,exist_ok=True);check_equivalence()
    for variant in ['opening3','closing_opening3']:
        params={'feature_variant':'combined','feature_count':502,'model':MODEL,'smoothing_seconds':5,
          'operator':variant,'size':3,'mode':'nearest','order':'smooth5 then opening3' if variant=='opening3' else 'smooth5 then closing3 then opening3',
          'selection':'Two operators fixed before results; thresholds only from shared calibration grid.',
          'offline':'Full-night label-free normalization and future features unchanged; centered morphology additionally accesses up to 2 future seconds (opening) or 4 (closing then opening), in addition to smoothing/features.',
          'threads':2,'versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},
          'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'protocol_sha256':hashlib.sha256((ROOT/'configs/cv.json').read_bytes()).hexdigest()}
        run_experiment('hgb_smooth5_'+variant,feature_fn('combined'),lambda seed:DurationClassifier(seed,variant),params,OUT)
if __name__=='__main__':main()
