"""Longer contextual autoencoders and controlled DBSCAN refinements."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json,warnings,hashlib,traceback
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import anomaly
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports'/'anomaly_refinement'
OUT.mkdir(parents=True,exist_ok=True)
anomaly.OUT=OUT

OriginalDetector=anomaly.Detector
class AuditedDetector(OriginalDetector):
    def fit(self,x):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            super().fit(x)
        if self.params['kind']=='autoencoder':
            convergence_warnings=[str(w.message) for w in caught if issubclass(w.category,ConvergenceWarning)]
            self.details.update(converged_no_warning=not bool(convergence_warnings),
                stopped_before_iteration_limit=int(self.net.n_iter_)<self.params['max_iter'],
                convergence_warnings=convergence_warnings,
                final10_training_losses=[float(v) for v in self.net.loss_curve_[-10:]],
                convergence_definition='No sklearn ConvergenceWarning; training-loss stopping only, no validation subset.')
        for warning in caught:warnings.warn(str(warning.message),warning.category)
        return self
anomaly.Detector=AuditedDetector

AE_BASE={'kind':'autoencoder','feature_set':'context_changes','alpha':.001,
    'batch_size':256,'learning_rate_init':.001,'max_normal_fit_seconds':20000}
DB_BASE={'kind':'dbscan','feature_set':'context_changes','max_normal_fit_seconds':6000}
SPECS=[
 ('autoencoder_context8_iter150',{**AE_BASE,'hidden_layer_sizes':[32,8,32],'max_iter':150}),
 ('autoencoder_context16_iter300',{**AE_BASE,'hidden_layer_sizes':[48,16,48],'max_iter':300}),
 ('dbscan_context_pca8_q70_min15',{**DB_BASE,'pca_components':8,'min_samples':15,'eps_k_distance_quantile':.7}),
 ('dbscan_context_pca8_q95_min30',{**DB_BASE,'pca_components':8,'min_samples':30,'eps_k_distance_quantile':.95}),
 ('dbscan_context_pca16_q95_min30',{**DB_BASE,'pca_components':16,'min_samples':30,'eps_k_distance_quantile':.95}),
]


def main():
    selected=set(sys.argv[1:])
    for name,params in SPECS:
        if selected and name not in selected:continue
        print('START',name,flush=True)
        try:
            with threadpool_limits(limits=2):result=anomaly.run(name,params)
            result.update(refinement_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                sources=['https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html',
                         'https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html',
                         'https://scikit-learn.org/stable/modules/outlier_detection.html'],
                status='complete')
            (OUT/name/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        except Exception:
            failure={'name':name,'params':params,'status':'failed','traceback':traceback.format_exc()}
            (OUT/f'{name}_failure.json').write_text(json.dumps(failure,indent=2)+'\n')
            print(json.dumps(failure),flush=True)
    results=[json.loads(p.read_text()) for p in sorted(OUT.glob('*/result.json'))]
    (OUT/'summary.json').write_text(json.dumps([{'name':r['name'],'status':r['status'],
        'pooled':r['pooled'],'elapsed_seconds':r['elapsed_seconds'],
        'convergence':[f['fit_details'].get('converged_no_warning') for f in r['folds']]} for r in results],indent=2)+'\n')

if __name__=='__main__':main()
