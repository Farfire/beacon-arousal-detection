"""Render the complete fixed ablation comparison without selecting new settings."""
from spectral_windows import *


def main():
    results={name:json.loads((OUT/f'{name}.json').read_text()) for name in SPECS}
    rows=[]
    for name,r in results.items():
        reference='ensemble_control' if name.endswith('_blend') else 'hgb_control'
        ref=results[reference]
        delta=[r['per_night'][str(n)]['f1']-ref['per_night'][str(n)]['f1'] for n in range(10)]
        rows.append(dict(name=name,pooled_f1=r['pooled']['f1'],precision=r['pooled']['precision'],recall=r['pooled']['recall'],fold_f1=[f['f1'] for f in r['folds']],cutoffs=[f['threshold'] for f in r['folds']],reference=reference,delta_pooled_f1=r['pooled']['f1']-ref['pooled']['f1'],night_delta_f1=delta,improved_nights=sum(d>0 for d in delta),worsened_nights=sum(d<0 for d in delta),thirds_positive_seconds=[[b['at_selected_cutoff']['positive_seconds'] for b in f['calibration_reliability']['thirds']] for f in r['folds']],thirds_own_cutoffs=[[b['own_cutoff'] for b in f['calibration_reliability']['thirds']] for f in r['folds']],elapsed_seconds=r['elapsed_seconds']))
    (OUT/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
    for row in rows:print(json.dumps(row),flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    chosen=['hgb_control','ensemble_control']+list(VARIANTS)+[v+'_blend' for v in VARIANTS]
    labels=['HGB control','Ensemble control','4s PSD','8s Welch','Bandpass +4s PSD','4s + CatBoost','8s + CatBoost','Bandpass4s + CatBoost']
    fig,axes=plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1,1.15]})
    values=[results[n]['pooled']['f1'] for n in chosen]
    axes[0].barh(labels[::-1],values[::-1],color=['#5b7184' if n.endswith('_control') else '#407f78' for n in chosen[::-1]])
    axes[0].set_xlim(0,1);axes[0].set_xlabel('Pooled F1 (0–1, all281520 development seconds)');axes[0].set_title('Fixed V1 spectral ablations')
    for i,v in enumerate(values[::-1]):axes[0].text(v+.008,i,f'{v:.4f}',va='center',fontsize=9)
    matrix=np.array([next(row['night_delta_f1'] for row in rows if row['name']==n) for n in chosen[2:]])
    limit=max(.01,float(np.abs(matrix).max()))
    im=axes[1].imshow(matrix,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
    axes[1].set_xticks(range(10),[str(i) for i in range(10)]);axes[1].set_yticks(range(6),labels[2:]);axes[1].set_xlabel('Validation night index (whole recordings)');axes[1].set_title('Per-night F1 change against matched control')
    fig.colorbar(im,ax=axes[1],label='ΔF1 (candidate−control); blends vs ensemble')
    fig.suptitle('Exploratory reused-night scores; calibration-only cutoffs',fontsize=12)
    fig.text(.01,.01,'Source: reports/spectral_windows/*.json · run2026-11-18 · same configs/cv.json · no Kaggle feedback selection',fontsize=8)
    fig.tight_layout(rect=[0,.04,1,.95]);fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
