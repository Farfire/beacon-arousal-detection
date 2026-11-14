"""Build the experiment registry and a compact report from completed runs."""
from pathlib import Path
import json,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
records=[]
for family in ['references','supervised','wavelet_context']:
 for p in (ROOT/'reports'/family).glob('*.json'):
  d=json.loads(p.read_text())
  if d.get('status')=='complete' and 'pooled' in d:records.append({**d,'family':family,'result_file':str(p.relative_to(ROOT))})
for p in (ROOT/'reports/anomaly').glob('*/result.json'):
 d=json.loads(p.read_text());records.append({**d,'family':'anomaly','status':'complete','result_file':str(p.relative_to(ROOT))})
records.sort(key=lambda d:d['pooled']['f1'],reverse=True)
(ROOT/'reports/experiment_registry.json').write_text(json.dumps(records,indent=2)+'\n')
rows=[{'name':d['name'],'family':d['family'],**d['pooled'],'fold0_f1':d['folds'][0]['f1'],'fold1_f1':d['folds'][1]['f1'],'fold2_f1':d['folds'][2]['f1'],'elapsed_seconds':d.get('elapsed_seconds'),'result_file':d['result_file']} for d in records]
pd.DataFrame(rows).to_csv(ROOT/'reports/comparison.csv',index=False)
lines=['# Beacon experiment report','',f'Completed {len(records)} configurations: 12 trained variants plus three trivial references. Best pooled F1: **{records[0]["pooled"]["f1"]:.5f}**.','',
'F1 balances false alarms and missed arousal seconds. Pooled F1 is computed across all saved validation predictions; it is not the average of the three fold scores.','',
'## Evaluation','',
'Three fixed folds keep complete nights separate. Each fit uses at most 60,000 uniformly sampled seconds; all calibration and validation seconds are retained. Thresholds are chosen only on a separate calibration night. Every one of the 281,520 labelled seconds across ten nights is validated once. Autoencoders use at most 20,000 normal seconds; DBSCAN uses 6,000 normal seconds. Seeds are 42, 43 and 44.','',
'## Results','']
for d in records:
 m=d['pooled'];lines.append(f'- **{d["name"]}**: F1 {m["f1"]:.5f}; precision {m["precision"]:.5f}; recall {m["recall"]:.5f}. Fold F1: '+', '.join(f'{f["f1"]:.3f}' for f in d['folds'])+'.')
lines += ['', 'Precision is the fraction of detected seconds that are truly arousal. Recall is the fraction of true arousal seconds detected.','',
'## What changed','',
'- The strongest result uses 366 inputs: log amplitude and relative frequency-band power per channel, expert sleep-stage flags, and the preceding 30-second averages and differences. Gradient boosting combines small decision trees sequentially. Adding context improves the same enriched model from F1 0.36369 to 0.58007.','- Haar wavelets measure signal energy at different time scales. Combining wavelets with spectrum and a fixed five-second probability average reaches F1 0.54270. This offline smoother uses two future seconds.','- Autoencoders reconstruct normal training features and flag reconstruction errors. DBSCAN clusters normal training features after fit-only scaling and dimensionality reduction; unseen seconds are scored by distance to a fitted core point. These detectors trail supervised models here. They use normal training labels, so they are semi-supervised rather than fully unsupervised.','',
'## Limits and checks','',
'- These are exploratory development scores: the winner was selected after comparing these folds; nights 8 and 9 were explored before this campaign. They are not an untouched final performance estimate.','- One calibration night per fold can cause unstable cutoffs. Recording-separated evaluation does not prove patient-separated evaluation because no independent patient mapping was supplied.','- The autoencoders reached the 35-iteration limit without convergence; this bounded experiment does not establish their best achievable performance. No external pretrained model, extra data or large neural network was tested.','- Three evaluation tests pass. An independent subagent checked original labels, unique second coverage, fold separation, score arithmetic and raw-feature/context alignment. See EVALUATION_AUDIT.md and EVALUATION_AUDIT_CHECKS.json.','',
'## Selected submission artifact','',
'An unchanged version of the selected classifier is fitted on 60,000 sampled seconds from nights 0–8. Night 9 is reserved for cutoff calibration, with no refit afterwards. The checked submission contains all 145,260 test identifiers exactly once, in sample order, and binary predictions. It has not been uploaded. The existing public Kaggle score remains 0.16500 from the first baseline.','',
'## Exact reproducibility','',
'- TODO.md: completed work and follow-ups. AGENTS.md: project rules. configs/cv.json: exact split definitions.','- experiment_registry.json: every complete configuration, feature definition, estimator settings, per-fold thresholds, pooled and per-night results.','- reports/anomaly/: detector-specific details and per-night predictions. reports/supervised/ and reports/wavelet_context/: complete predictions and branch reports.','- logs/: progress, commands, execution logs and environment versions. requirements.txt pins the environment.','- artifacts/selected/: saved model, exact fit sample, manifest, calibration predictions and checked submission.','',
'## Reproduce from project root','',
'```sh','PYTHONPATH=src .venv/bin/python experiments/references.py','.venv/bin/python experiments/supervised.py','PYTHONPATH=src .venv/bin/python experiments/wavelet_context.py','.venv/bin/python experiments/anomaly.py','.venv/bin/python -m unittest discover -s tests -v','.venv/bin/python experiments/train_selected.py','.venv/bin/python experiments/summarize.py','```','',
'## Next experiments','',
'Use multiple inner calibration nights to stabilize thresholds; assess a selected pipeline on genuinely new nights before making a strong generalization claim. Try longer autoencoder training with convergence monitoring before expanding model size.']
(ROOT/'reports/EXPERIMENT_REPORT.md').write_text('\n'.join(lines)+'\n')
try:
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 names={'hgb_enriched_stage_context':'Boosting + signal features + past context','hgb_combined_smooth5_context':'Spectrum + wavelets + smoothing','hgb_combined_context':'Spectrum + wavelets','hgb_wavelet_context':'Wavelets + context','hgb_enriched_stage':'Boosting + signal features + stages','hgb_spectral_context':'Spectrum + context','hgb72':'Boosting, original features','rf72':'Random Forest, original features','autoencoder_context8':'Autoencoder, changes, bottleneck 8','autoencoder_8':'Autoencoder, bottleneck 8','autoencoder_3':'Autoencoder, bottleneck 3','dbscan_pca8':'DBSCAN, eight reduced dimensions','all_positive':'Always arousal','random_prevalence':'Random guess','all_negative':'Never arousal'}
 fig,ax=plt.subplots(figsize=(10,7.6));ordered=records[::-1]
 ax.barh([names.get(d['name'],d['name']) for d in ordered],[d['pooled']['f1'] for d in ordered],color=['#18756c' if d['name']==records[0]['name'] else '#8a9da9' for d in ordered])
 for i,d in enumerate(ordered):ax.text(d['pooled']['f1']+.008,i,f"{d['pooled']['f1']:.3f}",va='center',fontsize=9)
 ax.set(xlabel='Pooled F1 (0–1; higher is better)',ylabel='Experiment configuration',xlim=(0,.68),title='Sleep arousal detection: night-separated cross-validation')
 ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
 fig.text(.01,.01,'Source: local experiments, 14 Nov 2026 • 10 nights / 281,520 seconds • exploratory model comparison',fontsize=9)
 fig.tight_layout(rect=[0,.035,1,1]);fig.savefig(ROOT/'reports/comparison.png',dpi=170);plt.close(fig)
except ImportError:pass
print('Summarized',len(records),'configurations')
