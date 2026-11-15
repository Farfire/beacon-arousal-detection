"""Build a concise, protocol-separated research update from the registry."""
from pathlib import Path
import json
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1]

def main():
 d=json.loads((ROOT/'reports/research_index.json').read_text());entries=d['entries'];champ=d['public_champion'];local=d['local_champion'];v1=[e for e in entries if e.get('protocol_version','cv_v1')=='cv_v1'];v2=[e for e in entries if e.get('protocol_version')=='cv_fullfit_v2']
 lines=['# Beacon research update 15 November 2026','',f'Verified public Kaggle F1: **{champ["public_f1"]:.5f}**; rank **{champ["rank_at_check"]}** at the latest check. Original public F1 was0.16500. Latest team display name: FARFIRE.','',f'Logged **{len(entries)} completed configurations and controlled reruns**, including reference predictions. Best original-protocol exploratory local model: **{local["name"]}**, pooled F1 **{local["pooled"]["f1"]:.6f}**. The public and local scores use different data and must remain separate.','',
'## What worked','',
'- Per-night label-free normalization plus raw signal measurements and multiscale past/future context produced the largest improvement. The published multiscale model uses502 inputs and fixed5-second smoothing. This is offline detection, not a low-latency real-time system.','- A fixed equal-weight CatBoost/HGB probability blend improved all three original-protocol validation folds. We chose equal weights before running the test; no ensemble weights or cutoffs were tuned on public scores.','',
'## Original protocol results','',
'F1 balances false alarms and missed arousal seconds. Every labelled second of each complete validation night is scored. Thresholds use only separate calibration nights. The same60k uniform fit sample/seeds and night partitions are used for directly comparable supervised runs. Anomaly fit-row caps are explicitly different and recorded.','']
 for e in v1:
  fs=e.get('fold_f1',[])
  lines.append(f'- **{e["name"]}** — pooled F1 {e["pooled"]["f1"]:.6f}; fold F1 '+('/'.join(f'{v:.3f}' for v in fs) if fs else 'see exact result JSON')+f'. Branch `{e["branch"]}`, commit `{e["commit"][:8]}`.')
 lines+=['','## Separate V2 training-budget experiment','',
'Only the fit budget changes: the unchanged502-feature/smoothed model is rerun with60k sampled seconds versus every fitting second. Same night partitions, seeds, model settings, full validation and inner-calibration cutoff selection. Reference predictions and60k champion were rerun; the control reproduced0.743295 exactly. These results are shown separately from the historical V1 ranking.','']
 for e in v2:lines.append(f'- {e["name"]}: F1 **{e["pooled"]["f1"]:.6f}**.')
 lines+=['','All-fit training used148,290/171,420/160,710 seconds across the folds and scored0.733524, below the60k control. More fitting seconds did not improve this fixed pipeline, so no all-fit test artifact was submitted.','',
'## Coverage of the presentation ideas','',
'- Amplitude: minimum/maximum, standard deviation, RMS, peak-to-peak and line length were implemented. RMS summarizes signal energy; line length measures consecutive-sample changes.','- Frequency: per-second spectra, six band powers, fast/slow ratios and spectral entropy were evaluated. Spectral entropy summarizes how spread out signal power is across frequencies.','- Wavelets: Haar energies at several scales, current-vs-past changes, future context and combinations with the best model were tested. The latest additions did not beat the champion.','- Hypnogram: expert sleep-stage inputs were used. Data audit found no positive labels in58,620 wake seconds; a wake-exclusion ablation did not change the best model’s binary outputs.','- Sudden changes: preceding/following5/15/30/60-second means and current-minus-context features were implemented.','- Event duration: all868 labelled events last at least3seconds. Two fixed duration/gap filters were tested;912 threshold-equivalence checks passed. Both slightly reduced pooled F1.','- Random guessing and all-positive/all-negative references were run before interpreting trained scores.','- Autoencoders: bottlenecks3/8/16, raw or context-change features,35/150/300 iteration limits. The wider300-limit model converged by the optimizer criterion without warnings, but did not improve arousal detection.','- DBSCAN: dimensionality reduction8/16, density-neighbor counts15/30 and multiple radius rules were tested. Best contextual detector reachedF1 0.230966, well below supervised models.','- Neural temporal model: a real learned causal convolution network was trained for12CPUepochs and40GPUepochs. Neither beat the engineered-feature model. These are bounded small neural tests, not an exhaustive search over large networks.','- Pretrained models: DeepSleep, DeepSleep2 and U-Sleep compatibility/licensing/overlap routes were researched using author sources. No checkpoint was downloaded or claimed as evaluated; absent respiratory signals, montage details and weight rights need explicit adaptation/audit. No LoRA experiment or paid GPU training was performed.','',
'## Data and validation checks','',
'All15 nights,12 channels and250Hz samples were checked; all samples are finite. All281,520 training labels exactly agree between NumPy arrays and CSV tables. All145,260 submission identifiers match the template exactly. The supplied original walkthrough’s channel-first layout, one-label-per-second and identifier formula match the implementation.','',
'Saved model predictions, original labels, full night/second coverage and metrics were independently checked. The ensemble model was reloaded and reproduced every submitted prediction exactly. Main evaluation tests pass. No validation labels were used for model fitting or feature adaptation. Full-night normalization uses unlabeled data independently within each recording and is disclosed.','',
'## Limits and next work','',
'These folds have been reused to compare many models and were partly explored before the campaign; all local scores are exploratory development evidence. A single calibration night causes cutoff-transfer instability. The next priority is a separately versioned comparison with multiple inner calibration nights, followed by longer-window/bandpass preprocessing or a compatible pretrained encoder. Revalidate the reference and champion whenever the protocol changes. Do not claim0.81+ until actually measured.','',
'## Repository and daily work','',
'Private repository: https://github.com/Farfire/beacon-arousal-detection. Main stores shared evaluation, rules, global index and aggregate snapshots. Substantial ideas retain their own branches; no automatic merges were made. Raw signals, labels, feature caches, model binaries and full predictions remain local.','',
'Daily research automation is configured ACTIVE for00:00 Europe/Paris. Read AGENTS.md, RULES.md, TODO.md and reports/research_index.json. Verify live Kaggle quota before uploading; local midnight does not necessarily reset the five-submission allowance. Exact submission hashes, public scores and timestamps are in logs/submissions.jsonl.','',
'Exact per-run parameters, thresholds, fold/night results and source commits are in reports/registry_runs/ and research_index.json. Code stays on the referenced branch. Sources and pretrained feasibility are on the temporal branch at reports/temporal/PRETRAINED_FEASIBILITY.md.']
 latest=d.get('latest_submission')
 if latest:
  lines += ['', '## Latest submission outcome', '', f"Latest submitted model {latest['model']} scored public F1 {latest['public_f1']:.5f}; retained best is {champ['public_f1']:.5f}. The ensemble's small local gain did not transfer to the public test. No weights or thresholds were retuned against that result. Its cause is not established; single-night cutoff transfer remains a known development limitation."]
 path=ROOT/'reports/RESEARCH_UPDATE_2026-11-15.md';path.write_text('\n'.join(lines)+'\n')
 try:
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  selected=[('Fixed CatBoost + HGB blend','normalized_catboost_hgb_equalweight'),('Multiscale normalized HGB','hgb_multiscale_combined_smooth5'),('HGB with raw + past context','hgb_enriched_stage_context'),('Spectrum + wavelets + smoothing','hgb_combined_smooth5_context'),('Temporal convolution 12 epochs','conv46_causal31_e12'),('Contextual DBSCAN','dbscan_context_pca8_q70_min15'),('Random Forest reference','rf72'),('Contextual autoencoder','autoencoder_context8'),('Random guess','random_prevalence')]
  lookup={e['name']:e for e in v1};chosen=[(label,lookup[name]) for label,name in selected if name in lookup]
  fig,ax=plt.subplots(figsize=(9,5.5));chosen=chosen[::-1]
  for i,(label,e) in enumerate(chosen):
   val=e['pooled']['f1'];ax.barh(i,val,color='#18756c' if i==len(chosen)-1 else '#8a9da9');ax.text(val+.012,i,f'{val:.3f}',va='center',fontsize=10)
  ax.set(yticks=range(len(chosen)),yticklabels=[a for a,_ in chosen],xlabel='Pooled development F1 (0–1; higher is better)',ylabel='Tested model',xlim=(0,.86),title='Selected comparisons under the original night-separated protocol')
  ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
  fig.text(.01,.01,'Source: saved local predictions · 10 nights /281,520 seconds · exploratory model selection ·15 Nov2026',fontsize=8)
  fig.tight_layout(rect=[0,.045,1,1]);fig.savefig(ROOT/'reports/research_comparison.png',dpi=170);plt.close(fig)
 except ImportError:pass
 print(path)

if __name__=='__main__':main()
