"""Finish this fixed campaign locally if the chat temporarily loses credits."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    work = Path(__file__).resolve().parents[1]
    project = work.parents[1]
    out = work/'artifacts/research_recovery'
    report = work/'reports/research_recovery'
    python = str((project/'.venv/bin/python').absolute())
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join(map(str, [work/'src', work/'experiments',
        work.parent/'temporal-queue/experiments', work.parent/'channel-montage/experiments',
        work.parent/'extended-research/artifacts/extended_research/python']))
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[key] = '2'
    common = ['--data', str(project/'beacon-biosignals-arousal-detection-challenge-2026 - kaggle rawr untouched data'),
              '--psd', str(work.parent/'arousal-morphology/artifacts/arousal_morphology'),
              '--contrast', str(work.parent/'spectral-contrasts/reports/spectral_contrasts/cache'), '--out', str(out)]
    def status(stage):
        tmp = out/'finish_status.tmp'
        tmp.write_text(json.dumps(dict(stage=stage, updated_at=datetime.now(timezone.utc).isoformat()), indent=2)+'\n')
        tmp.replace(out/'finish_status.json')
    def run(name, script, args):
        with (out/f'{name}.log').open('a') as log:
            subprocess.run([python, str(work/'experiments'/script), *args], cwd=work,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    try:
        status('waiting_for_remaining_search_cells')
        deadline = time.monotonic()+1800
        while True:
            cells = [json.loads(p.read_text()) for p in (out/'grid').glob('fold*/*__*.json')]
            if len(cells) == 96 and all(c['status'] == 'complete' for c in cells):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError('Search incomplete after 30 minutes; inspect existing processes before resuming')
            time.sleep(10)
        status('fitting_12_selected_outer_models')
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(run, f'final{k}', 'recovery_search.py', ['final', *common, '--fold', str(k)]) for k in range(3)]
            for job in jobs:
                job.result()
        status('evaluating_fixed_outputs')
        run('aggregate', 'extended_replay.py', ['grid', *common,
            '--queue', str(work.parent/'temporal-queue/artifacts/temporal_queue'),
            '--channel', str(work.parent/'channel-montage/artifacts/channel_montage')])
        status('auditing_outputs')
        run('audit', 'recovery_audit.py', ['--project', str(project), '--new', str(out), '--out', str(report/'audit.json')])
        run('comparison', 'recovery_compare.py', ['--project', str(project), '--new', str(out), '--out', str(report/'comparison.json')])
        run('replay', 'recovery_replay.py', ['--project', str(project), '--out', str(out)])
        status('calculations_complete_needs_review')
    except BaseException as error:
        status('failed: '+repr(error))
        raise


if __name__ == '__main__':
    main()
