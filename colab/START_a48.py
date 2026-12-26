"""Approach 48 on a Colab GPU: seeds 3 and 4 of osf4_ft_fuse on V1 and LONO. HubIA does the other seeds. Stops itself at the time limit."""
import os, shutil, subprocess, sys, time
from pathlib import Path
os.chdir('/content'); t0 = time.time()
subprocess.run(['tar', 'xzf', 'a48.tgz'], check=True); subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'einops'], check=True)
subprocess.run(['wget', '-q', '-O', 'osf.pth', 'https://huggingface.co/yang-ai-lab/OSF-Base/resolve/main/osf_backbone.pth'], check=True)
gpu = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
limit = 3600 * (2.1 if 'A100' in gpu else 5.5); print(gpu, 'time limit', limit / 3600, 'h', flush=True)
Path('done').mkdir(exist_ok=True); Path('run.py').write_text("""import sys
sys.path[:0] = ['/content/experiments', '/content/experiments/osf']
import doctors_train as T
T.TEST = []  # test nights are only needed for Kaggle files
import osf_train; osf_train.main()
""")
p = subprocess.Popen([sys.executable, 'run.py', 'data', 'osf.pth', 'out', '--models', 'osf4_ft_fuse', '--protocols', 'v1,lono', '--seeds', '3-4'])
def collect():
    for f in Path('out').glob('*/*.json'):
        for g in (f.with_suffix('.npz'), f):
            n = Path('done') / f'{f.parent.name}__{g.name}'
            if not n.exists(): shutil.copy(g, str(n) + '.tmp'); os.replace(str(n) + '.tmp', n)
    return len(list(Path('done').glob('*.json')))
while p.poll() is None:
    time.sleep(60); n = collect(); print(time.strftime('%T'), n, 'of 26 fits,', round((time.time() - t0) / 60), 'min', flush=True)
    if time.time() - t0 > limit: p.kill(); print('time limit reached'); break
print('exit', p.wait(), collect(), 'fits', flush=True); time.sleep(5)
