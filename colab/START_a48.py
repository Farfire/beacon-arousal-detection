"""Approach 48 on a Colab GPU: all 5 seeds of osf4_ft_fuse on V1 and LONO (65 fits). HubIA does the frozen heads and CV10. Stops itself at the time limit."""
import os, shutil, subprocess, sys, time
from pathlib import Path
os.chdir('/content'); t0 = time.time()
subprocess.run(['tar', 'xzf', 'a48.tgz'], check=True); shutil.copy('osf_train.py', 'experiments/osf/osf_train.py')  # newer than the one in the archive
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'einops'], check=True)
subprocess.run(['wget', '-q', '-O', 'osf.pth', 'https://huggingface.co/yang-ai-lab/OSF-Base/resolve/main/osf_backbone.pth'], check=True)
gpu, mem = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().split(', ')
workers = min(4, max(1, int(mem) // 19000)); limit = 3600 * 6; print(gpu, mem, 'MB,', workers, 'workers, time limit', limit / 3600, 'h', flush=True)
Path('done').mkdir(exist_ok=True); Path('run.py').write_text("""import sys
sys.path[:0] = ['/content/experiments', '/content/experiments/osf']
import doctors_train as T
T.TEST = []  # test nights are only needed for Kaggle files
import osf_train
if osf_train.torch.cuda.get_device_properties(0).total_memory > 20e9:
    osf_train.checkpoint = lambda f, *a, use_reentrant: f(*a)  # enough memory: no recomputing, same result
osf_train.main()
""")
cmd = [sys.executable, 'run.py', 'data', 'osf.pth', 'out', '--models', 'osf4_ft_fuse', '--protocols', 'v1,lono', '--seeds', '0-4']
ps = [subprocess.Popen(cmd) for _ in range(workers)]  # they share the fits through .claim files
def collect():
    for f in Path('out').glob('*/*.json'):
        for g in (f.with_suffix('.npz'), f):
            n = Path('done') / f'{f.parent.name}__{g.name}'
            if not n.exists(): shutil.copy(g, str(n) + '.tmp'); os.replace(str(n) + '.tmp', n)
    return len(list(Path('done').glob('*.json')))
while any(p.poll() is None for p in ps):
    time.sleep(60); n = collect(); print(time.strftime('%T'), n, 'of 65 fits,', round((time.time() - t0) / 60), 'min', flush=True)
    if time.time() - t0 > limit: [p.kill() for p in ps]; print('time limit reached'); break
print('exit', [p.wait() for p in ps], collect(), 'fits', flush=True); time.sleep(5)
