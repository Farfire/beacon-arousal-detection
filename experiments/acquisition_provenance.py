"""Inspect named-channel lineage and NPY headers; never read signal payloads."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '2'
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import time
from datetime import datetime, timezone
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REVISION = '39286e2940bb75acf010b0992b69c61c6ccf5d66'
REPO = 'Dreem-Organization/dreem-learning-open'
CONFIG = 'scripts/base_experiments/simple_sleep_net/memmaps.json'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def permutation(local, source):
    if len(set(local)) != len(local) or len(set(source)) != len(source):
        raise ValueError('Duplicate channel names')
    if set(local) != set(source):
        raise ValueError('Named channel sets differ')
    return [local.index(name) for name in source]


def header(path):
    with path.open('rb') as f:
        version = np.lib.format.read_magic(f)
        readers = {(1, 0): np.lib.format.read_array_header_1_0,
                   (2, 0): np.lib.format.read_array_header_2_0}
        if version not in readers:
            raise ValueError(f'Unsupported NPY version: {version}')
        shape, fortran, dtype = readers[version](f)
        offset = f.tell()
        f.seek(0)
        digest = sha(f.read(offset))
    expected = offset + int(np.prod(shape)) * dtype.itemsize
    if dtype.hasobject or path.stat().st_size != expected:
        raise ValueError('Object dtype or unexpected signal payload size')
    return dict(version=list(version), shape=list(shape), dtype=str(dtype),
                fortran_order=fortran, header_bytes=offset, file_bytes=expected,
                header_sha256=digest)


def self_check():
    local = ['C3', 'EOG', 'EMG']
    source = ['EMG', 'C3', 'EOG']
    assert np.array_equal(np.array([11, 22, 33])[permutation(local, source)], [33, 11, 22])
    for bad in (['C3', 'EOG', 'EOG'], ['C3', 'EOG', 'ECG']):
        try:
            permutation(local, bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid channel mapping accepted')
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'synthetic.npy'
        np.save(path, np.zeros((3, 250), dtype=np.float32))
        assert header(path)['shape'] == [3, 250]
        with path.open('ab') as f:
            f.write(b'x')
        try:
            header(path)
        except ValueError:
            pass
        else:
            raise AssertionError('Unexpected payload size accepted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    self_check()
    sources = {}
    texts = {}
    for name in ('README.md', 'LICENCE', CONFIG,
                 'dreem_learning_open/preprocessings/signal_processing.py'):
        # Fetch text for inspection only. Never execute downloaded source.
        result = subprocess.run(['gh', 'api', f'repos/{REPO}/contents/{name}?ref={REVISION}'],
                                check=True, capture_output=True, text=True, timeout=30)
        body = base64.b64decode(json.loads(result.stdout)['content'])
        texts[name] = body.decode()
        sources[name] = dict(url=f'https://github.com/{REPO}/blob/{REVISION}/{name}',
                             sha256=sha(body), bytes=len(body), license='MIT software')
    assert texts['LICENCE'].startswith('MIT License')
    configs = json.loads(texts[CONFIG])
    author = next(c for c in configs if c['dataset'] == 'dodo')['signals'][0]
    source_order = [path.split('/')[-1] for path in author['signals']]
    channels_bytes = (args.data / 'channels.csv').read_bytes()
    channels = sorted(csv.DictReader(io.StringIO(channels_bytes.decode())), key=lambda c: int(c['index']))
    assert [int(c['index']) for c in channels] == list(range(12))
    assert all(c['cohort'] == 'dodo' for c in channels)
    local_order = [c['name'] for c in channels]
    indices = permutation(local_order, source_order)
    records_bytes = (args.data / 'recordings.csv').read_bytes()
    records = list(csv.DictReader(io.StringIO(records_bytes.decode())))
    assert [int(r['record']) for r in records] == list(range(15))
    headers = []
    for record in records:
        h = header(args.data / f"signal_{record['record']}.npy")
        assert h['shape'] == [12, int(record['n_samples'])] and h['dtype'] == 'float32'
        assert int(record['sample_rate']) == 250
        assert int(record['n_samples']) == int(record['duration_s']) * 250
        assert record['cohort'] == 'dodo'
        assert record['split'] == ('train' if int(record['record']) < 10 else 'test')
        headers.append(dict(record=int(record['record']), split=record['split'], **h))
    output = dict(
        checked_at=datetime.now(timezone.utc).isoformat(), status='passed',
        scope='Header and source-metadata audit; historical signal filtering unresolved',
        source_revision=REVISION, sources=sources, source_channel_order=source_order,
        competition_channel_order=local_order, competition_indices_in_author_order=indices,
        channels_requiring_repositioning=sum(i != j for i, j in enumerate(indices)),
        author_benchmark_processing=author['processings'],
        competition_metadata_sample_rate_hz=250, recordings=headers,
        waveform_samples_read=0, labels_read=False, stages_read=False,
        trained_models=0, fitted_parameters=0, seed=None, predictions_created=0,
        protocol_role='Unchanged reference only; no classifier evaluation',
        hashes=dict(channels_csv=sha(channels_bytes), recordings_csv=sha(records_bytes),
                    walkthrough=sha((args.data / 'arousals-walkthrough-notebook.ipynb').read_bytes()),
                    cv_json=sha((ROOT / 'configs/cv.json').read_bytes()),
                    script=sha(Path(__file__).read_bytes()),
                    plan=sha((ROOT / 'reports/acquisition_provenance/PLAN.md').read_bytes())),
        versions=dict(python=platform.python_version(), numpy=np.__version__),
        self_checks='Synthetic named permutation; duplicate/missing channels; NPY size mismatch',
        warnings=[], unfinished_fits=0, runtime_seconds=time.monotonic() - started,
        unknowns=['Competition export/filter/resampling history and acquisition transfer function',
                  'Subject mapping and independence from external pretrained training data',
                  'External dataset and weight reuse rights',
                  'Actual input order of any particular pretrained artifact'])
    out = ROOT / 'reports/acquisition_provenance/audit.json'
    out.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps({k: output[k] for k in ('status', 'competition_indices_in_author_order',
                                           'channels_requiring_repositioning', 'waveform_samples_read',
                                           'trained_models', 'runtime_seconds')}))


if __name__ == '__main__':
    main()
