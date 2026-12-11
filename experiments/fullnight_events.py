"""Event-level error analysis of saved per-second predictions (missed events, false alarms).

Usage: python fullnight_events.py ANALYSIS_DIR PROTO NAME [NAME ...]
An annotated event (run of positive seconds) is detected if any of its seconds is predicted positive.
A false alarm is a run of predicted-positive seconds that touches no annotated second.
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from fullnight_common import load_enriched

STAGES = ['-1', '0', '1', '2', '3', '4']  # hypnogram codes from hypnograms.csv, one-hot columns 120-125


def runs(b):
    d = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def analyse(df):
    ev, fa = [], []
    for r, g in df.groupby('record'):
        y, p = g.target.values, g.prediction.values; st = load_enriched(r)[:, 120:].argmax(1)
        for a, b in runs(y):
            ev.append(dict(record=r, dur=b - a, hit=bool(p[a:b].any()), cover=float(p[a:b].mean()), stage=STAGES[st[a]]))
        for a, b in runs(p):
            if not y[a:b].any():
                fa.append(dict(record=r, dur=b - a, stage=STAGES[st[a]]))
    ev, fa = pd.DataFrame(ev), pd.DataFrame(fa)
    ev['bin'] = pd.cut(ev.dur, [0, 5, 10, 15, 99], labels=['<=5s', '6-10s', '11-15s', '>15s'])
    return dict(events=len(ev), detected=int(ev.hit.sum()), event_recall=float(ev.hit.mean()), mean_second_coverage=float(ev.cover.mean()),
                missed_by_duration={k: f'{int((~g.hit).sum())}/{len(g)}' for k, g in ev.groupby('bin', observed=True)},
                missed_by_stage={k: f'{int((~g.hit).sum())}/{len(g)}' for k, g in ev.groupby('stage')},
                false_alarms=len(fa), false_alarm_seconds=int(fa.dur.sum()) if len(fa) else 0,
                false_alarm_by_stage=fa.groupby('stage').size().to_dict() if len(fa) else {},
                false_alarms_per_night=fa.groupby('record').size().reindex(sorted(df.record.unique()), fill_value=0).to_dict() if len(fa) else {},
                missed_per_night={int(k): int((~g.hit).sum()) for k, g in ev.groupby('record')})


def main():
    d, proto = Path(sys.argv[1]), sys.argv[2]
    out = {n: analyse(pd.read_csv(d / 'predictions' / f'{proto}_{n}.csv.gz')) for n in sys.argv[3:]}
    (d / f'events_{proto}.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


if __name__ == '__main__':
    main()
