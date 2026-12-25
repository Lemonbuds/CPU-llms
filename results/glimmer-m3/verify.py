"""Recompute the M3 tables from the published measurements, Python 3.9+."""
import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median, mean
import sys

D = Path(__file__).resolve().parent
C = D.parents[1] / 'patches/glimmer-apple/cpu-next/compiler'
sys.path.insert(0, str(C))
import plan
import synthesize


def read(name):
    with (D / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def check_requests():
    requests = read('requests')
    runs = read('m3_32k')
    assert len(requests) == 32 and len(runs) == 8
    seq = {}
    for r in runs:
        key = (r['model'], r['engine'])
        tasks = {x['task']: x for x in requests if (x['model'], x['engine']) == key}
        assert set(tasks) == {'a', 'b', 'code', 'write'}
        assert all(tasks[i]['correct'] == 'True' for i in 'ab')
        assert all(int(x['input']) >= 32768 and x['complete'] == 'True'
                   and x['stopped_by_budget'] == 'False' for x in tasks.values())
        seq[key] = {task: (x['token_ids_sha256'], x['sequence_sha256'], x['weight_sha256'])
                    for task, x in tasks.items()}
        pair = [tasks['code'], tasks['write']]
        count = sum(int(x['generated']) - 1 for x in pair)
        rate = count / sum(float(x['decode_s']) for x in pair)
        assert count == int(r['committed']) and isclose(rate, float(r['decode_tps']))
        assert isclose(sum(int(x['visible']) for x in pair) / sum(float(x['wall_s']) for x in pair),
                       float(r['visible_tps']))
        print(*key, round(rate, 4), 'committed tokens/s')
    for model in ['UD', 'U7950', 'U9800']:
        assert seq[model, 'stock'] == seq[model, 'opt']


def check_mask():
    positions = read('coverage_by_position')
    assert len(positions) == 144
    for r in read('m3_hebrew'):
        p = [x for x in positions if x['split'] == r['split'] and x['mode'] == r['mode']
             and r['tier'] in ('all', x['tier'])]
        assert len(p) == int(r['n'])
        assert sum(int(x['winner']) for x in p) == int(r['winners'])
        assert sum(int(x['top16']) for x in p) == int(r['retained_16'])
        assert sum(x['top16'] == '16' for x in p) == int(r['all_16'])
        assert isclose(1 - mean(int(x['rows']) for x in p) / 202048, float(r['omitted']))
        if r['tier'] == 'all':
            print(r['split'], r['mode'], r['retained_16'], '/ 384')


def summary(metric, values):
    return dict(metric=metric, cells=len(values), wins=sum(x > 1 for x in values),
                median_speed_ratio=median(values))


def compiler():
    plans = plan.choose(plan.read(D / 'compiler-cal.csv'))
    assert plan.header(plans) == (C / 'choices.h').read_text()
    assert synthesize.generate()[1] == (C / 'schedule.inc').read_text()
    held = plan.read(D / 'compiler-held.csv')
    chosen, pack = [], []
    for row in plans:
        cell = held[row['kind'], row['n'], row['p']]
        for name in sorted({k[0] for k in cell}):
            trials = [v for (label, _), v in cell.items() if label == name]
            i = row['selection']
            chosen.append(median(plan.prior(t) / t[i] if i else 1.0 for t in trials))
            pack.append(median(t[101] / t[1] for t in trials))
    assert len(chosen) == 40 and sum(x > 1 for x in pack) == 39
    return [summary('compiler_vs_prior', chosen), summary('reuse_vs_repack', pack)]


def paired(name, fields, mode, unit):
    groups = defaultdict(lambda: defaultdict(dict))
    for r in read(name):
        assert int(r.get('bad', r.get('differences', 0))) == 0
        key = tuple(r[k] for k in fields.split())
        if name in ('graphs', 'repeat'):
            key += (int(r['comparisons']) > int(r['rows']) * int(r['positions']),)
        trial = groups[key][r['trial']]
        code = ''.join(r[k] for k in mode.split())
        assert code not in trial
        trial[code] = float(r[unit])
    return groups


def components():
    out = compiler()
    q4 = paired('q4', 'tensor n p', 'id', 'us')
    for base, label in [('0', 'two_row'), ('8', 'ready_8x8')]:
        out.append(summary('q4_vs_' + label, [
            median(t[base] / t['7'] for t in trials.values()) for trials in q4.values()]))
    for name in ['graphs', 'repeat']:
        ratios = defaultdict(list)
        for (_, _, p, _, layout, bundle), trials in paired(
                name, 'case kind positions draft_width id', 'mode', 'ns').items():
            assert len(trials) == 12
            if bundle:
                for a, b, label in [('1','2','compiler_vs_previous'), ('2','4','cache_vs_compiler')]:
                    ratios[label].append(median(t[a] / t[b] for t in trials.values()))
            elif name == 'graphs' and layout in ('40','41','42') and int(p) in (1,4,8,12,16):
                ratios['layout_' + layout + '_vs_compiler'].append(
                    median(t['2'] / t['4'] for t in trials.values()))
        out.extend(summary(name + '_' + k, v) for k, v in sorted(ratios.items()))
    head = paired('head', 'input draft_width verify_width', 'compiler resident trim', 'total_ns')
    out.append(summary('protected_head_vs_previous',
                       [t['000'] / t['101'] for g in head.values() for t in g.values()]))
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    check_requests()
    check_mask()
    calculated = components()
    if sys.argv[1:] == ['--csv']:
        with (D / 'm3_components.csv').open('x') as f:
            w = csv.DictWriter(f, list(calculated[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(calculated)
    saved = read('m3_components')
    assert len(saved) == len(calculated)
    for a, b in zip(saved, calculated):
        assert all(a[k] == str(b[k]) for k in ('metric','cells','wins'))
        assert isclose(float(a['median_speed_ratio']), b['median_speed_ratio'])
        print(a['metric'], round(b['median_speed_ratio'], 4))
