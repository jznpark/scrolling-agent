import csv
import gzip

import pytest

from scripts.experiments.audit_speed_context import audit


def write(path, rows, compressed=False):
    opener = gzip.open if compressed else open
    with opener(path, 'wt', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def dataset(tmp_path):
    group = dict(condition='speed2', policy='ppo-sto', train_seed='0')
    counts = dict(n_down=3, n_unknown=1, n_good=1, n_bad=1, n_slow_good=1,
                  n_slow_bad=0, slowing_index=1, fast_fraction=1/3)
    episode = dict(**group, feed_seed='10000', invalid_actions=0, reference=100,
                   return_value=50, pct_of_ref=50, time_list=20, time_watch=90,
                   time_transition=10, **counts)
    episode['return'] = episode.pop('return_value')
    summary = dict(**group, episodes=1, **counts)
    raw = [dict(**group, feed_seed='10000', step=i, speed=v, slow=int(v == .5), good=g, last_A=a)
           for i, (v, g, a) in enumerate([(.5, '', ''), (.5, '1', '1.2'), (1.5, '0', '.2')])]
    write(tmp_path/'episodes.csv', [episode])
    write(tmp_path/'seed_summary.csv', [summary])
    write(tmp_path/'speed2_ppo-sto_s0_steps.csv.gz', raw, True)
    return tmp_path, episode, summary, raw


def test_recomputes_raw_statistics(dataset):
    path, *_ = dataset
    result = audit(path, 1, 1)
    assert result['status'] == 'PASS' and result['raw_down_steps'] == 3


@pytest.mark.parametrize('mutation', ['missing_file', 'duplicate_step', 'wrong_index', 'wrong_episode_count'])
def test_rejects_incomplete_or_corrupted_records(dataset, mutation):
    path, ep, summary, raw = dataset
    trace = path/'speed2_ppo-sto_s0_steps.csv.gz'
    if mutation == 'missing_file':
        trace.rename(path/'missing.gz')
    elif mutation == 'duplicate_step':
        write(trace, raw + [raw[0]], True)
    elif mutation == 'wrong_index':
        summary['slowing_index'] = .5
        write(path/'seed_summary.csv', [summary])
    else:
        ep['n_unknown'] = 0
        write(path/'episodes.csv', [ep])
    with pytest.raises(ValueError):
        audit(path, 1, 1)
