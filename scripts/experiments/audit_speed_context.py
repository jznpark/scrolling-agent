"""Recompute speed-context indices from raw traces and check episode integrity.

python scripts/experiments/audit_speed_context.py --input runs/speed-context \
    --episodes 1800 --groups 18 --out results/ppo_speed_context/audit.json
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from pathlib import Path

GROUP = ('condition', 'policy', 'train_seed')
EPISODE = (*GROUP, 'feed_seed')
COUNTS = ('n_down', 'n_unknown', 'n_good', 'n_bad', 'n_slow_good', 'n_slow_bad')


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


def key(row: dict, columns: tuple[str, ...]) -> tuple:
    return tuple(row[c] for c in columns)


def ratio(a: int, b: int) -> float:
    return a / b if b else float('nan')


def same_number(actual: float, expected: float) -> bool:
    return ((math.isnan(actual) and math.isnan(expected))
            or math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12))


def check_counts(row: dict, counts: Counter, label: str) -> None:
    for col in COUNTS:
        require(int(row[col]) == counts[col], f'{label}: {col} mismatch')
    index = ratio(counts['n_slow_good'], counts['n_good']) - ratio(counts['n_slow_bad'], counts['n_bad'])
    require(same_number(float(row['slowing_index']), index), f'{label}: slowing_index mismatch')
    require(same_number(float(row['fast_fraction']), ratio(counts['fast'], counts['n_down'])),
            f'{label}: fast_fraction mismatch')


def audit(directory: Path, expected_episodes: int, expected_groups: int) -> dict:
    episodes = read_csv(directory / 'episodes.csv')
    summaries = read_csv(directory / 'seed_summary.csv')
    by_episode = {key(r, EPISODE): r for r in episodes}
    by_group = {key(r, GROUP): r for r in summaries}
    require(len(episodes) == len(by_episode) == expected_episodes, 'episode count or duplicate episode keys')
    require(len(summaries) == len(by_group) == expected_groups, 'group count or duplicate group keys')
    require({k[:3] for k in by_episode} == set(by_group), 'episode/summary group mismatch')
    for ep_key, row in by_episode.items():
        require(10000 <= int(row['feed_seed']) <= 10099, f'{ep_key}: evaluation seed out of range')
        require(int(row['invalid_actions']) == 0, f'{ep_key}: invalid actions')
        ref = float(row['reference'])
        require(ref != 0 and same_number(float(row['pct_of_ref']), 100 * float(row['return']) / ref),
                f'{ep_key}: return/reference mismatch')
        require(math.isclose(sum(float(row[f'time_{m}']) for m in ('list', 'watch', 'transition')),
                             120, rel_tol=0, abs_tol=1e-8), f'{ep_key}: session time mismatch')
    expected_files = {directory / f'{c}_{p}_s{s}_steps.csv.gz' for c, p, s in by_group}
    require(set(directory.glob('*_steps.csv.gz')) == expected_files, 'missing or unexpected raw trace files')
    total = 0
    for group, summary in by_group.items():
        c, p, s = group
        counts = Counter()
        per_episode = {k: Counter() for k in by_episode if k[:3] == group}
        seen_steps = set()
        with gzip.open(directory / f'{c}_{p}_s{s}_steps.csv.gz', 'rt', newline='') as fh:
            for row in csv.DictReader(fh):
                ep_key = key(row, EPISODE)
                require(ep_key in per_episode, 'raw trace belongs to an unknown episode/group')
                step = int(row['step'])
                require(0 <= step < 1200, f'{ep_key}: step out of range')
                step_key = (*ep_key, step)
                require(step_key not in seen_steps, f'{ep_key}: duplicate raw step')
                seen_steps.add(step_key)
                speed = float(row['speed'])
                slow = int(row['slow'])
                require(speed in (0.5, 1.5) and slow == int(speed == 0.5), f'{ep_key}: speed mismatch')
                delta = Counter(n_down=1, fast=int(speed == 1.5))
                if row['good'] == '':
                    require(row['last_A'] == '', f'{ep_key}: unknown context has a value')
                    delta['n_unknown'] = 1
                else:
                    good = int(row['good'])
                    require(good in (0, 1) and good == int(float(row['last_A']) >= 0.6),
                            f'{ep_key}: context threshold mismatch')
                    label = 'good' if good else 'bad'
                    delta[f'n_{label}'] = 1
                    delta[f'n_slow_{label}'] = slow
                counts.update(delta)
                per_episode[ep_key].update(delta)
        check_counts(summary, counts, str(group))
        require(int(summary['episodes']) == len(per_episode), f'{group}: episode denominator mismatch')
        for ep_key, ep_counts in per_episode.items():
            check_counts(by_episode[ep_key], ep_counts, str(ep_key))
        total += counts['n_down']
    return {'status': 'PASS', 'episodes': len(episodes), 'unique_episode_keys': len(by_episode),
            'policy_seed_groups': len(by_group), 'raw_down_steps': total,
            'checks': ['evaluation seed range', 'zero invalid actions', 'return/reference ratios',
                       '120-second time budget', 'complete trace files', 'unique raw steps',
                       'allowed speeds', 'context thresholds', 'episode and seed denominators',
                       'episode and seed slowing indices', 'episode and seed fast fractions']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('runs/speed-context'))
    parser.add_argument('--episodes', type=int, default=1800)
    parser.add_argument('--groups', type=int, default=18)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.input, args.episodes, args.groups)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
