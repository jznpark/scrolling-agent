"""Render reproducible publication-exportable plots from speed_context CSVs."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CONDITIONS = ('speed2', 'speed2-kappa0.9')
COLORS = ('#2878B5', '#D35F27')


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def stats(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return (np.mean(v) if len(v) else np.nan,
            np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)


def plot_followup(primary, followup, out):
    """Pair training seeds while keeping the equal-budget primary plot separate."""
    def indexed(rows, condition, policy):
        return {int(r['train_seed']): r for r in rows
                if r['condition'] == condition and r['policy'] == policy}

    before = indexed(primary, 'speed2-kappa0.9', 'ppo-sto')
    after = indexed(followup, 'speed2-kappa0.9-2m', 'ppo-sto')
    if set(before) != {0, 1, 2} or set(after) != {0, 1, 2}:
        raise ValueError('budget comparison requires both conditions and training seeds 0, 1, 2')
    rules = [r for r in primary if r['condition'] == 'speed2-kappa0.9' and r['policy'] == 'greedy-slow']
    if len(rules) != 1:
        raise ValueError('budget comparison requires one fixed slow-rule summary')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for seed in sorted(before):
        for ax, col in zip(axes, ['pct_of_ref', 'slowing_index']):
            values = [float(rows[seed][col]) for rows in [before, after]]
            ax.plot([1, 2], values, 'o-', label=f'Seed {seed}')
    axes[0].axhline(float(rules[0]['pct_of_ref']), ls='--', color='#777777', label='Fixed slow rule')
    for ax in axes:
        ax.set(xticks=[1, 2], xticklabels=['1M', '2M'], xlabel='Training decisions', xlim=(.85, 2.15))
        ax.legend(frameon=True, facecolor='white', edgecolor='white', framealpha=1, fontsize=9)
    axes[0].set(ylabel='Return / reference (%)', title='A  Clustered-feed return')
    axes[1].set(ylabel='P(slow | good) − P(slow | bad)', title='B  Clustered-feed slowing index')
    fig.suptitle('Training-budget follow-up · κ = 0.9 · sampled PPO')
    for ext in ['png', 'svg', 'pdf']:
        fig.savefig(out / f'budget_followup.{ext}', dpi=220)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=Path('runs/speed-context'))
    p.add_argument('--out', type=Path, default=Path('results/ppo_speed_context'))
    p.add_argument('--followup', type=Path,
                   help='2M evaluation folder; render the budget comparison using --input as the 1M source')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = read(a.input / 'seed_summary.csv')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'none'})
    if a.followup is not None:
        plot_followup(seeds, read(a.followup / 'seed_summary.csv'), a.out)
        print(a.out / 'budget_followup.png')
        return
    regions = read(a.input / 'regions.csv')
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), layout='constrained')
    ax = axes[0, 0]
    kinds = ['greedy-slow', 'greedy-fast', 'greedy-adaptive', 'ppo-sto']
    for i,c in enumerate(CONDITIONS):
        means, errors = [], []
        for kind in kinds:
            group = [r for r in seeds if r['condition'] == c and r['policy'] == kind]
            m, se = stats([r['pct_of_ref'] for r in group])
            if kind != 'ppo-sto':
                se = float(group[0]['pct_of_ref_episode_se'])
            means.append(m)
            errors.append(se)
        ax.bar(np.arange(4) + (i - .5) * .36, means, yerr=errors,
               width=.34, color=COLORS[i], label=f'κ = {0 if i == 0 else 0.9}', capsize=3)
    ax.set(xticks=np.arange(4), xticklabels=['Fixed 0.5','Fixed 1.5','Adaptive rule','PPO'],
           ylabel='Return / reference (%)', title='A  Return at two available speeds')
    ax.axhline(0, color='#999999', linewidth=.7)
    ax.legend(frameon=False)
    ax = axes[0, 1]
    for s in (0,1,2):
        values = [float(next(r['slowing_index'] for r in seeds if r['condition'] == c
                            and r['policy'] == 'ppo-sto' and int(r['train_seed']) == s)) for c in CONDITIONS]
        ax.plot([0,1],values,'o-',label=f'Training seed {s}',linewidth=1.5)
    ax.axhline(0,color='#999999',linewidth=.7,linestyle='--')
    ax.set(xticks=[0,1],xticklabels=['κ = 0','κ = 0.9'], xlim=(-.15,1.15),
           ylabel='P(slow | good) − P(slow | bad)',title='B  PPO slowing index by training seed')
    ax.legend(frameon=False,fontsize=9)
    ax = axes[1, 0]
    for i,c in enumerate(CONDITIONS):
        group=[float(r['fast_fraction']) * 100 for r in seeds if r['condition'] == c and r['policy'] == 'ppo-sto']
        m,se=stats(group)
        ax.bar(i,m,color=COLORS[i],width=.5,yerr=se,capsize=4,alpha=.8)
        ax.scatter([i-.1,i,i+.1],group,color='#333333',s=24,zorder=5)
    ax.set(xticks=[0,1],xticklabels=['κ = 0','κ = 0.9'],
           ylabel='Fast downward scrolling time (%)',title='C  PPO fast-speed use')
    ax.set_ylim(bottom=0)
    ax = axes[1, 1]
    for i,c in enumerate(CONDITIONS):
        means,errors=[],[]
        for lo in (0,.25,.5,.75):
            group=[r['mean_speed'] for r in regions if r['condition'] == c and r['policy'] == 'ppo-sto'
                   and float(r['bin_lo']) == lo]
            m,se=stats(group)
            means.append(m)
            errors.append(se)
        ax.errorbar([.125,.375,.625,.875],means,yerr=errors,fmt='o-',capsize=3,color=COLORS[i],label=f'κ = {0 if i == 0 else 0.9}')
    ax.set(xticks=[.125,.375,.625,.875],xticklabels=['[0, .25)','[.25, .5)','[.5, .75)','[.75, 1]'],
           xlabel='True good-type share: viewport + next 3 items',ylabel='Selected speed (screens/s)',
           title='D  PPO speed by local content (analysis only)')
    ax.legend(frameon=False)
    fig.suptitle('Two-speed scrolling experiment · 100 held-out feeds per training seed',fontsize=14)
    fig.savefig(a.out/'speed_context.png',dpi=220)
    fig.savefig(a.out/'speed_context.svg')
    fig.savefig(a.out/'speed_context.pdf')
    plt.close(fig)
    print(a.out/'speed_context.png')


if __name__ == '__main__':
    main()
