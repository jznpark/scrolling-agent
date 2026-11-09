# Speed-context evaluation

PPO: mean ± SE across training seeds (n=3); controls: episode SE for score, descriptive index.
Index pools down-moving dt steps within each seed. Missing conditional denominators are NaN.

| condition | policy | % reference | slowing index | fast fraction | understood | max item |
|---|---|---:|---:|---:|---:|---:|
| speed2-kappa0.9-2m | greedy-slow | 45.0255 ± 1.5878 | 0.0000 | 0.0000 | 60.4100 ± 1.8790 | 70.1000 ± 2.1136 |
| speed2-kappa0.9-2m | greedy-fast | -9.8826 ± 0.6500 | 0.0000 | 1.0000 | 3.0300 ± 0.0171 | 99.0000 ± 0.0000 |
| speed2-kappa0.9-2m | greedy-adaptive | 0.8303 ± 2.1419 | 1.0000 | 0.8291 | 8.1800 ± 0.6666 | 96.1400 ± 1.3048 |
| speed2-kappa0.9-2m | ppo-sto | 39.0119 ± 1.4981 | 0.1389 ± 0.0568 | 0.6380 ± 0.0886 | 42.9767 ± 2.2667 | 80.0333 ± 0.2313 |
| speed2-kappa0.9-2m | ppo-det | 27.7914 ± 2.4658 | 0.1201 ± 0.0556 | 0.6472 ± 0.1084 | 35.4700 ± 1.7961 | 71.6233 ± 0.8658 |

## Paired training-seed criterion (stochastic PPO)

| seed | κ=0 | κ=0.9 | difference |
|---:|---:|---:|---:|

All three seeds κ=0.9 > κ=0: not evaluable (need 3 finite paired indices)
