# Speed-context evaluation

PPO: mean ± SE across training seeds (n=3); controls: episode SE for score, descriptive index.
Index pools down-moving dt steps within each seed. Missing conditional denominators are NaN.

| condition | policy | % reference | slowing index | fast fraction | understood | max item |
|---|---|---:|---:|---:|---:|---:|
| speed2 | greedy-slow | 50.8488 ± 0.4338 | 0.0000 | 0.0000 | 58.8000 ± 0.6959 | 68.3500 ± 0.7681 |
| speed2 | greedy-fast | -8.6923 ± 0.3248 | nan | 1.0000 | 3.0300 ± 0.0171 | 99.0000 ± 0.0000 |
| speed2 | greedy-adaptive | -6.6426 ± 0.4404 | 1.0000 | 0.9175 | 5.3900 ± 0.1576 | 99.0000 ± 0.0000 |
| speed2 | ppo-sto | 47.1677 ± 1.0936 | 0.0136 ± 0.0056 | 0.5074 ± 0.0715 | 60.0967 ± 3.0230 | 87.9267 ± 1.5514 |
| speed2 | ppo-det | 44.9224 ± 2.5641 | 0.0175 ± 0.0037 | 0.4814 ± 0.0806 | 56.6700 ± 4.1681 | 80.6600 ± 2.4712 |
| speed2-kappa0.9 | greedy-slow | 45.0255 ± 1.5878 | 0.0000 | 0.0000 | 60.4100 ± 1.8790 | 70.1000 ± 2.1136 |
| speed2-kappa0.9 | greedy-fast | -9.8826 ± 0.6500 | 0.0000 | 1.0000 | 3.0300 ± 0.0171 | 99.0000 ± 0.0000 |
| speed2-kappa0.9 | greedy-adaptive | 0.8303 ± 2.1419 | 1.0000 | 0.8291 | 8.1800 ± 0.6666 | 96.1400 ± 1.3048 |
| speed2-kappa0.9 | ppo-sto | 35.0507 ± 1.3260 | 0.1692 ± 0.0321 | 0.6086 ± 0.0203 | 38.8833 ± 1.2624 | 76.7967 ± 1.6673 |
| speed2-kappa0.9 | ppo-det | 25.0146 ± 4.2097 | 0.2180 ± 0.0447 | 0.6221 ± 0.0262 | 29.4800 ± 2.5235 | 71.8567 ± 1.6345 |

## Paired training-seed criterion (stochastic PPO)

| seed | κ=0 | κ=0.9 | difference |
|---:|---:|---:|---:|
| 0 | 0.019256 | 0.197459 | 0.178203 |
| 1 | 0.002424 | 0.105185 | 0.102761 |
| 2 | 0.019174 | 0.204949 | 0.185776 |

All three seeds κ=0.9 > κ=0: True
