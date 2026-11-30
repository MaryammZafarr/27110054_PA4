### Paired bootstrap 95% intervals over prompts (10000 resamples; both repetitions pooled per prompt; training seeds reported separately)

speedups are per-token (speculative tokens/s / same-session target-only tokens/s, pooled over the resampled prompts); draft differences compare these speedups, not raw tokens/s, because the original draft was timed in a different session (launch 1)

| comparison | gamma | estimate | ci95_lo | ci95_hi | prompts |
|---|---|---|---|---|---|
| original: per-token speedup vs same-session target-only | 2 | 0.964 | 0.9477 | 0.9792 | 120 |
| offpolicy_s6304: per-token speedup vs same-session target-only | 2 | 0.9694 | 0.9564 | 0.9815 | 120 |
| offpolicy_s6305: per-token speedup vs same-session target-only | 2 | 0.9579 | 0.9452 | 0.9697 | 120 |
| onpolicy_s6304: per-token speedup vs same-session target-only | 2 | 0.9689 | 0.953 | 0.9833 | 120 |
| onpolicy_s6305: per-token speedup vs same-session target-only | 2 | 0.9514 | 0.9357 | 0.966 | 120 |
| offpolicy_s6304 - original: accepted/examined | 2 | 0.001604 | -0.01044 | 0.01423 | 120 |
| offpolicy_s6304 - original: per-token speedup (each vs its same-session target-only) | 2 | 0.005432 | -0.008157 | 0.01936 | 120 |
| offpolicy_s6305 - original: accepted/examined | 2 | -0.007464 | -0.02105 | 0.006632 | 120 |
| offpolicy_s6305 - original: per-token speedup (each vs its same-session target-only) | 2 | -0.006071 | -0.02029 | 0.008745 | 120 |
| onpolicy_s6304 - original: accepted/examined | 2 | 0.0008329 | -0.0127 | 0.01476 | 120 |
| onpolicy_s6304 - original: per-token speedup (each vs its same-session target-only) | 2 | 0.004902 | -0.009904 | 0.01988 | 120 |
| onpolicy_s6305 - original: accepted/examined | 2 | -0.01304 | -0.02771 | 0.002313 | 120 |
| onpolicy_s6305 - original: per-token speedup (each vs its same-session target-only) | 2 | -0.01255 | -0.02834 | 0.00379 | 120 |
| onpolicy_s6304 - offpolicy_s6304: accepted/examined | 2 | -0.0007708 | -0.01307 | 0.01121 | 120 |
| onpolicy_s6304 - offpolicy_s6304: per-token speedup (each vs its same-session target-only) | 2 | -0.0005304 | -0.01278 | 0.01151 | 120 |
| onpolicy_s6305 - offpolicy_s6305: accepted/examined | 2 | -0.005572 | -0.01822 | 0.007277 | 120 |
| onpolicy_s6305 - offpolicy_s6305: per-token speedup (each vs its same-session target-only) | 2 | -0.00648 | -0.01969 | 0.006572 | 120 |
| original: per-token speedup vs same-session target-only | 4 | 0.8633 | 0.8375 | 0.8875 | 120 |
| offpolicy_s6304: per-token speedup vs same-session target-only | 4 | 0.8628 | 0.8434 | 0.8815 | 120 |
| offpolicy_s6305: per-token speedup vs same-session target-only | 4 | 0.8777 | 0.8571 | 0.8976 | 120 |
| onpolicy_s6304: per-token speedup vs same-session target-only | 4 | 0.87 | 0.849 | 0.8904 | 120 |
| onpolicy_s6305: per-token speedup vs same-session target-only | 4 | 0.8601 | 0.8392 | 0.8808 | 120 |
| offpolicy_s6304 - original: accepted/examined | 4 | 0.0008767 | -0.01139 | 0.0139 | 120 |
| offpolicy_s6304 - original: per-token speedup (each vs its same-session target-only) | 4 | -0.0004837 | -0.02295 | 0.02257 | 120 |
| offpolicy_s6305 - original: accepted/examined | 4 | 0.008998 | -0.004901 | 0.02363 | 120 |
| offpolicy_s6305 - original: per-token speedup (each vs its same-session target-only) | 4 | 0.01443 | -0.01039 | 0.04057 | 120 |
| onpolicy_s6304 - original: accepted/examined | 4 | 0.003413 | -0.0108 | 0.01802 | 120 |
| onpolicy_s6304 - original: per-token speedup (each vs its same-session target-only) | 4 | 0.006733 | -0.01849 | 0.03209 | 120 |
| onpolicy_s6305 - original: accepted/examined | 4 | -0.002696 | -0.01691 | 0.01269 | 120 |
| onpolicy_s6305 - original: per-token speedup (each vs its same-session target-only) | 4 | -0.003189 | -0.02848 | 0.02361 | 120 |
| onpolicy_s6304 - offpolicy_s6304: accepted/examined | 4 | 0.002536 | -0.008525 | 0.01393 | 120 |
| onpolicy_s6304 - offpolicy_s6304: per-token speedup (each vs its same-session target-only) | 4 | 0.007217 | -0.0117 | 0.02695 | 120 |
| onpolicy_s6305 - offpolicy_s6305: accepted/examined | 4 | -0.01169 | -0.02315 | 0.0001171 | 120 |
| onpolicy_s6305 - offpolicy_s6305: per-token speedup (each vs its same-session target-only) | 4 | -0.01762 | -0.03742 | 0.002906 | 120 |
