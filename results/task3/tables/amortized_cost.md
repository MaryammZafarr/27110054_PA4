### Deployment break-even including distillation, teacher-pool and merge cost

normalised per-request time = target-only ms/request of the run's own block (mean over the 120-prompt EOS-aware benchmark, both reps) / per-token speedup, so the run and the original draft are compared on the same request workload in the same session; spec_ms/request (raw) is the unnormalised mean, for reference. Point estimates only: see spec_bootstrap for the uncertainty of the speedup differences. Empty break-even = never (no saving)

| run | gamma | training_cost_s | S_per_token | original_S_per_token | target_only_ms/request | spec_ms/request (normalised) | original_spec_ms/request (normalised) | spec_ms/request (raw) | saving_vs_original_s/request | break_even_requests_vs_original | saving_vs_target_only_s/request | break_even_requests_vs_target_only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| offpolicy_s6304 | 2 | 640.5 | 0.9694 | 0.964 | 1611 | 1662 | 1671 | 1601 | 0.009365 | 6.84e+04 | -0.05082 |  |
| offpolicy_s6304 | 4 | 640.5 | 0.8628 | 0.8633 | 1609 | 1864 | 1863 | 1774 | -0.001045 |  | -0.2558 |  |
| offpolicy_s6305 | 2 | 639.7 | 0.9579 | 0.964 | 1597 | 1667 | 1656 | 1672 | -0.0105 |  | -0.07014 |  |
| offpolicy_s6305 | 4 | 639.7 | 0.8777 | 0.8633 | 1606 | 1830 | 1860 | 1772 | 0.03059 | 2.091e+04 | -0.2237 |  |
| onpolicy_s6304 | 2 | 2189 | 0.9689 | 0.964 | 1592 | 1643 | 1652 | 1586 | 0.008356 | 2.620e+05 | -0.05112 |  |
| onpolicy_s6304 | 4 | 2189 | 0.87 | 0.8633 | 1596 | 1834 | 1848 | 1807 | 0.01431 | 1.530e+05 | -0.2384 |  |
| onpolicy_s6305 | 2 | 2224 | 0.9514 | 0.964 | 1597 | 1678 | 1657 | 1623 | -0.02185 |  | -0.08151 |  |
| onpolicy_s6305 | 4 | 2224 | 0.8601 | 0.8633 | 1597 | 1857 | 1850 | 1798 | -0.006859 |  | -0.2598 |  |
