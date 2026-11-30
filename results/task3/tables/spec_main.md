### Speculative decoding, EOS-aware 64-token cap, 120 prompts x 2 repetitions

measured_S_per_token = speculative tokens/s / tokens/s of the target-only run timed in the same block (same session); wall_ratio_unnormalised = sum target-only wall / sum speculative wall, which ignores that the two modes emit different numbers of tokens under EOS-aware sampling (shown for reference only). spec_tokens/s of different drafts come from different sessions (original: launch 1); compare drafts through measured_S_per_token

| draft | gamma | runs | accepted/examined | accepted/proposed | mean_accepted_prefix | target_passes/token | draft_passes/token | target_only_passes/token | mean_output_tokens | target_only_mean_output_tokens | eos_rate | cap_truncated_rate | spec_tokens/s | target_tokens/s | measured_S_per_token | wall_ratio_unnormalised | mean per-prompt tps ratio | spec_latency_ms | target_latency_ms | spec_peak_MiB | target_peak_MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| original | 2 | 240 | 0.869 | 0.8121 | 1.587 | 0.3902 | 0.7623 | 1 | 39.39 | 40.81 | 0.4792 | 0.5208 | 24.16 | 25.06 | 0.964 | 0.9987 | 0.8911 | 1631 | 1628 | 3923 | 3923 |
| original | 4 | 240 | 0.8689 | 0.708 | 2.692 | 0.2733 | 1.039 | 1 | 39.11 | 40.81 | 0.4625 | 0.5375 | 21.88 | 25.34 | 0.8633 | 0.9008 | 0.825 | 1787 | 1610 | 3929 | 3923 |
| offpolicy_s6304 | 2 | 240 | 0.8706 | 0.8158 | 1.592 | 0.3894 | 0.7597 | 1 | 39.33 | 40.81 | 0.475 | 0.525 | 24.56 | 25.33 | 0.9694 | 1.006 | 0.9024 | 1601 | 1611 | 3923 | 3923 |
| offpolicy_s6304 | 4 | 240 | 0.8697 | 0.7076 | 2.698 | 0.273 | 1.041 | 1 | 38.83 | 40.81 | 0.4958 | 0.5042 | 21.89 | 25.37 | 0.8628 | 0.9068 | 0.8257 | 1774 | 1609 | 3929 | 3923 |
| offpolicy_s6305 | 2 | 240 | 0.8616 | 0.8019 | 1.57 | 0.3922 | 0.7678 | 1 | 40.95 | 40.81 | 0.4375 | 0.5625 | 24.48 | 25.56 | 0.9579 | 0.9547 | 0.9 | 1672 | 1597 | 3926 | 3925 |
| offpolicy_s6305 | 4 | 240 | 0.8779 | 0.7238 | 2.755 | 0.2685 | 1.022 | 1 | 39.51 | 40.81 | 0.4667 | 0.5333 | 22.3 | 25.41 | 0.8777 | 0.9065 | 0.8494 | 1772 | 1606 | 3932 | 3925 |
| onpolicy_s6304 | 2 | 240 | 0.8699 | 0.8125 | 1.586 | 0.3904 | 0.7622 | 1 | 39.4 | 40.81 | 0.4708 | 0.5292 | 24.84 | 25.63 | 0.9689 | 1.004 | 0.9 | 1586 | 1592 | 3926 | 3925 |
| onpolicy_s6304 | 4 | 240 | 0.8723 | 0.7164 | 2.739 | 0.2698 | 1.032 | 1 | 40.2 | 40.81 | 0.4667 | 0.5333 | 22.25 | 25.57 | 0.87 | 0.8833 | 0.8425 | 1807 | 1596 | 3932 | 3925 |
| onpolicy_s6305 | 2 | 240 | 0.856 | 0.7907 | 1.548 | 0.3963 | 0.7756 | 1 | 39.46 | 40.81 | 0.4625 | 0.5375 | 24.31 | 25.55 | 0.9514 | 0.984 | 0.8874 | 1623 | 1597 | 3926 | 3925 |
| onpolicy_s6305 | 4 | 240 | 0.8662 | 0.7026 | 2.671 | 0.2749 | 1.045 | 1 | 39.52 | 40.81 | 0.4792 | 0.5208 | 21.98 | 25.55 | 0.8601 | 0.8882 | 0.8349 | 1798 | 1597 | 3932 | 3925 |
