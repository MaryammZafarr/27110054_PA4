### Fixed-64-token throughput diagnostic (24 GSM8K prompts, EOS ignored for timing only)

measured_S_per_token = speculative tokens/s / tokens/s of the target-only run in the same block (same session); raw tokens/s of different drafts come from different sessions (original: launch 1)

| draft | gamma | spec_tokens/s | target_tokens/s | measured_S_per_token | accepted/examined | runs |
|---|---|---|---|---|---|---|
| offpolicy_s6304 | 2 | 25.57 | 25.68 | 0.9959 | 0.8804 | 48 |
| offpolicy_s6304 | 4 | 22.5 | 25.58 | 0.8795 | 0.873 | 48 |
| offpolicy_s6304_unmerged | 2 | 19.83 | 25.74 | 0.7703 | 0.8842 | 24 |
| offpolicy_s6304_unmerged | 4 | 16.63 | 25.75 | 0.6456 | 0.8728 | 24 |
| offpolicy_s6305 | 2 | 25.59 | 25.82 | 0.9911 | 0.8715 | 48 |
| offpolicy_s6305 | 4 | 23.07 | 25.85 | 0.8924 | 0.8793 | 48 |
| onpolicy_s6304 | 2 | 25.72 | 25.75 | 0.9989 | 0.877 | 48 |
| onpolicy_s6304 | 4 | 23.32 | 25.9 | 0.9003 | 0.8823 | 48 |
| onpolicy_s6305 | 2 | 24.98 | 25.81 | 0.9677 | 0.8528 | 48 |
| onpolicy_s6305 | 4 | 22.81 | 25.86 | 0.8819 | 0.8718 | 48 |
| original | 2 | 25.85 | 25.25 | 1.024 | 0.8953 | 48 |
| original | 4 | 23 | 25.27 | 0.9103 | 0.8882 | 48 |
