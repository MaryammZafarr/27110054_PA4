### Cost model: predicted S_gamma vs measured per-token speedup, break-even alpha

S_hat = (1 + sum_j alpha^j) / (gamma c + v_gamma) is a per-token cost ratio; alpha = pooled accepted/examined; c, v from isolated costs. measured_decode_S_per_token uses decode time only (prefill excluded). measured_S_per_token = speculative tokens/s / tokens/s of the target-only run timed in the same block (same session); wall_ratio_unnormalised = sum target-only wall / sum speculative wall, which ignores that the two modes emit different numbers of tokens under EOS-aware sampling (shown for reference only). break_even_alpha empty = no alpha in [0,1] gives a predicted speedup > 1

| draft | gamma | cost_context_len | c | v_gamma | alpha (accepted/examined) | predicted_S | measured_S_per_token | measured_decode_S_per_token | wall_ratio_unnormalised | break_even_alpha |
|---|---|---|---|---|---|---|---|---|---|---|
| original | 2 | 128 | 0.8354 | 0.9811 | 0.869 | 0.9896 | 0.964 | 0.9872 | 0.9987 | 0.8791 |
| original | 4 | 128 | 0.8354 | 0.9467 | 0.8689 | 0.8977 | 0.8633 | 0.8796 | 0.9008 | 0.9232 |
| offpolicy_s6304 | 2 | 128 | 0.8354 | 0.9811 | 0.8706 | 0.9912 | 0.9694 | 0.9933 | 1.006 | 0.8791 |
| offpolicy_s6304 | 4 | 128 | 0.8354 | 0.9467 | 0.8697 | 0.8992 | 0.8628 | 0.8791 | 0.9068 | 0.9232 |
| offpolicy_s6305 | 2 | 128 | 0.8354 | 0.9811 | 0.8616 | 0.9819 | 0.9579 | 0.9788 | 0.9547 | 0.8791 |
| offpolicy_s6305 | 4 | 128 | 0.8354 | 0.9467 | 0.8779 | 0.9138 | 0.8777 | 0.8942 | 0.9065 | 0.9232 |
| onpolicy_s6304 | 2 | 128 | 0.8354 | 0.9811 | 0.8699 | 0.9904 | 0.9689 | 0.9924 | 1.004 | 0.8791 |
| onpolicy_s6304 | 4 | 128 | 0.8354 | 0.9467 | 0.8723 | 0.9038 | 0.87 | 0.8856 | 0.8833 | 0.9232 |
| onpolicy_s6305 | 2 | 128 | 0.8354 | 0.9811 | 0.856 | 0.9762 | 0.9514 | 0.9734 | 0.984 | 0.8791 |
| onpolicy_s6305 | 4 | 128 | 0.8354 | 0.9467 | 0.8662 | 0.8929 | 0.8601 | 0.8756 | 0.8882 | 0.9232 |
