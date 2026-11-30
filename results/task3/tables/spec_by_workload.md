### Speculative outcomes by workload

measured_S_per_token = speculative tokens/s / tokens/s of the target-only run timed in the same block (same session); wall_ratio_unnormalised = sum target-only wall / sum speculative wall, which ignores that the two modes emit different numbers of tokens under EOS-aware sampling (shown for reference only). On short extraction outputs the two per-token values bracket a length-matched speedup: the total one spreads prefill (draft + target for speculative runs) over fewer speculative tokens, the decode one leaves the draft's extra prefill out

| draft | gamma | workload | runs | accepted/examined | mean_accepted_prefix | target_passes/token | mean_output_tokens | target_only_mean_output_tokens | eos_rate | measured_S_per_token | measured_decode_S_per_token | wall_ratio_unnormalised |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| offpolicy_s6304 | 2 | familiar | 60 | 0.8829 | 1.653 | 0.3897 | 18.73 | 21.3 | 0.9333 | 0.9346 | 0.9855 | 1.063 |
| offpolicy_s6304 | 2 | math | 120 | 0.8756 | 1.602 | 0.3844 | 64 | 63.92 | 0 | 0.9926 | 1.008 | 0.9915 |
| offpolicy_s6304 | 2 | shifted | 60 | 0.7972 | 1.393 | 0.4495 | 10.57 | 14.08 | 0.9667 | 0.7915 | 0.8562 | 1.055 |
| offpolicy_s6304 | 4 | familiar | 60 | 0.8429 | 2.43 | 0.303 | 19.2 | 21.3 | 0.95 | 0.7798 | 0.8053 | 0.8651 |
| offpolicy_s6304 | 4 | math | 120 | 0.8775 | 2.784 | 0.2643 | 63.85 | 63.92 | 0.01667 | 0.8909 | 0.901 | 0.8919 |
| offpolicy_s6304 | 4 | shifted | 60 | 0.82 | 2.224 | 0.3366 | 8.417 | 14.08 | 1 | 0.6892 | 0.7579 | 1.153 |
| offpolicy_s6305 | 2 | familiar | 60 | 0.8393 | 1.515 | 0.4079 | 23.25 | 21.3 | 0.85 | 0.9127 | 0.9407 | 0.8362 |
| offpolicy_s6305 | 2 | math | 120 | 0.8744 | 1.605 | 0.3839 | 64 | 63.92 | 0 | 0.9853 | 0.9999 | 0.9841 |
| offpolicy_s6305 | 2 | shifted | 60 | 0.7822 | 1.353 | 0.4481 | 12.53 | 14.08 | 0.9 | 0.8128 | 0.8595 | 0.9133 |
| offpolicy_s6305 | 4 | familiar | 60 | 0.8832 | 2.724 | 0.279 | 18.4 | 21.3 | 0.9167 | 0.8504 | 0.8892 | 0.9844 |
| offpolicy_s6305 | 4 | math | 120 | 0.8839 | 2.83 | 0.2611 | 63.98 | 63.92 | 0.01667 | 0.8989 | 0.9093 | 0.8981 |
| offpolicy_s6305 | 4 | shifted | 60 | 0.8071 | 2.155 | 0.3324 | 11.68 | 14.08 | 0.9167 | 0.7255 | 0.7631 | 0.8745 |
| onpolicy_s6304 | 2 | familiar | 60 | 0.8551 | 1.559 | 0.4046 | 20.1 | 21.3 | 0.9 | 0.9131 | 0.9524 | 0.9676 |
| onpolicy_s6304 | 2 | math | 120 | 0.878 | 1.61 | 0.3832 | 63.74 | 63.92 | 0.01667 | 0.997 | 1.012 | 0.9999 |
| onpolicy_s6304 | 2 | shifted | 60 | 0.8051 | 1.377 | 0.4542 | 10.02 | 14.08 | 0.95 | 0.7809 | 0.8523 | 1.098 |
| onpolicy_s6304 | 4 | familiar | 60 | 0.8574 | 2.544 | 0.2928 | 21.12 | 21.3 | 0.9167 | 0.8127 | 0.8353 | 0.8198 |
| onpolicy_s6304 | 4 | math | 120 | 0.882 | 2.849 | 0.2598 | 63.95 | 63.92 | 0.008333 | 0.9 | 0.9107 | 0.8996 |
| onpolicy_s6304 | 4 | shifted | 60 | 0.7994 | 2.126 | 0.3371 | 11.77 | 14.08 | 0.9333 | 0.7088 | 0.7431 | 0.8484 |
| onpolicy_s6305 | 2 | familiar | 60 | 0.8778 | 1.618 | 0.3973 | 18.25 | 21.3 | 0.9333 | 0.9208 | 0.9715 | 1.075 |
| onpolicy_s6305 | 2 | math | 120 | 0.8608 | 1.561 | 0.3905 | 64 | 63.92 | 0 | 0.9744 | 0.9882 | 0.9733 |
| onpolicy_s6305 | 2 | shifted | 60 | 0.7761 | 1.326 | 0.459 | 11.58 | 14.08 | 0.9167 | 0.7852 | 0.837 | 0.9547 |
| onpolicy_s6305 | 4 | familiar | 60 | 0.8721 | 2.614 | 0.2882 | 18.57 | 21.3 | 0.95 | 0.8222 | 0.8562 | 0.9433 |
| onpolicy_s6305 | 4 | math | 120 | 0.8722 | 2.744 | 0.2671 | 63.96 | 63.92 | 0.01667 | 0.8834 | 0.8933 | 0.8829 |
| onpolicy_s6305 | 4 | shifted | 60 | 0.7946 | 2.114 | 0.3396 | 11.58 | 14.08 | 0.9333 | 0.7061 | 0.7409 | 0.8585 |
| original | 2 | familiar | 60 | 0.782 | 1.354 | 0.4419 | 19.08 | 21.3 | 0.95 | 0.8351 | 0.8686 | 0.9321 |
| original | 2 | math | 120 | 0.8864 | 1.636 | 0.3793 | 63.99 | 63.92 | 0.008333 | 1 | 1.016 | 0.9993 |
| original | 2 | shifted | 60 | 0.834 | 1.489 | 0.4286 | 10.5 | 14.08 | 0.95 | 0.8272 | 0.902 | 1.109 |
| original | 4 | familiar | 60 | 0.7758 | 1.987 | 0.3488 | 18.63 | 21.3 | 0.9 | 0.6865 | 0.704 | 0.7848 |
| original | 4 | math | 120 | 0.8867 | 2.869 | 0.2585 | 64 | 63.92 | 0 | 0.9103 | 0.9213 | 0.9093 |
| original | 4 | shifted | 60 | 0.8282 | 2.284 | 0.3231 | 9.8 | 14.08 | 0.95 | 0.7281 | 0.7876 | 1.046 |
