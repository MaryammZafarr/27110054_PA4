### Distillation runs (40,000 teacher-scored tokens each)

| run | updates | planned | skipped | nonfinite | scored_math | scored_short | presentations | quota_truncated | eos_terminated | mean_len_math | mean_len_short | peak_MiB | resumes | adapter_params | backbone_params |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| offpolicy_s6304 | 157 | 157 | 0 | 0 | 30000 | 10000 | 850 | 2 | 576 | 181 | 14.64 | 4986 | 0 | 1081344 | 494032768 |
| offpolicy_s6305 | 157 | 157 | 0 | 0 | 30000 | 10000 | 852 | 2 | 567 | 181.4 | 14.58 | 5024 | 0 | 1081344 | 494032768 |
| onpolicy_s6304 | 157 | 157 | 1 | 1 | 30000 | 10000 | 808 | 2 | 495 | 181.7 | 15.58 | 4995 | 0 | 1081344 | 494032768 |
| onpolicy_s6305 | 157 | 157 | 1 | 1 | 30000 | 10000 | 831 | 2 | 529 | 182.7 | 15.06 | 5024 | 0 | 1081344 | 494032768 |
