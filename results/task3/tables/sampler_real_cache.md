### Real-model cache checks (FP16; logit / log-prob differences)

| check | prompt_id | model | max_abs_logit_diff_split | max_abs_logit_diff_chunked | argmax_agree | cache_len_ok | max_abs_logit_diff | rounds | max_abs_logprob_diff | mean_abs_logprob_diff_max | output_tokens | n_prompts | padded_len |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| split_prefill | GSM8K-0000 | target | 0.03516 | 0.03906 | True |  |  |  |  |  |  |  |  |
| split_prefill | GSM8K-0000 | draft | 0.04688 | 0.04688 | True |  |  |  |  |  |  |  |  |
| split_prefill | GSM8K-0001 | target | 0.03125 | 0.03125 | True |  |  |  |  |  |  |  |  |
| split_prefill | GSM8K-0001 | draft | 0.04688 | 0.0625 | True |  |  |  |  |  |  |  |  |
| split_prefill | SHORT-familiar-0000 | target | 0.03906 | 0.04688 | True |  |  |  |  |  |  |  |  |
| split_prefill | SHORT-familiar-0000 | draft | 0.03906 | 0.04688 | True |  |  |  |  |  |  |  |  |
| split_prefill | SHORT-familiar-0001 | target | 0.03125 | 0.03516 | True |  |  |  |  |  |  |  |  |
| split_prefill | SHORT-familiar-0001 | draft | 0.04492 | 0.06641 | True |  |  |  |  |  |  |  |  |
| crop_refeed | GSM8K-0000 | target |  |  |  | True | 0.05957 |  |  |  |  |  |  |
| crop_refeed | GSM8K-0000 | draft |  |  |  | True | 0.03223 |  |  |  |  |  |  |
| crop_refeed | GSM8K-0001 | target |  |  |  | True | 0.04297 |  |  |  |  |  |  |
| crop_refeed | GSM8K-0001 | draft |  |  |  | True | 0.04688 |  |  |  |  |  |  |
| crop_refeed | SHORT-familiar-0000 | target |  |  |  | True | 0.1055 |  |  |  |  |  |  |
| crop_refeed | SHORT-familiar-0000 | draft |  |  |  | True | 0.04102 |  |  |  |  |  |  |
| crop_refeed | SHORT-familiar-0001 | target |  |  |  | True | 0.09766 |  |  |  |  |  |  |
| crop_refeed | SHORT-familiar-0001 | draft |  |  |  | True | 0.03906 |  |  |  |  |  |  |
| verify_vs_full_forward | GSM8K-0000 |  |  |  |  |  |  | 14 | 0.08008 | 0.05391 | 48 |  |  |
| verify_vs_full_forward | GSM8K-0001 |  |  |  |  |  |  | 15 | 0.1172 | 0.06112 | 48 |  |  |
| verify_vs_full_forward | SHORT-familiar-0000 |  |  |  |  |  |  | 1 | 0.05859 | 0.05859 | 2 |  |  |
| verify_vs_full_forward | SHORT-familiar-0001 |  |  |  |  |  |  | 4 | 0.05664 | 0.04715 | 12 |  |  |
| left_padding |  |  |  |  | True |  | 0.04883 |  |  |  |  | 4 | 94 |
