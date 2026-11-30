### Matched INT4-budget comparison on 180 prompts (Qwen2.5-1.5B-Instruct, greedy)

budget = measured INT4 channel-K/token-V bytes of the pre-question context; frac_of_fp16 = compressed context bytes / FP16 context bytes; evidence retained = FP16-kept fraction of gold evidence tokens (eviction) or FP16-selected fraction (hybrid); KL = KL(FP16 || policy)

| policy | n | accuracy | acc_given_fp16_correct | n_fp16_correct | answer_nll | kl_first_token | kl_teacher_forced | evidence_retained | code_tokens_retained | context_bytes_mean | budget_bytes_mean | max_bytes_over_budget | frac_of_fp16_mean | frac_of_fp16_min | frac_of_fp16_max | total_live_end_bytes_mean | recon_err_k | recon_err_v |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16_full | 180 | 1.0000 | 1.0000 | 180 | 9.920e-04 | 0.0000 | 0.0000 |  |  | 1.125e+08 | 3.223e+07 | 106831872 | 1.0000 | 1.0000 | 1.0000 | 1.136e+08 |  |  |
| evict_sink_recent | 180 | 0.3333 | 0.3333 | 180 | 1.8327 | 2.0982 | 1.8300 | 0.3333 | 0.3333 | 3.220e+07 | 3.223e+07 | -28664 | 0.2867 | 0.2809 | 0.2973 | 3.331e+07 |  |  |
| evict_question | 180 | 1.0000 | 1.0000 | 180 | 8.395e-04 | 0.0021 | 4.238e-04 | 1.0000 | 1.0000 | 3.220e+07 | 3.223e+07 | -25640 | 0.2867 | 0.2809 | 0.2973 | 3.331e+07 |  |  |
| int4_tokenwise | 180 | 0.0000 | 0.0000 | 180 | 4.4113 | 5.5908 | 4.4094 |  |  | 3.223e+07 | 3.223e+07 | 0 | 0.2869 | 0.2812 | 0.2977 | 3.262e+07 | 0.1299 | 0.1063 |
| int4_kivi | 180 | 1.0000 | 1.0000 | 180 | 0.0016 | 0.0024 | 4.743e-04 |  |  | 3.223e+07 | 3.223e+07 | 0 | 0.2869 | 0.2812 | 0.2977 | 3.262e+07 | 0.0398 | 0.1063 |
| hybrid_int2 | 180 | 0.9889 | 0.9889 | 180 | 0.0058 | 0.0152 | 0.0043 | 1.0000 | 1.0000 | 3.118e+07 | 3.223e+07 | -113870 | 0.2781 | 0.2721 | 0.2865 | 3.228e+07 | 0.1862 | 0.4933 |
