### Breakdown by context length, evidence position and distractor count (means)

| factor | level | metric | n | fp16_full | evict_sink_recent | evict_question | int4_tokenwise | int4_kivi | hybrid_int2 |
|---|---|---|---|---|---|---|---|---|---|
| target_tokens | 2048 | correct | 90 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 1.0000 | 0.9889 |
| target_tokens | 2048 | answer_nll_mean | 90 | 0.0011 | 1.8270 | 7.457e-04 | 4.5645 | 0.0018 | 0.0060 |
| target_tokens | 2048 | kl_first_token | 90 | 0.0000 | 2.0786 | 0.0011 | 5.6376 | 0.0018 | 0.0225 |
| target_tokens | 2048 | evidence_retained_frac | 90 |  | 0.3333 | 1.0000 |  |  | 1.0000 |
| target_tokens | 4096 | correct | 90 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 1.0000 | 0.9889 |
| target_tokens | 4096 | answer_nll_mean | 90 | 9.320e-04 | 1.8384 | 9.333e-04 | 4.2580 | 0.0015 | 0.0055 |
| target_tokens | 4096 | kl_first_token | 90 | 0.0000 | 2.1177 | 0.0031 | 5.5440 | 0.0030 | 0.0079 |
| target_tokens | 4096 | evidence_retained_frac | 90 |  | 0.3333 | 1.0000 |  |  | 1.0000 |
| position | start | correct | 60 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| position | start | answer_nll_mean | 60 | 5.992e-04 | 2.7702 | 5.549e-04 | 4.3945 | 0.0012 | 7.259e-04 |
| position | start | kl_first_token | 60 | 0.0000 | 3.1232 | 1.308e-04 | 5.7930 | 0.0015 | 1.294e-04 |
| position | start | evidence_retained_frac | 60 |  | 0.0000 | 1.0000 |  |  | 1.0000 |
| position | middle | correct | 60 | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9833 |
| position | middle | answer_nll_mean | 60 | 0.0016 | 2.7277 | 0.0015 | 4.3286 | 0.0024 | 0.0082 |
| position | middle | kl_first_token | 60 | 0.0000 | 3.1553 | 0.0041 | 5.4768 | 0.0041 | 0.0108 |
| position | middle | evidence_retained_frac | 60 |  | 0.0000 | 1.0000 |  |  | 1.0000 |
| position | end | correct | 60 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.9833 |
| position | end | answer_nll_mean | 60 | 7.843e-04 | 2.245e-04 | 4.690e-04 | 4.5106 | 0.0013 | 0.0084 |
| position | end | kl_first_token | 60 | 0.0000 | 0.0160 | 0.0021 | 5.5025 | 0.0016 | 0.0346 |
| position | end | evidence_retained_frac | 60 |  | 1.0000 | 1.0000 |  |  | 1.0000 |
| distractors | 0 | correct | 60 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| distractors | 0 | answer_nll_mean | 60 | 8.270e-04 | 1.7275 | 7.747e-04 | 4.4343 | 0.0017 | 9.077e-04 |
| distractors | 0 | kl_first_token | 60 | 0.0000 | 1.7319 | 2.098e-04 | 5.5232 | 0.0019 | 1.271e-04 |
| distractors | 0 | evidence_retained_frac | 60 |  | 0.3333 | 1.0000 |  |  | 1.0000 |
| distractors | 2 | correct | 60 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 1.0000 | 0.9833 |
| distractors | 2 | answer_nll_mean | 60 | 0.0011 | 1.7236 | 8.819e-04 | 4.3744 | 0.0014 | 0.0079 |
| distractors | 2 | kl_first_token | 60 | 0.0000 | 1.7288 | 0.0047 | 5.4438 | 0.0033 | 0.0116 |
| distractors | 2 | evidence_retained_frac | 60 |  | 0.3333 | 1.0000 |  |  | 1.0000 |
| distractors | 8 | correct | 60 | 1.0000 | 0.3333 | 1.0000 | 0.0000 | 1.0000 | 0.9833 |
| distractors | 8 | answer_nll_mean | 60 | 0.0011 | 2.0471 | 8.619e-04 | 4.4251 | 0.0018 | 0.0085 |
| distractors | 8 | kl_first_token | 60 | 0.0000 | 2.8338 | 0.0015 | 5.8054 | 0.0018 | 0.0338 |
| distractors | 8 | evidence_retained_frac | 60 |  | 0.3333 | 1.0000 |  |  | 1.0000 |
