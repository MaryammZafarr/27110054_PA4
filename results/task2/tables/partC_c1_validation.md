### C1: full-precision cache reference checks

| id | n_context | full_vs_split_max_abs | full_vs_split_max_kl | full_vs_split_argmax_agree | full_retention_reproduces_generate | evicted_vs_masked_max_abs | evicted_vs_masked_argmax_agree | scoring_vs_sdpa_rel_err | int4_roundtrip_exact | finite |
|---|---|---|---|---|---|---|---|---|---|---|
| KV-2048-start-0-00 | 2633 | 0.0547 | 2.350e-06 | True | True | 0.1172 | True | 2.420e-04 | True | True |
| KV-2048-middle-0-00 | 2642 | 0.0938 | 1.224e-06 | True | True | 0.1035 | True | 2.401e-04 | True | True |
| KV-2048-end-0-00 | 2638 | 0.0703 | 3.987e-07 | True | True | 0.0957 | True | 2.375e-04 | True | True |
| KV-4096-start-0-00 | 5217 | 0.0508 | 9.143e-07 | True | True | 0.1133 | True | 2.378e-04 | True | True |
| KV-4096-middle-0-00 | 5212 | 0.0938 | 3.815e-08 | True | True | 0.0996 | True | 2.396e-04 | True | True |
| KV-4096-end-0-00 | 5233 | 0.0586 | 8.065e-07 | True | True | 0.1133 | True | 2.379e-04 | True | True |
