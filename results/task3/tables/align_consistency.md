### Distributional consistency: teacher bank vs exact-speculative bank (same target-prefix law) and vs original-draft bank (different law, positive control)

paired by prompt; two-sided sign-flip permutation test, 10000 permutations

| comparison | statistic | prompts | teacher_mean | other_mean | mean_diff | sign_flip_p |
|---|---|---|---|---|---|---|
| teacher vs exact_spec_original_gamma4 | mean target entropy (pos 1-64) | 120 | 0.3956 | 0.3805 | 0.01508 | 0.5134 |
| teacher vs exact_spec_original_gamma4 | mean TV original draft (pos 1-64) | 120 | 0.1239 | 0.12 | 0.003939 | 0.52 |
| teacher vs exact_spec_original_gamma4 | response length (cap 192) | 120 | 101.7 | 101.7 | -0.075 | 0.9871 |
| teacher vs original_draft | mean target entropy (pos 1-64) | 120 | 0.3956 | 0.4945 | -0.0989 | 0.006399 |
| teacher vs original_draft | mean TV original draft (pos 1-64) | 120 | 0.1239 | 0.1385 | -0.01455 | 0.0432 |
| teacher vs original_draft | response length (cap 192) | 120 | 101.7 | 105.7 | -4.058 | 0.3236 |
