### Markov toy (3 symbols, order 2, length 3): Pearson chi-square of empirical joint vs exact target joint

overall pass = False; TV(target joint, draft joint) = 0.557

| sampler | gamma | n | chi2 | dof | p_value | min_expected | impossible_seqs | rejected_at_0.01 | acceptance_examined |
|---|---|---|---|---|---|---|---|---|---|
| correct | 2 | 100000 | 27.44 | 26 | 0.3867 | 70.03 | 0 | False | 0.6614 |
| correct | 4 | 100000 | 48.61 | 26 | 0.004589 | 70.03 | 0 | True | 0.6614 |
| negative_residual_is_p | 2 | 100000 | 1.224e+04 | 26 | 0 | 70.03 | 0 | True | 0.6532 |
| negative_no_target_rollback | 2 | 100000 | 4213 | 26 | 0 | 70.03 | 0 | True | 0.6664 |
