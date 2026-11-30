### Markov toy: exact enumeration of every sampler branch (FP64, no random numbers) vs exact target joint

pass = True (correct: max |diff| < 1e-12; residual := p must differ)

| sampler | gamma | length | n_sequences | n_branches | total_probability | max_abs_diff | tv | first_round_proposals |
|---|---|---|---|---|---|---|---|---|
| correct | 2 | 3 | 27 | 135 | 1 | 2.776e-17 | 6.695e-17 | 2 |
| correct | 4 | 3 | 27 | 135 | 1 | 2.776e-17 | 6.695e-17 | 2 |
| negative_residual_is_p | 2 | 3 | 27 | 567 | 1 | 0.05203 | 0.14 | 2 |
| negative_residual_is_p | 4 | 3 | 27 | 567 | 1 | 0.05203 | 0.14 | 2 |
| correct | 2 | 5 | 243 | 7101 | 1 | 2.776e-17 | 1.198e-16 | 2 |
| correct | 4 | 5 | 243 | 161595 | 1 | 1.318e-16 | 2.987e-16 | 4 |
| negative_residual_is_p | 2 | 5 | 243 | 157410 | 1 | 0.02294 | 0.183 | 2 |
| negative_residual_is_p | 4 | 5 | 243 | 4091175 | 1 | 0.02644 | 0.2225 | 4 |
