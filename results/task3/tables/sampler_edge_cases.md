### Sampler edge cases on the Markov toy (20000 sequences each)

pass = True

| check | p_value | rejected | all_lengths_equal_cap | one_token_rounds | acceptance | full_accept_rounds | rounds | n_categories | eos_terminated |
|---|---|---|---|---|---|---|---|---|---|
| gamma=1 | 0.6062 | False |  |  |  |  |  |  |  |
| gamma=3 | 0.3302 | False |  |  |  |  |  |  |  |
| gamma=5 | 0.1507 | False |  |  |  |  |  |  |  |
| cap=2,gamma=4 (final-token truncation) | 0.8936 | False | True |  |  |  |  |  |  |
| cap=4,gamma=2 (one-token rounds) | 0.5007 | False |  | 12499 |  |  |  |  |  |
| draft == target (fully accepted rounds, bonus path) | 0.4322 | False |  |  | 1 | 20000 | 20000 |  |  |
| EOS symbol (sequences stop at EOS, cap 4) | 0.1543 | False |  |  |  |  |  | 121 | 0.4824 |
