### Cross-evaluation on frozen student rollouts: off-policy minus on-policy student of the same training seed, paired bootstrap over prompts (10000 resamples)

bank student_<run> holds rollouts sampled from <run> (its producing checkpoint is the final update); each student is scored on its own rollouts and on the other method's. Negative tv difference = the off-policy student is closer to the target on those prefixes

| bank | positions | workload | comparison | metric | estimate | ci95_lo | ci95_hi | prompts | scored_positions | rollouts_of |
|---|---|---|---|---|---|---|---|---|---|---|
| student_onpolicy_s6304 | 1-64 | all | offpolicy_s6304 - onpolicy_s6304 | tv | -0.002518 | -0.004928 | -0.0001795 | 120 | 2398 | onpolicy_s6304 |
| student_onpolicy_s6304 | 1-64 | all | offpolicy_s6304 - onpolicy_s6304 | exp_accept | 0.002518 | 0.0001795 | 0.004928 | 120 | 2398 | onpolicy_s6304 |
| student_onpolicy_s6304 | 65-192 | all | offpolicy_s6304 - onpolicy_s6304 | tv | 0.00149 | -0.002111 | 0.005033 | 65 | 1022 | onpolicy_s6304 |
| student_onpolicy_s6304 | 65-192 | all | offpolicy_s6304 - onpolicy_s6304 | exp_accept | -0.00149 | -0.005033 | 0.002111 | 65 | 1022 | onpolicy_s6304 |
| student_offpolicy_s6304 | 1-64 | all | offpolicy_s6304 - onpolicy_s6304 | tv | -0.00262 | -0.00434 | -0.0008382 | 120 | 2536 | offpolicy_s6304 |
| student_offpolicy_s6304 | 1-64 | all | offpolicy_s6304 - onpolicy_s6304 | exp_accept | 0.00262 | 0.0008382 | 0.00434 | 120 | 2536 | offpolicy_s6304 |
| student_offpolicy_s6304 | 65-192 | all | offpolicy_s6304 - onpolicy_s6304 | tv | -0.004616 | -0.007328 | -0.002028 | 67 | 1064 | offpolicy_s6304 |
| student_offpolicy_s6304 | 65-192 | all | offpolicy_s6304 - onpolicy_s6304 | exp_accept | 0.004616 | 0.002028 | 0.007328 | 67 | 1064 | offpolicy_s6304 |
| student_onpolicy_s6305 | 1-64 | all | offpolicy_s6305 - onpolicy_s6305 | tv | -0.002535 | -0.004403 | -0.0006724 | 120 | 2439 | onpolicy_s6305 |
| student_onpolicy_s6305 | 1-64 | all | offpolicy_s6305 - onpolicy_s6305 | exp_accept | 0.002535 | 0.0006724 | 0.004403 | 120 | 2439 | onpolicy_s6305 |
| student_onpolicy_s6305 | 65-192 | all | offpolicy_s6305 - onpolicy_s6305 | tv | -0.001247 | -0.00442 | 0.002043 | 62 | 992 | onpolicy_s6305 |
| student_onpolicy_s6305 | 65-192 | all | offpolicy_s6305 - onpolicy_s6305 | exp_accept | 0.001247 | -0.002043 | 0.00442 | 62 | 992 | onpolicy_s6305 |
| student_offpolicy_s6305 | 1-64 | all | offpolicy_s6305 - onpolicy_s6305 | tv | -0.00483 | -0.006765 | -0.002806 | 120 | 2403 | offpolicy_s6305 |
| student_offpolicy_s6305 | 1-64 | all | offpolicy_s6305 - onpolicy_s6305 | exp_accept | 0.00483 | 0.002806 | 0.006765 | 120 | 2403 | offpolicy_s6305 |
| student_offpolicy_s6305 | 65-192 | all | offpolicy_s6305 - onpolicy_s6305 | tv | -0.002817 | -0.005765 | 9.91e-05 | 63 | 993 | offpolicy_s6305 |
| student_offpolicy_s6305 | 65-192 | all | offpolicy_s6305 - onpolicy_s6305 | exp_accept | 0.002817 | -9.91e-05 | 0.005765 | 63 | 993 | offpolicy_s6305 |
