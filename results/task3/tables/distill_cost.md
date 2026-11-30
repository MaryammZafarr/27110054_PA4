### Distillation cost components (seconds, synchronised timers)

teacher pool: 4100 responses ({'math': 1, 'short': 12} per prompt), {'math': 91031, 'short': 53655} tokens, shared by both off-policy seeds

| run | teacher_pool_generation_s (shared, full) | student_rollout_s | teacher_scoring_s | student_fwd_bwd_s | optimizer_step_s | run_wall_s | merge_s | total_s (wall + pool + merge) |
|---|---|---|---|---|---|---|---|---|
| offpolicy_s6304 | 467.5 | 0 | 39.69 | 129.3 | 1.203 | 173 | 0.01736 | 640.5 |
| offpolicy_s6305 | 467.5 | 0 | 39.3 | 129 | 0.9767 | 172.2 | 0.01691 | 639.7 |
| onpolicy_s6304 | 0 | 2018 | 42.2 | 123.7 | 0.9386 | 2189 | 0.01697 | 2189 |
| onpolicy_s6305 | 0 | 2047 | 43.71 | 128.5 | 0.9565 | 2224 | 0.01713 | 2224 |
