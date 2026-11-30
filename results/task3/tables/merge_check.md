### Merged FP16 vs unmerged (LoRA wrapper, FP16 autocast) logits on the same prompts

| run | update | max_abs_logit_diff | max_abs_logprob_diff | argmax_agreement | mean_kl | merge_s |
|---|---|---|---|---|---|---|
| offpolicy_s6304 | 157 | 0.375 | 0.4678 | 0.9827 | 5.384e-05 | 0.01736 |
| offpolicy_s6305 | 157 | 0.1562 | 0.2168 | 0.9987 | 3.597e-05 | 0.01691 |
| onpolicy_s6304 | 157 | 0.3047 | 0.3662 | 1 | 0.0001006 | 0.01697 |
| onpolicy_s6305 | 157 | 0.2695 | 0.2678 | 1 | 4.928e-05 | 0.01713 |
