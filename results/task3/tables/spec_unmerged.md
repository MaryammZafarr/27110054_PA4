### Unmerged LoRA wrapper vs merged FP16 draft (offpolicy_s6304, update 157); not the primary speed comparison

| gamma | unmerged_tokens/s | merged_tokens/s | unmerged_draft_ms/token | merged_draft_ms/token | context_len | unmerged_draft_step_ms | merged_draft_step_ms |
|---|---|---|---|---|---|---|---|
| 2 | 19.83 | 25.77 | 34.86 | 23.44 |  |  |  |
| 4 | 16.63 | 22.61 | 48.54 | 32.84 |  |  |  |
|  |  |  |  |  | 128 | 46.55 | 31.2 |
|  |  |  |  |  | 256 | 47.16 | 31.65 |
|  |  |  |  |  | 512 | 46.59 | 31.16 |
