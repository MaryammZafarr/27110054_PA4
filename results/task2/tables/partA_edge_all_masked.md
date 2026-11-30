### Edge case: rows with no permitted key

| dtype | impl | status | convention | masked_rows_output_max_abs | masked_rows_output_nan | outputs_finite | grads_finite |
|---|---|---|---|---|---|---|---|
| float32 | dense |  | fully masked row -> output 0, gradient 0 | 0.0000 |  | True | True |
| float32 | tiled |  | fully masked row -> output 0, gradient 0 | 0.0000 |  | True | True |
| float32 | sdpa_default | ok | SDPA behaviour recorded as-is | 0.0000 | False |  | True |
| float32 | sdpa_math | ok | SDPA behaviour recorded as-is | 0.0000 | False |  | True |
| float32 | sdpa_efficient | ok | SDPA behaviour recorded as-is | 0.0000 | False |  | True |
| float16 | dense |  | fully masked row -> output 0, gradient 0 | 0.0000 |  | True | True |
| float16 | tiled |  | fully masked row -> output 0, gradient 0 | 0.0000 |  | True | True |
| float16 | sdpa_default | ok | SDPA behaviour recorded as-is | 0.0000 | False |  | True |
| float16 | sdpa_math | ok | SDPA behaviour recorded as-is | 0.0000 | False |  | True |
| float16 | sdpa_efficient | ok | SDPA behaviour recorded as-is | 0.0000 | False |  | True |
