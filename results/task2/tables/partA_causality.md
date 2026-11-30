### Causality: perturb K,V after position i0; earlier outputs must not change

| dtype | impl | L | perturbed_from | max_abs_change_at_or_before_i0 | max_abs_change_after_i0 |
|---|---|---|---|---|---|
| float32 | dense | 512 | 201 | 0.0000 | 19.5621 |
| float32 | tiled | 512 | 201 | 0.0000 | 19.5621 |
| float32 | sdpa_default | 512 | 201 | 0.0000 | 19.5621 |
| float16 | dense | 512 | 201 | 0.0000 | 19.5781 |
| float16 | tiled | 512 | 201 | 0.0000 | 19.5625 |
| float16 | sdpa_default | 512 | 201 | 0.0000 | 19.5625 |
