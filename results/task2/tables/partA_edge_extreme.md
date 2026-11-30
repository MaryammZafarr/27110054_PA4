### Edge case: extreme scores (Q multiplied), error vs FP64 dense reference

| dtype | q_multiplier | impl | max_abs_score | out_rel_fro_err | out_finite |
|---|---|---|---|---|---|
| float32 | 10.0000 | dense_stable | 56.4466 | 9.115e-07 | True |
| float32 | 10.0000 | dense_naive_no_max_subtraction | 56.4466 | 9.102e-07 | True |
| float32 | 10.0000 | tiled | 56.4466 | 9.095e-07 | True |
| float32 | 10.0000 | sdpa_default | 56.4466 | 9.508e-07 | True |
| float32 | 100.0000 | dense_stable | 564.4660 | 2.777e-06 | True |
| float32 | 100.0000 | dense_naive_no_max_subtraction | 564.4660 | nan | False |
| float32 | 100.0000 | tiled | 564.4660 | 2.776e-06 | True |
| float32 | 100.0000 | sdpa_default | 564.4660 | 2.877e-06 | True |
| float32 | 1000.0000 | dense_stable | 5644.6602 | 1.054e-05 | True |
| float32 | 1000.0000 | dense_naive_no_max_subtraction | 5644.6602 | nan | False |
| float32 | 1000.0000 | tiled | 5644.6602 | 1.054e-05 | True |
| float32 | 1000.0000 | sdpa_default | 5644.6602 | 1.042e-05 | True |
| float16 | 10.0000 | dense_stable | 56.4488 | 0.0015 | True |
| float16 | 10.0000 | dense_naive_no_max_subtraction | 56.4488 | nan | False |
| float16 | 10.0000 | tiled | 56.4488 | 0.0015 | True |
| float16 | 10.0000 | sdpa_default | 56.4488 | 2.028e-04 | True |
| float16 | 100.0000 | dense_stable | 564.4166 | 0.0050 | True |
| float16 | 100.0000 | dense_naive_no_max_subtraction | 564.4166 | nan | False |
| float16 | 100.0000 | tiled | 564.4166 | 0.0050 | True |
| float16 | 100.0000 | sdpa_default | 564.4166 | 9.570e-05 | True |
| float16 | 1000.0000 | dense_stable | 5644.9557 | 0.0179 | True |
| float16 | 1000.0000 | dense_naive_no_max_subtraction | 5644.9557 | nan | False |
| float16 | 1000.0000 | tiled | 5644.9557 | 0.0179 | True |
| float16 | 1000.0000 | sdpa_default | 5644.9557 | 3.058e-05 | True |
