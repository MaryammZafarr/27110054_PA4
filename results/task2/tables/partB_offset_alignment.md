### Accuracy by alignment of the value-token distance with the dilation stride 4 (distances >= 64)

| config | test_K | valdist_mod4=0 (dist>=64) | valdist_mod4=1 (dist>=64) | valdist_mod4=2 (dist>=64) | valdist_mod4=3 (dist>=64) |
|---|---|---|---|---|---|
| b3_hybrid_l1w16_mixed_K16 | 16 | 0.066 | 0.063 | 0.066 | 0.063 |
| dense_mixed_K16 | 16 | 1.000 | 1.000 | 1.000 | 1.000 |
| dense_mixed_K4 | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| dense_mixed_K8 | 8 | 1.000 | 1.000 | 1.000 | 1.000 |
| dense_near_K16 | 16 | 0.998 | 0.998 | 0.998 | 0.998 |
| dilated_mixed_K16 | 16 | 0.063 | 0.061 | 0.061 | 0.063 |
| dilated_mixed_K4 | 4 | 0.401 | 0.415 | 0.265 | 0.357 |
| linear_mixed_K16 | 16 | 0.661 | 0.661 | 0.660 | 0.661 |
| linear_mixed_K4 | 4 | 0.994 | 0.997 | 0.995 | 0.995 |
| linear_mixed_K8 | 8 | 0.988 | 0.987 | 0.988 | 0.988 |
| window_mixed_K16 | 16 | 0.023 | 0.023 | 0.024 | 0.024 |
| window_near_K16 | 16 | 0.014 | 0.017 | 0.015 | 0.025 |
| window_near_K4 | 4 | 0.018 | 0.014 | 0.016 | 0.028 |
| window_near_K8 | 8 | 0.017 | 0.015 | 0.016 | 0.026 |
