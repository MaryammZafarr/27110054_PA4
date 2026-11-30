### Paired bootstrap over test sequences (10000 resamples; per-sequence accuracy averaged over seeds), percentage points

| comparison | test_cell | diff_acc_pp | ci95_lo_pp | ci95_hi_pp | n_seq |
|---|---|---|---|---|---|
| window_mixed_K16 - dense_mixed_K16 [window_test] | K16/mixed | -18.2231 | -18.8375 | -17.6270 | 1024 |
| window_mixed_K16 - dense_mixed_K16 [window_test] | K16/near | -92.9097 | -93.0868 | -92.7307 | 1024 |
| window_near_K16 - dense_near_K16 | K16/near | 0.0000 | 0.0000 | 0.0000 | 1024 |
| linear_mixed_K16 - dense_mixed_K16 | K16/mixed | -34.0047 | -34.2082 | -33.8013 | 1024 |
| linear_mixed_K4 - dense_mixed_K4 | K4/mixed | -0.4883 | -0.6185 | -0.3662 | 1024 |
| dilated_mixed_K16 - window_mixed_K16 | K16/mixed | 2.1749 | 1.9327 | 2.4251 | 1024 |
| dilated_mixed_K16 - dense_mixed_K16 | K16/mixed | -93.6279 | -93.8070 | -93.4489 | 1024 |
| b3_hybrid_l1w16_mixed_K16 - linear_mixed_K16 | K16/mixed | -59.5866 | -59.8572 | -59.3180 | 1024 |
| b3_hybrid_l1w16_mixed_K16 - linear_mixed_K16 | K16/far | -59.6863 | -59.9569 | -59.4096 | 1024 |
| b3_hybrid_l1w16_mixed_K16 - dense_mixed_K16 | K16/mixed | -93.5913 | -93.7785 | -93.3980 | 1024 |
