### Every trained run (dense gate first)

did_not_learn: final dev accuracy on the trained cell < 2.0 x 1/K (flag only)

| name | kind | regime | K | seed | n_params | updates | ms_per_update | train_time_s | peak_allocated_MiB | final_dev_acc_trained_cell | did_not_learn | nonfinite_skipped_updates | resumed_from_step |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_mixed_K16_s6304 | dense | mixed | 16 | 6304 | 462592 | 4500 | 14.2409 | 64.0841 | 706.9878 | 1.0000 | False | 0 |  |
| dense_mixed_K16_s6305 | dense | mixed | 16 | 6305 | 462592 | 4500 | 14.2244 | 64.0097 | 706.9878 | 1.0000 | False | 0 |  |
| dense_mixed_K16_s6306 | dense | mixed | 16 | 6306 | 462592 | 4500 | 14.2494 | 64.1222 | 706.9878 | 1.0000 | False | 0 |  |
| dense_mixed_K4_s6304 | dense | mixed | 4 | 6304 | 462592 | 4500 | 13.4041 | 60.3186 | 680.7329 | 1.0000 | False | 0 |  |
| dense_mixed_K4_s6305 | dense | mixed | 4 | 6305 | 462592 | 4500 | 14.1270 | 63.5714 | 680.6206 | 1.0000 | False | 0 |  |
| dense_mixed_K4_s6306 | dense | mixed | 4 | 6306 | 462592 | 4500 | 14.0431 | 63.1938 | 680.6206 | 1.0000 | False | 0 |  |
| dense_mixed_K8_s6304 | dense | mixed | 8 | 6304 | 462592 | 4500 | 14.1302 | 63.5861 | 689.4097 | 1.0000 | False | 0 |  |
| dense_mixed_K8_s6305 | dense | mixed | 8 | 6305 | 462592 | 4500 | 14.1788 | 63.8046 | 689.4097 | 1.0000 | False | 0 |  |
| dense_mixed_K8_s6306 | dense | mixed | 8 | 6306 | 462592 | 4500 | 14.1698 | 63.7643 | 689.4097 | 1.0000 | False | 0 |  |
| dense_near_K16_s6304 | dense | near | 16 | 6304 | 462592 | 4500 | 13.8334 | 62.2505 | 706.9878 | 1.0000 | False | 0 |  |
| dense_near_K16_s6305 | dense | near | 16 | 6305 | 462592 | 4500 | 13.8194 | 62.1872 | 706.9878 | 0.9998 | False | 0 |  |
| dense_near_K16_s6306 | dense | near | 16 | 6306 | 462592 | 4500 | 13.8117 | 62.1526 | 706.9878 | 1.0000 | False | 0 |  |
| window_mixed_K16_s6304 | window | mixed | 16 | 6304 | 462592 | 4500 | 16.2902 | 73.3058 | 707.2378 | 0.0430 | True | 0 |  |
| window_mixed_K16_s6305 | window | mixed | 16 | 6305 | 462592 | 4500 | 16.3228 | 73.4524 | 707.2378 | 0.0396 | True | 0 |  |
| window_mixed_K16_s6306 | window | mixed | 16 | 6306 | 462592 | 4500 | 16.3062 | 73.3778 | 707.2378 | 0.0452 | True | 0 |  |
| window_near_K16_s6304 | window | near | 16 | 6304 | 462592 | 4500 | 16.0605 | 72.2723 | 707.2378 | 1.0000 | False | 0 |  |
| window_near_K16_s6305 | window | near | 16 | 6305 | 462592 | 4500 | 16.0618 | 72.2783 | 707.2378 | 1.0000 | False | 0 |  |
| window_near_K16_s6306 | window | near | 16 | 6306 | 462592 | 4500 | 16.0422 | 72.1899 | 707.2378 | 1.0000 | False | 0 |  |
| window_near_K4_s6304 | window | near | 4 | 6304 | 462592 | 4500 | 15.9163 | 71.6235 | 680.8706 | 1.0000 | False | 0 |  |
| window_near_K4_s6305 | window | near | 4 | 6305 | 462592 | 4500 | 15.9344 | 71.7047 | 680.8706 | 1.0000 | False | 0 |  |
| window_near_K4_s6306 | window | near | 4 | 6306 | 462592 | 4500 | 15.9185 | 71.6334 | 680.8706 | 1.0000 | False | 0 |  |
| window_near_K8_s6304 | window | near | 8 | 6304 | 462592 | 4500 | 15.9493 | 71.7719 | 689.6597 | 1.0000 | False | 0 |  |
| window_near_K8_s6305 | window | near | 8 | 6305 | 462592 | 4500 | 15.9564 | 71.8040 | 689.6597 | 1.0000 | False | 0 |  |
| window_near_K8_s6306 | window | near | 8 | 6306 | 462592 | 4500 | 15.9684 | 71.8579 | 689.6597 | 1.0000 | False | 0 |  |
| linear_mixed_K16_s6304 | linear | mixed | 16 | 6304 | 462592 | 4500 | 39.0370 | 175.6666 | 3651.2378 | 0.1040 | True | 0 |  |
| linear_mixed_K16_s6305 | linear | mixed | 16 | 6305 | 462592 | 4500 | 39.0057 | 175.5257 | 3651.2378 | 0.9958 | False | 0 |  |
| linear_mixed_K16_s6306 | linear | mixed | 16 | 6306 | 462592 | 4500 | 39.0201 | 175.5905 | 3651.2378 | 0.8762 | False | 0 |  |
| linear_mixed_K4_s6304 | linear | mixed | 4 | 6304 | 462592 | 4500 | 38.7718 | 174.4731 | 3624.8706 | 0.9961 | False | 0 |  |
| linear_mixed_K4_s6305 | linear | mixed | 4 | 6305 | 462592 | 4500 | 38.7615 | 174.4269 | 3624.8706 | 0.9912 | False | 0 |  |
| linear_mixed_K4_s6306 | linear | mixed | 4 | 6306 | 462592 | 4500 | 38.7743 | 174.4846 | 3624.8706 | 0.9961 | False | 0 |  |
| linear_mixed_K8_s6304 | linear | mixed | 8 | 6304 | 462592 | 4500 | 38.9356 | 175.2102 | 3633.6597 | 0.9961 | False | 0 |  |
| linear_mixed_K8_s6305 | linear | mixed | 8 | 6305 | 462592 | 4500 | 38.9343 | 175.2045 | 3633.6597 | 0.9951 | False | 0 |  |
| linear_mixed_K8_s6306 | linear | mixed | 8 | 6306 | 462592 | 4500 | 38.9436 | 175.2461 | 3633.6597 | 0.9673 | False | 0 |  |
| dilated_mixed_K16_s6304 | dilated | mixed | 16 | 6304 | 462592 | 4500 | 16.2912 | 73.3105 | 707.4878 | 0.0591 | True | 0 |  |
| dilated_mixed_K16_s6305 | dilated | mixed | 16 | 6305 | 462592 | 4500 | 16.2819 | 73.2683 | 707.4878 | 0.0659 | True | 0 |  |
| dilated_mixed_K16_s6306 | dilated | mixed | 16 | 6306 | 462592 | 4500 | 16.3050 | 73.3724 | 707.4878 | 0.0642 | True | 0 |  |
| dilated_mixed_K4_s6304 | dilated | mixed | 4 | 6304 | 462592 | 4500 | 16.2201 | 72.9905 | 681.1206 | 0.2812 | True | 0 |  |
| dilated_mixed_K4_s6305 | dilated | mixed | 4 | 6305 | 462592 | 4500 | 16.1886 | 72.8486 | 681.1206 | 0.5176 | False | 0 |  |
| dilated_mixed_K4_s6306 | dilated | mixed | 4 | 6306 | 462592 | 4500 | 16.1860 | 72.8369 | 681.1206 | 0.2979 | True | 0 |  |
| b3_hybrid_l1w16_mixed_K16_s6304 | hybrid | mixed | 16 | 6304 | 462592 | 4500 | 36.0125 | 162.0562 | 5821.0723 | 0.0654 | True | 0 |  |
| b3_hybrid_l1w16_mixed_K16_s6305 | hybrid | mixed | 16 | 6305 | 462592 | 4500 | 35.9897 | 161.9538 | 5821.1973 | 0.0581 | True | 0 |  |
| b3_hybrid_l1w16_mixed_K16_s6306 | hybrid | mixed | 16 | 6306 | 462592 | 4500 | 35.9911 | 161.9601 | 5821.1973 | 0.0618 | True | 0 |  |
| b3_hybrid_l2w16_mixed_K16_s6304 | hybrid | mixed | 16 | 6304 | 462592 | 4500 | 30.1357 | 135.6104 | 5045.1973 | 0.0605 | True | 0 |  |
