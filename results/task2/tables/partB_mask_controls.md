### Train-versus-test mask controls (test accuracy, mean±std)

top-k rows are post-hoc diagnostics on the trained dense models: every score is computed densely, then only the k largest per query enter the softmax

| model | test_time_attention | label | K16_far | K16_mixed | K16_near | K4_far | K4_mixed | K4_near | K8_far | K8_mixed | K8_near |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense_mixed_K16 | as trained (dense) | primary result | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |  |  |  |
| dense_mixed_K16 | window_test | isolation control (train dense, test W=64) | 0.016±0.000 | 0.224±0.001 | 1.000±0.000 |  |  |  |  |  |  |
| dense_mixed_K16 | topk:8 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |  |  |  |
| dense_mixed_K16 | topk:16 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |  |  |  |
| dense_mixed_K16 | topk:32 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |  |  |  |
| dense_mixed_K16 | topk:64 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |  |  |  |
| window_mixed_K16 | trained with W=64 (separately trained) | primary result | 0.014±0.000 | 0.042±0.000 | 0.071±0.001 |  |  |  |  |  |  |
| dense_mixed_K4 | as trained (dense) | primary result |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |
| dense_mixed_K4 | window_test | isolation control (train dense, test W=64) |  |  |  | 0.013±0.002 | 0.258±0.002 | 1.000±0.000 |  |  |  |
| dense_mixed_K4 | topk:8 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |
| dense_mixed_K4 | topk:16 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |
| dense_mixed_K4 | topk:32 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |
| dense_mixed_K4 | topk:64 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |  |  |  |
| dense_mixed_K8 | as trained (dense) | primary result |  |  |  |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |
| dense_mixed_K8 | window_test | isolation control (train dense, test W=64) |  |  |  |  |  |  | 0.015±0.002 | 0.243±0.000 | 1.000±0.000 |
| dense_mixed_K8 | topk:8 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) |  |  |  |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |
| dense_mixed_K8 | topk:16 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) |  |  |  |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |
| dense_mixed_K8 | topk:32 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) |  |  |  |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |
| dense_mixed_K8 | topk:64 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) |  |  |  |  |  |  | 1.000±0.000 | 1.000±0.000 | 1.000±0.000 |
| dense_near_K16 | as trained (dense) | primary result | 0.998±0.001 | 0.999±0.001 | 1.000±0.000 |  |  |  |  |  |  |
| dense_near_K16 | window_test | isolation control (train dense, test W=64) | 0.016±0.000 | 0.224±0.000 | 1.000±0.000 |  |  |  |  |  |  |
| dense_near_K16 | topk:8 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) | 0.996±0.003 | 0.998±0.002 | 1.000±0.000 |  |  |  |  |  |  |
| dense_near_K16 | topk:16 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) | 0.997±0.002 | 0.999±0.001 | 1.000±0.000 |  |  |  |  |  |  |
| dense_near_K16 | topk:32 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) | 0.998±0.002 | 0.999±0.001 | 1.000±0.000 |  |  |  |  |  |  |
| dense_near_K16 | topk:64 | POST-HOC DIAGNOSTIC (test-time only, trained dense model; not a required condition) | 0.998±0.002 | 0.999±0.001 | 1.000±0.000 |  |  |  |  |  |  |
| window_near_K16 | trained with W=64 (separately trained) | primary result | 0.016±0.001 | 0.224±0.000 | 1.000±0.000 |  |  |  |  |  |  |
