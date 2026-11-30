### Architectural access: fraction of K=16 test queries whose value token has any 2-layer path

W=64 two-layer window: max span 2(W-1) = 126, so far-regime values are unreachable by construction

| arch | max_two_layer_span | K16/far reachable | K16/mixed reachable | K16/near reachable |
|---|---|---|---|---|
| dense | 255 | 1.0000 | 1.0000 | 1.0000 |
| window | 126 | 0.0000 | 0.4974 | 1.0000 |
| dilated | 255 | 1.0000 | 1.0000 | 1.0000 |
| linear | 255 | 1.0000 | 1.0000 | 1.0000 |
| hybrid_l1w16 | 255 | 1.0000 | 1.0000 | 1.0000 |
| hybrid_l2w16 | 255 | 1.0000 | 1.0000 | 1.0000 |
