### Forward-only attention-layer sweep (fixed random embeddings, B=8, H=4, d=32, 10 warmed reps)

| T | op | status | mean_ms | std_ms | peak_allocated_MiB | mask_tensor_bytes | prefix_tensor_bytes_theoretical | impl |
|---|---|---|---|---|---|---|---|---|
| 256 | dense_sdpa | ok | 0.2772 | 0.0173 | 16.3770 | 0 | 0 | SDPA is_causal (no mask tensor) |
| 256 | window_mask | ok | 0.4022 | 0.0120 | 16.6270 | 262144 | 0 | SDPA with dense bool (H,T,T) mask - not a sparse kernel |
| 256 | dilated_mask | ok | 0.3928 | 0.0194 | 16.6270 | 262144 | 0 | SDPA with dense bool (H,T,T) mask - not a sparse kernel |
| 256 | linear_cumsum | ok | 1.4351 | 0.0146 | 112.3770 | 0 | 33554432 | cumsum prefix tensor (B,H,T,d,d_v) materialised |
| 256 | linear_chunked | ok | 1.8985 | 0.0360 | 19.2793 | 0 | 0 | chunked (64) exact causal linear attention, carried d x d_v state |
| 256 | b3_hybrid | ok | 0.8913 | 0.0161 | 64.0020 | 131072 | 16777216 | local heads: SDPA dense bool mask; linear heads: cumsum prefix tensor |
| 1024 | dense_sdpa | ok | 1.3158 | 0.0297 | 33.3770 | 0 | 0 | SDPA is_causal (no mask tensor) |
| 1024 | window_mask | ok | 2.4878 | 0.1673 | 49.3770 | 4194304 | 0 | SDPA with dense bool (H,T,T) mask - not a sparse kernel |
| 1024 | dilated_mask | ok | 2.4720 | 0.0575 | 49.3770 | 4194304 | 0 | SDPA with dense bool (H,T,T) mask - not a sparse kernel |
| 1024 | linear_cumsum | ok | 4.8405 | 0.0375 | 417.3770 | 0 | 134217728 | cumsum prefix tensor (B,H,T,d,d_v) materialised |
| 1024 | linear_chunked | ok | 7.0617 | 0.3489 | 42.2793 | 0 | 0 | chunked (64) exact causal linear attention, carried d x d_v state |
| 1024 | b3_hybrid | ok | 4.0074 | 0.1003 | 225.3770 | 2097152 | 67108864 | local heads: SDPA dense bool mask; linear heads: cumsum prefix tensor |
| 4096 | dense_sdpa | ok | 20.5539 | 0.4043 | 105.3770 | 0 | 0 | SDPA is_causal (no mask tensor) |
| 4096 | window_mask | ok | 44.0182 | 0.4020 | 409.3770 | 67108864 | 0 | SDPA with dense bool (H,T,T) mask - not a sparse kernel |
| 4096 | dilated_mask | ok | 44.2113 | 0.3082 | 409.3770 | 67108864 | 0 | SDPA with dense bool (H,T,T) mask - not a sparse kernel |
| 4096 | linear_cumsum | ok | 19.6649 | 0.0534 | 1641.3770 | 0 | 536870912 | cumsum prefix tensor (B,H,T,d,d_v) materialised |
| 4096 | linear_chunked | ok | 24.2258 | 0.2700 | 138.2793 | 0 | 0 | chunked (64) exact causal linear attention, carried d x d_v state |
| 4096 | b3_hybrid | ok | 33.0079 | 0.4320 | 897.3770 | 33554432 | 268435456 | local heads: SDPA dense bool mask; linear heads: cumsum prefix tensor |
| 8192 | dense_sdpa | ok | 75.9148 | 0.3651 | 201.3770 | 0 | 0 | SDPA is_causal (no mask tensor) |
| 8192 | window_mask | ok | 179.5415 | 0.6255 | 1449.3770 | 268435456 | 0 | SDPA with dense bool (H,T,T) mask - not a sparse kernel |
| 8192 | dilated_mask | ok | 179.7824 | 0.4947 | 1449.3770 | 268435456 | 0 | SDPA with dense bool (H,T,T) mask - not a sparse kernel |
| 8192 | linear_cumsum | ok | 39.5041 | 0.1619 | 3273.3770 | 0 | 1073741824 | cumsum prefix tensor (B,H,T,d,d_v) materialised |
| 8192 | linear_chunked | ok | 49.1218 | 1.4630 | 266.2793 | 0 | 0 | chunked (64) exact causal linear attention, carried d x d_v state |
| 8192 | b3_hybrid | ok | 110.4852 | 0.8868 | 1849.3770 | 134217728 | 536870912 | local heads: SDPA dense bool mask; linear heads: cumsum prefix tensor |
