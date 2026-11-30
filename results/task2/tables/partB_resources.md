### Theoretical (T=256) vs measured training cost per architecture

window/dilated/hybrid-local are executed as SDPA with a dense boolean mask, so the measured cost is that of masked dense attention, not of a sparse kernel

| arch | softmax_pairs_per_layer_T256 | dense_causal_pairs_per_layer | max_candidates_per_query_per_head | state_values_per_layer | state_bytes_per_layer_fp32 | state | measured_ms_per_update | measured_train_peak_MiB | params |
|---|---|---|---|---|---|---|---|---|---|
| dense | 131584 | 131584 | [256, 256, 256, 256] | 65536 | 262144 | full KV cache of 256 tokens | 14.0194 | 696.0108 | 462592 |
| window | 57472 | 131584 | [64, 64, 64, 64] | 16384 | 65536 | KV ring buffer of 64 tokens | 16.0606 | 696.2515 | 462592 |
| dilated | 45376 | 131584 | [64, 64, 64, 64] | 40576 | 162304 | 2 local heads x 64 tokens + 2 dilated heads x last 253 tokens (offsets reach 252) | 16.2455 | 694.3042 | 462592 |
| linear | 0 | 131584 | [256, 256, 256, 256] | 4224 | 16896 | 4 heads x (S: 32x32 + z: 32) | 38.9093 | 3636.5894 | 462592 |
| hybrid_l1w16 | 3976 | 131584 | [16, 256, 256, 256] | 4192 | 16768 | 1 local heads x 16-token KV buffer + 3 linear states | 35.9978 | 5821.1556 | 462592 |
| hybrid_l2w16 | 7952 | 131584 | [16, 16, 256, 256] | 4160 | 16640 | 2 local heads x 16-token KV buffer + 2 linear states | 30.1357 | 5045.1973 | 462592 |
