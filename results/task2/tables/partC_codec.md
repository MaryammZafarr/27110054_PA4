### C5: packed-cache encode/decode and decode-step latency (ms, mean of 10 warmed reps)

decode_step_with_unpack = unpack + dequantise all layers + one-token forward with ordinary SDPA on the dequantised FP16 cache

| case | context_len | batch | prefill | layout | serialized_bytes | formula_bytes | fp16_cache_bytes | pack_ms | unpack_dequant_ms | decode_step_fp16_ms | decode_step_with_unpack_ms | slowdown | peak_MiB_step_unpack | peak_MiB_step_fp16 | reps | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| KV-2048-start-0-00 | 2633 | 1 | direct batch | kivi_int4 | 21417984 | 21417984 | 75493376 | 24.9216 | 13.3913 | 38.5164 | 58.4940 | 1.5187 | 3294.9253 | 3106.0239 | 10 |  |
| KV-2048-start-0-00 | 2633 | 1 | direct batch | tokenwise_int4 | 21417984 | 21417984 | 75493376 | 24.4438 | 12.4783 | 38.5164 | 52.0589 | 1.3516 | 3294.9165 | 3106.0239 | 10 |  |
| KV-2048-start-0-00 | 2633 | 1 | direct batch | kivi_int2 | 12013568 | 12013568 | 75493376 | 28.2074 | 17.4349 | 38.5164 | 57.6374 | 1.4964 | 3285.9565 | 3106.0239 | 10 |  |
| KV-2048-start-0-00 | 2633 | 8 | direct batch | kivi_int4 | 171343872 | 171343872 | 603947008 | 113.2792 | 102.5251 | 142.6920 | 249.9255 | 1.7515 | 5264.1494 | 3945.9502 | 10 |  |
| KV-2048-start-0-00 | 2633 | 8 | direct batch | tokenwise_int4 | 171343872 | 171343872 | 603947008 | 117.5553 | 96.2174 | 142.6920 | 243.0832 | 1.7036 | 5264.1455 | 3945.9502 | 10 |  |
| KV-2048-start-0-00 | 2633 | 8 | direct batch | kivi_int2 | 96108544 | 96108544 | 603947008 | 114.9720 | 122.7048 | 142.6920 | 269.8861 | 1.8914 | 5216.8730 | 3945.9502 | 10 |  |
| KV-4096-start-0-00 | 5217 | 1 | direct batch | kivi_int4 | 42749952 | 42749952 | 149581824 | 30.1036 | 24.3471 | 53.7171 | 79.1758 | 1.4739 | 3529.0420 | 3202.9189 | 10 |  |
| KV-4096-start-0-00 | 5217 | 1 | direct batch | tokenwise_int4 | 42749952 | 42749952 | 149581824 | 31.8333 | 22.5978 | 53.7171 | 77.1524 | 1.4363 | 3529.0093 | 3202.9189 | 10 |  |
| KV-4096-start-0-00 | 5217 | 1 | direct batch | kivi_int2 | 24170496 | 24170496 | 149581824 | 29.3551 | 28.5438 | 53.7171 | 83.3438 | 1.5515 | 3511.3232 | 3202.9189 | 10 |  |
| KV-4096-start-0-00 |  | 8 |  | - |  |  |  |  |  |  |  |  |  |  |  | oom (direct batch prefill; re-run below with a replicated batch-1 prefill) |
| KV-4096-start-0-00 | 5217 | 8 | replicated batch-1 | kivi_int4 | 341999616 | 341999616 | 1196654592 | 217.0499 | 200.6451 | 288.4178 | 498.4878 | 1.7284 | 7524.7319 | 4913.9937 | 10 |  |
| KV-4096-start-0-00 | 5217 | 8 | replicated batch-1 | tokenwise_int4 | 341999616 | 341999616 | 1196654592 | 226.1549 | 189.1678 | 288.4178 | 486.2199 | 1.6858 | 7524.7280 | 4913.9937 | 10 |  |
| KV-4096-start-0-00 | 5217 | 8 | replicated batch-1 | kivi_int2 | 193363968 | 193363968 | 1196654592 | 221.7196 | 240.2326 | 288.4178 | 537.8950 | 1.8650 | 7382.9780 | 4913.9937 | 10 |  |
