### Systems cost per policy (means over prompts; times in ms, synchronized)

packed_context_bytes = serialized size; working_cache_tensor_bytes_end = FP16 tensors actually held on the GPU (quantised entries are dequantised before ordinary SDPA, so they do not shrink); prefill peak is shared - eviction after prefill cannot reduce it

| policy | target_tokens | n | prefill_shared_ms | score_ms | compress_ms | suffix_ms | decode_ms_per_token | packed_context_bytes | working_cache_tensor_bytes_end | peak_allocated_MiB | prefill_peak_allocated_MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| fp16_full | 2048 | 90 | 1174.9530 | 0.0000 | 5.1530 | 42.3095 | 32.6960 | 7.534e+07 | 7.645e+07 | 3278.7095 | 3891.3930 |
| fp16_full | 4096 | 90 | 3781.8810 | 0.0000 | 5.0431 | 49.0146 | 44.1480 | 1.496e+08 | 1.507e+08 | 3496.2967 | 6206.0569 |
| evict_sink_recent | 2048 | 90 | 1174.9530 | 0.0000 | 2.7136 | 41.7094 | 32.7836 | 2.168e+07 | 2.279e+07 | 3118.3834 | 3891.3930 |
| evict_sink_recent | 4096 | 90 | 3781.8810 | 0.0000 | 2.9880 | 40.9436 | 32.1768 | 4.272e+07 | 4.383e+07 | 3221.7710 | 6206.0569 |
| evict_question | 2048 | 90 | 1174.9530 | 65.3635 | 3.2334 | 41.4317 | 32.7731 | 2.168e+07 | 2.279e+07 | 3121.2814 | 3891.3930 |
| evict_question | 4096 | 90 | 3781.8810 | 91.8716 | 3.8462 | 41.8131 | 32.2861 | 4.272e+07 | 4.383e+07 | 3224.6689 | 6206.0569 |
| int4_tokenwise | 2048 | 90 | 1174.9530 | 0.0000 | 76.5117 | 54.7054 | 37.3671 | 2.171e+07 | 7.674e+07 | 3284.7604 | 3891.3930 |
| int4_tokenwise | 4096 | 90 | 3781.8810 | 0.0000 | 108.5676 | 68.0698 | 50.0321 | 4.275e+07 | 1.510e+08 | 3502.2184 | 6206.0569 |
| int4_kivi | 2048 | 90 | 1174.9530 | 0.0000 | 77.8380 | 54.7857 | 32.6599 | 2.171e+07 | 7.645e+07 | 3283.9410 | 3891.3930 |
| int4_kivi | 4096 | 90 | 3781.8810 | 0.0000 | 111.3057 | 68.6878 | 44.4323 | 4.275e+07 | 1.507e+08 | 3501.8528 | 6206.0569 |
| hybrid_int2 | 2048 | 90 | 1174.9530 | 65.3635 | 90.9986 | 41.7772 | 32.7226 | 2.115e+07 | 7.645e+07 | 3283.9627 | 3891.3930 |
| hybrid_int2 | 4096 | 90 | 3781.8810 | 91.8716 | 117.1320 | 44.8484 | 44.1226 | 4.120e+07 | 1.507e+08 | 3501.8392 | 6206.0569 |
