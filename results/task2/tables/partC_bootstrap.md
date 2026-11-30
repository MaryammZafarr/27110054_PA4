### Paired bootstrap over prompts (10000 resamples)

| comparison | metric | diff | ci95_lo | ci95_hi | n_prompts |
|---|---|---|---|---|---|
| evict_question - evict_sink_recent | accuracy (pp) | 66.6667 | 59.4444 | 73.3333 | 180 |
| evict_question - evict_sink_recent | answer NLL | -1.8319 | -2.0228 | -1.6321 | 180 |
| int4_kivi - int4_tokenwise | accuracy (pp) | 100.0000 | 100.0000 | 100.0000 | 180 |
| int4_kivi - int4_tokenwise | answer NLL | -4.4096 | -4.5436 | -4.2791 | 180 |
| hybrid_int2 - evict_question | accuracy (pp) | -1.1111 | -2.7778 | 0.0000 | 180 |
| hybrid_int2 - evict_question | answer NLL | 0.0049 | 0.0017 | 0.0091 | 180 |
| hybrid_int2 - int4_kivi | accuracy (pp) | -1.1111 | -2.7778 | 0.0000 | 180 |
| hybrid_int2 - int4_kivi | answer NLL | 0.0041 | 8.730e-04 | 0.0083 | 180 |
| int4_kivi - evict_question | accuracy (pp) | 0.0000 | 0.0000 | 0.0000 | 180 |
| int4_kivi - evict_question | answer NLL | 8.039e-04 | 4.469e-04 | 0.0012 | 180 |
| evict_sink_recent - fp16_full | accuracy (pp) | -66.6667 | -73.3333 | -59.4444 | 180 |
| evict_sink_recent - fp16_full | answer NLL | 1.8317 | 1.6320 | 2.0225 | 180 |
| evict_question - fp16_full | accuracy (pp) | 0.0000 | 0.0000 | 0.0000 | 180 |
| evict_question - fp16_full | answer NLL | -1.525e-04 | -3.398e-04 | 3.382e-05 | 180 |
| int4_tokenwise - fp16_full | accuracy (pp) | -100.0000 | -100.0000 | -100.0000 | 180 |
| int4_tokenwise - fp16_full | answer NLL | 4.4103 | 4.2799 | 4.5440 | 180 |
| int4_kivi - fp16_full | accuracy (pp) | 0.0000 | 0.0000 | 0.0000 | 180 |
| int4_kivi - fp16_full | answer NLL | 6.514e-04 | 4.091e-04 | 9.391e-04 | 180 |
| hybrid_int2 - fp16_full | accuracy (pp) | -1.1111 | -2.7778 | 0.0000 | 180 |
| hybrid_int2 - fp16_full | answer NLL | 0.0048 | 0.0015 | 0.0090 | 180 |
