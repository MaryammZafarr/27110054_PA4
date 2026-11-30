### Attention latency (ms, mean/std of 10 warmed reps) and memory

forward = torch.no_grad forward only; forward_backward = forward + backward w.r.t. Q,K,V. 'tiled' is a pure-PyTorch online-softmax reference with autograd backward, not a fused kernel.

| L | dtype | impl | forward_status | forward_mean_ms | forward_std_ms | forward_peak_allocated_MiB | forward_peak_reserved_MiB | forward_backward_status | forward_backward_mean_ms | forward_backward_std_ms | forward_backward_peak_allocated_MiB | forward_backward_peak_reserved_MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | float32 | dense | ok | 0.8567 | 0.1897 | 24.3359 | 64.0000 | ok | 1.5290 | 0.0571 | 32.8223 | 46.0000 |
| 256 | float32 | tiled | ok | 2.5076 | 0.0952 | 23.7871 | 48.0000 | ok | 5.0368 | 0.1394 | 24.0244 | 50.0000 |
| 256 | float32 | sdpa_default | ok | 0.0926 | 0.0064 | 21.7500 | 48.0000 | ok | 0.4922 | 0.0267 | 22.7734 | 48.0000 |
| 256 | float32 | sdpa_math | ok | 0.4483 | 0.0380 | 26.5024 | 48.0000 | ok | 1.0048 | 0.0230 | 29.7500 | 48.0000 |
| 256 | float32 | sdpa_efficient | ok | 0.2013 | 0.0103 | 21.7500 | 48.0000 | ok | 0.7260 | 0.0219 | 22.7734 | 48.0000 |
| 256 | float32 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 256 | float32 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 256 | float16 | dense | ok | 0.7040 | 0.0464 | 21.8242 | 48.0000 | ok | 1.5762 | 0.0871 | 24.5684 | 50.0000 |
| 256 | float16 | tiled | ok | 2.7357 | 0.0625 | 21.1621 | 46.0000 | ok | 5.7166 | 0.5311 | 22.2949 | 48.0000 |
| 256 | float16 | sdpa_default | ok | 0.0911 | 0.0098 | 19.0000 | 44.0000 | ok | 0.4234 | 0.0235 | 19.7661 | 44.0000 |
| 256 | float16 | sdpa_math | ok | 0.5444 | 0.0519 | 25.5024 | 48.0000 | ok | 1.2769 | 0.0806 | 27.7500 | 48.0000 |
| 256 | float16 | sdpa_efficient | ok | 0.1205 | 0.0163 | 19.0000 | 44.0000 | ok | 0.4808 | 0.0320 | 19.7661 | 44.0000 |
| 256 | float16 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 256 | float16 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 512 | float32 | dense | ok | 1.0934 | 0.0089 | 45.2969 | 68.0000 | ok | 2.9208 | 0.0090 | 73.5195 | 94.0000 |
| 512 | float32 | tiled | ok | 7.0443 | 0.1816 | 29.5332 | 54.0000 | ok | 13.8885 | 0.3247 | 33.3350 | 60.0000 |
| 512 | float32 | sdpa_default | ok | 0.4465 | 0.0124 | 27.2500 | 52.0000 | ok | 1.6440 | 0.0070 | 29.2969 | 54.0000 |
| 512 | float32 | sdpa_math | ok | 0.9472 | 0.0141 | 46.2544 | 54.0000 | ok | 2.1027 | 0.0100 | 59.2500 | 74.0000 |
| 512 | float32 | sdpa_efficient | ok | 0.4731 | 0.0136 | 27.2500 | 52.0000 | ok | 1.6859 | 0.0161 | 29.2969 | 54.0000 |
| 512 | float32 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 512 | float32 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 512 | float16 | dense | ok | 0.8803 | 0.2012 | 33.5234 | 46.0000 | ok | 1.7907 | 0.0418 | 45.0117 | 68.0000 |
| 512 | float16 | tiled | ok | 8.4182 | 0.1595 | 23.9121 | 50.0000 | ok | 15.4627 | 0.2186 | 30.1055 | 56.0000 |
| 512 | float16 | sdpa_default | ok | 0.1598 | 0.0097 | 21.7500 | 48.0000 | ok | 0.5987 | 0.0195 | 23.2822 | 48.0000 |
| 512 | float16 | sdpa_math | ok | 1.0545 | 0.0175 | 44.2544 | 52.0000 | ok | 2.2545 | 0.0213 | 55.2500 | 72.0000 |
| 512 | float16 | sdpa_efficient | ok | 0.2053 | 0.0353 | 21.7500 | 46.0000 | ok | 0.6554 | 0.0182 | 23.2822 | 48.0000 |
| 512 | float16 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 512 | float16 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 1024 | float32 | dense | ok | 3.2717 | 0.0116 | 122.8438 | 140.0000 | ok | 8.4537 | 0.1458 | 227.2891 | 236.0000 |
| 1024 | float32 | tiled | ok | 23.2817 | 0.4621 | 41.5332 | 78.0000 | ok | 45.0564 | 0.5257 | 58.2490 | 96.0000 |
| 1024 | float32 | sdpa_default | ok | 0.9782 | 0.0423 | 38.2500 | 72.0000 | ok | 4.0520 | 0.0315 | 42.3438 | 74.0000 |
| 1024 | float32 | sdpa_math | ok | 2.5543 | 0.0373 | 114.2583 | 138.0000 | ok | 5.4078 | 0.0152 | 166.2500 | 202.0000 |
| 1024 | float32 | sdpa_efficient | ok | 1.1345 | 0.0206 | 38.2500 | 72.0000 | ok | 4.4354 | 0.0524 | 42.3438 | 74.0000 |
| 1024 | float32 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 1024 | float32 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 1024 | float16 | dense | ok | 1.9284 | 0.0159 | 75.2969 | 96.0000 | ok | 4.9134 | 0.0068 | 122.2734 | 148.0000 |
| 1024 | float16 | tiled | ok | 25.4313 | 0.4687 | 29.5332 | 54.0000 | ok | 51.4106 | 1.4832 | 55.7490 | 82.0000 |
| 1024 | float16 | sdpa_default | ok | 0.2912 | 0.0096 | 27.2500 | 52.0000 | ok | 1.2476 | 0.0192 | 30.3145 | 54.0000 |
| 1024 | float16 | sdpa_math | ok | 2.7727 | 0.0148 | 110.2583 | 136.0000 | ok | 5.7813 | 0.0387 | 158.2500 | 202.0000 |
| 1024 | float16 | sdpa_efficient | ok | 0.3220 | 0.0144 | 27.2500 | 52.0000 | ok | 1.3117 | 0.0371 | 30.3145 | 54.0000 |
| 1024 | float16 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 1024 | float16 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 2048 | float32 | dense | ok | 11.8801 | 0.6384 | 423.4375 | 556.0000 | ok | 27.8298 | 0.1547 | 824.3281 | 852.0000 |
| 2048 | float32 | tiled | ok | 81.3858 | 1.0492 | 65.5332 | 88.0000 | ok | 162.4180 | 5.3854 | 132.7725 | 160.0000 |
| 2048 | float32 | sdpa_default | ok | 1.9263 | 0.0333 | 60.2500 | 80.0000 | ok | 8.3657 | 0.0989 | 68.4375 | 82.0000 |
| 2048 | float32 | sdpa_math | ok | 7.3247 | 0.1859 | 364.2661 | 386.0000 | ok | 15.6403 | 0.2453 | 572.2500 | 626.0000 |
| 2048 | float32 | sdpa_efficient | ok | 1.4139 | 0.0364 | 60.2500 | 80.0000 | ok | 6.9404 | 0.7117 | 68.4375 | 82.0000 |
| 2048 | float32 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 2048 | float32 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 2048 | float16 | dense | ok | 5.4218 | 0.0918 | 232.3438 | 298.0000 | ok | 14.5844 | 0.1540 | 422.2969 | 446.0000 |
| 2048 | float16 | tiled | ok | 90.9516 | 1.1981 | 41.5332 | 66.0000 | ok | 184.4154 | 5.2678 | 143.8975 | 172.0000 |
| 2048 | float16 | sdpa_default | ok | 0.8528 | 0.0187 | 38.2500 | 60.0000 | ok | 3.6992 | 0.0313 | 44.3789 | 62.0000 |
| 2048 | float16 | sdpa_math | ok | 9.9198 | 0.4067 | 356.2661 | 386.0000 | ok | 16.6797 | 0.3209 | 556.2500 | 626.0000 |
| 2048 | float16 | sdpa_efficient | ok | 0.4103 | 0.0152 | 38.2500 | 60.0000 | ok | 1.5812 | 0.0095 | 44.3789 | 62.0000 |
| 2048 | float16 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 2048 | float16 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 4096 | float32 | dense | ok | 40.6375 | 0.1638 | 1606.6250 | 2130.0000 | ok | 108.2550 | 0.6764 | 3176.4062 | 3706.0000 |
| 4096 | float32 | tiled | ok | 310.8024 | 5.6801 | 113.5332 | 604.0000 | ok | 615.7466 | 7.5228 | 378.5693 | 878.0000 |
| 4096 | float32 | sdpa_default | ok | 6.2956 | 0.7857 | 104.2500 | 552.0000 | ok | 27.8635 | 0.4117 | 120.6250 | 554.0000 |
| 4096 | float32 | sdpa_math | ok | 30.1026 | 0.1760 | 1320.2817 | 1578.0000 | ok | 61.4628 | 0.4545 | 2152.2500 | 2602.0000 |
| 4096 | float32 | sdpa_efficient | ok | 6.2206 | 0.7334 | 104.2500 | 552.0000 | ok | 28.0415 | 0.6987 | 120.6250 | 554.0000 |
| 4096 | float32 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 4096 | float32 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 4096 | float16 | dense | ok | 21.9954 | 0.1557 | 840.4375 | 1066.0000 | ok | 58.1804 | 0.4611 | 1604.3438 | 2090.0000 |
| 4096 | float16 | tiled | ok | 344.1432 | 6.3848 | 65.5332 | 816.0000 | ok | 718.3752 | 10.3084 | 465.6943 | 1222.0000 |
| 4096 | float16 | sdpa_default | ok | 1.3508 | 0.0297 | 60.2500 | 296.0000 | ok | 6.7503 | 0.4431 | 72.5078 | 298.0000 |
| 4096 | float16 | sdpa_math | ok | 33.1500 | 0.1905 | 1304.2817 | 1450.0000 | ok | 65.0484 | 0.6238 | 2120.2500 | 2474.0000 |
| 4096 | float16 | sdpa_efficient | ok | 1.3743 | 0.0260 | 60.2500 | 424.0000 | ok | 6.7720 | 0.5999 | 72.5078 | 426.0000 |
| 4096 | float16 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 4096 | float16 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 8192 | float32 | dense | ok | 173.0084 | 0.3249 | 6301.0000 | 8298.0000 | ok | 469.6869 | 1.7656 | 12512.5625 | 14490.0000 |
| 8192 | float32 | tiled | ok | 1179.8427 | 10.4333 | 209.5332 | 2156.0000 | ok | 2766.8333 | 12.4129 | 1257.1631 | 3220.0000 |
| 8192 | float32 | sdpa_default | ok | 26.2189 | 1.0273 | 192.2500 | 2136.0000 | ok | 105.9002 | 0.6374 | 225.0000 | 2138.0000 |
| 8192 | float32 | sdpa_math | ok | 126.6032 | 1.4142 | 5056.3130 | 6218.0000 | ok | 265.5031 | 1.7718 | 8384.2500 | 10314.0000 |
| 8192 | float32 | sdpa_efficient | ok | 25.8552 | 0.4703 | 192.2500 | 2104.0000 | ok | 107.3046 | 0.4836 | 225.0000 | 2106.0000 |
| 8192 | float32 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 8192 | float32 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 8192 | float16 | dense | ok | 89.4963 | 0.4646 | 3232.6250 | 4138.0000 | ok | 235.6570 | 0.6072 | 6296.4375 | 8234.0000 |
| 8192 | float16 | tiled | ok | 1343.4407 | 14.1039 | 113.5332 | 3124.0000 | ok | 2870.9152 | 35.3455 | 1688.2881 | 4708.0000 |
| 8192 | float16 | sdpa_default | ok | 5.1411 | 1.1325 | 104.2500 | 3112.0000 | ok | 27.4847 | 1.0658 | 128.7656 | 3114.0000 |
| 8192 | float16 | sdpa_math | ok | 140.1967 | 0.7970 | 5024.3130 | 5674.0000 | ok | 284.4661 | 0.9447 | 8320.2500 | 9258.0000 |
| 8192 | float16 | sdpa_efficient | ok | 5.0280 | 1.0183 | 104.2500 | 1064.0000 | ok | 27.4804 | 0.5949 | 128.7656 | 1066.0000 |
| 8192 | float16 | sdpa_flash | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
| 8192 | float16 | sdpa_cudnn | unsupported: No available kernel. Aborting execution. |  |  |  |  | unsupported: No available kernel. Aborting execution. |  |  |  |  |
