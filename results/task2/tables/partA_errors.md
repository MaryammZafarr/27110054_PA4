### Output / gradient error vs dense FP32 reference

reference = row-blocked dense FP32; 'reference_fp32_vs_fp64' = error floor of the FP32 reference

| L | dtype | impl | status | out_rel_fro_err | out_max_abs_err | dq_rel_fro_err | dk_rel_fro_err | dv_rel_fro_err | dq_max_abs_err | out_finite | dq_finite |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | float32 | reference_fp32_vs_fp64 | ok | 2.353e-07 | 7.207e-07 | 2.915e-07 | 4.225e-07 | 4.140e-07 | 6.707e-07 | True | True |
| 256 | float32 | dense | ok | 7.701e-08 | 4.768e-07 | 1.233e-07 | 1.452e-07 | 1.063e-07 | 3.576e-07 | True | True |
| 256 | float32 | tiled | ok | 1.903e-07 | 5.364e-07 | 2.967e-07 | 4.034e-07 | 3.107e-07 | 1.907e-06 | True | True |
| 256 | float32 | sdpa_default | ok | 2.109e-07 | 6.557e-07 | 2.972e-07 | 4.086e-07 | 3.978e-07 | 8.345e-07 | True | True |
| 256 | float16 | reference_fp32_vs_fp64 | ok | 2.267e-07 | 7.110e-07 | 2.842e-07 | 4.177e-07 | 3.984e-07 | 7.363e-07 | True | True |
| 256 | float16 | dense | ok | 5.004e-04 | 0.0017 | 6.718e-04 | 6.694e-04 | 5.038e-04 | 0.0029 | True | True |
| 256 | float16 | tiled | ok | 4.385e-04 | 0.0018 | 5.781e-04 | 6.038e-04 | 4.856e-04 | 0.0016 | True | True |
| 256 | float16 | sdpa_default | ok | 2.425e-04 | 9.120e-04 | 4.046e-04 | 3.928e-04 | 2.890e-04 | 0.0023 | True | True |
| 512 | float32 | reference_fp32_vs_fp64 | ok | 2.741e-07 | 6.739e-07 | 3.266e-07 | 5.555e-07 | 5.516e-07 | 7.946e-07 | True | True |
| 512 | float32 | dense | ok | 8.223e-08 | 3.576e-07 | 1.302e-07 | 1.599e-07 | 1.177e-07 | 9.537e-07 | True | True |
| 512 | float32 | tiled | ok | 2.312e-07 | 5.960e-07 | 3.099e-07 | 5.390e-07 | 4.840e-07 | 9.909e-07 | True | True |
| 512 | float32 | sdpa_default | ok | 2.686e-07 | 7.749e-07 | 3.513e-07 | 5.486e-07 | 5.451e-07 | 7.153e-07 | True | True |
| 512 | float16 | reference_fp32_vs_fp64 | ok | 2.651e-07 | 1.099e-06 | 3.125e-07 | 5.501e-07 | 5.472e-07 | 6.796e-07 | True | True |
| 512 | float16 | dense | ok | 5.240e-04 | 0.0018 | 7.029e-04 | 6.962e-04 | 5.310e-04 | 0.0041 | True | True |
| 512 | float16 | tiled | ok | 4.598e-04 | 0.0013 | 5.853e-04 | 6.159e-04 | 5.239e-04 | 0.0026 | True | True |
| 512 | float16 | sdpa_default | ok | 2.453e-04 | 9.518e-04 | 3.729e-04 | 3.720e-04 | 2.893e-04 | 0.0011 | True | True |
| 1024 | float32 | reference_fp32_vs_fp64 | ok | 3.262e-07 | 7.295e-07 | 3.950e-07 | 7.632e-07 | 7.728e-07 | 1.685e-06 | True | True |
| 1024 | float32 | dense | ok | 9.185e-08 | 2.384e-07 | 1.421e-07 | 1.811e-07 | 1.339e-07 | 3.576e-07 | True | True |
| 1024 | float32 | tiled | ok | 2.857e-07 | 5.662e-07 | 3.813e-07 | 7.544e-07 | 7.239e-07 | 1.907e-06 | True | True |
| 1024 | float32 | sdpa_default | ok | 3.492e-07 | 5.662e-07 | 4.577e-07 | 7.669e-07 | 7.693e-07 | 1.681e-06 | True | True |
| 1024 | float16 | reference_fp32_vs_fp64 | ok | 3.194e-07 | 8.748e-07 | 3.779e-07 | 7.487e-07 | 7.694e-07 | 9.352e-07 | True | True |
| 1024 | float16 | dense | ok | 5.439e-04 | 0.0016 | 7.166e-04 | 7.151e-04 | 5.472e-04 | 0.0023 | True | True |
| 1024 | float16 | tiled | ok | 4.700e-04 | 0.0015 | 6.325e-04 | 6.586e-04 | 5.505e-04 | 0.0019 | True | True |
| 1024 | float16 | sdpa_default | ok | 2.474e-04 | 0.0011 | 3.770e-04 | 3.693e-04 | 2.852e-04 | 0.0013 | True | True |
| 2048 | float32 | reference_fp32_vs_fp64 | ok | 3.892e-07 | 9.445e-07 | 4.626e-07 | 7.605e-07 | 7.572e-07 | 1.139e-06 | True | True |
| 2048 | float32 | dense | ok | 1.044e-07 | 3.576e-07 | 1.560e-07 | 8.214e-07 | 8.047e-07 | 4.768e-07 | True | True |
| 2048 | float32 | tiled | ok | 3.598e-07 | 7.153e-07 | 4.505e-07 | 7.466e-07 | 7.109e-07 | 1.093e-06 | True | True |
| 2048 | float32 | sdpa_default | ok | 4.616e-07 | 7.749e-07 | 5.705e-07 | 7.710e-07 | 7.678e-07 | 1.093e-06 | True | True |
| 2048 | float16 | reference_fp32_vs_fp64 | ok | 3.845e-07 | 8.564e-07 | 4.539e-07 | 7.428e-07 | 7.609e-07 | 8.303e-07 | True | True |
| 2048 | float16 | dense | ok | 5.642e-04 | 0.0017 | 7.322e-04 | 7.187e-04 | 5.694e-04 | 0.0027 | True | True |
| 2048 | float16 | tiled | ok | 4.813e-04 | 0.0016 | 6.561e-04 | 6.832e-04 | 5.863e-04 | 0.0017 | True | True |
| 2048 | float16 | sdpa_default | ok | 2.519e-04 | 9.043e-04 | 3.793e-04 | 3.735e-04 | 2.886e-04 | 0.0013 | True | True |
| 4096 | float32 | dense | ok | 1.152e-07 | 3.576e-07 | 1.713e-07 | 1.372e-06 | 1.358e-06 | 7.749e-07 | True | True |
| 4096 | float32 | tiled | ok | 4.672e-07 | 7.451e-07 | 5.556e-07 | 7.298e-07 | 7.119e-07 | 8.941e-07 | True | True |
| 4096 | float32 | sdpa_default | ok | 6.218e-07 | 7.898e-07 | 7.253e-07 | 7.693e-07 | 7.774e-07 | 9.835e-07 | True | True |
| 4096 | float16 | dense | ok | 5.760e-04 | 0.0029 | 7.809e-04 | 7.300e-04 | 5.864e-04 | 0.0023 | True | True |
| 4096 | float16 | tiled | ok | 4.896e-04 | 0.0019 | 7.068e-04 | 7.300e-04 | 6.298e-04 | 0.0018 | True | True |
| 4096 | float16 | sdpa_default | ok | 2.559e-04 | 9.236e-04 | 3.767e-04 | 3.726e-04 | 2.888e-04 | 0.0019 | True | True |
| 8192 | float32 | dense | ok | 1.297e-07 | 2.384e-07 | 1.862e-07 | 2.051e-06 | 2.036e-06 | 4.768e-07 | True | True |
| 8192 | float32 | tiled | ok | 6.120e-07 | 6.557e-07 | 7.082e-07 | 7.274e-07 | 7.122e-07 | 1.431e-06 | True | True |
| 8192 | float32 | sdpa_default | ok | 8.331e-07 | 9.537e-07 | 8.962e-07 | 7.948e-07 | 8.069e-07 | 7.153e-07 | True | True |
| 8192 | float16 | dense | ok | 6.066e-04 | 0.0019 | 0.0011 | 7.454e-04 | 6.047e-04 | 0.0027 | True | True |
| 8192 | float16 | tiled | ok | 5.074e-04 | 0.0012 | 7.755e-04 | 7.930e-04 | 7.005e-04 | 0.0022 | True | True |
| 8192 | float16 | sdpa_default | ok | 2.596e-04 | 0.0010 | 3.778e-04 | 3.718e-04 | 2.891e-04 | 0.0027 | True | True |
