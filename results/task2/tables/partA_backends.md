### SDPA backends on this GPU (forced) and the default dispatch (from profiler kernel names)

| L | dtype | backend | status |
|---|---|---|---|
| 1024 | float32 | math | ok |
| 1024 | float32 | efficient | ok |
| 1024 | float32 | flash | unsupported: No available kernel. Aborting execution. |
| 1024 | float32 | cudnn | unsupported: No available kernel. Aborting execution. |
| 1024 | float16 | math | ok |
| 1024 | float16 | efficient | ok |
| 1024 | float16 | flash | unsupported: No available kernel. Aborting execution. |
| 1024 | float16 | cudnn | unsupported: No available kernel. Aborting execution. |
| 8192 | float32 | math | ok |
| 8192 | float32 | efficient | ok |
| 8192 | float32 | flash | unsupported: No available kernel. Aborting execution. |
| 8192 | float32 | cudnn | unsupported: No available kernel. Aborting execution. |
| 8192 | float16 | math | ok |
| 8192 | float16 | efficient | ok |
| 8192 | float16 | flash | unsupported: No available kernel. Aborting execution. |
| 8192 | float16 | cudnn | unsupported: No available kernel. Aborting execution. |
| 1024 | float32 | default (forward) | dispatched -> efficient |
| 1024 | float32 | default (forward_backward) | dispatched -> efficient |
| 1024 | float16 | default (forward) | dispatched -> efficient |
| 1024 | float16 | default (forward_backward) | dispatched -> efficient |
| 8192 | float32 | default (forward) | dispatched -> efficient |
| 8192 | float32 | default (forward_backward) | dispatched -> efficient |
| 8192 | float16 | default (forward) | dispatched -> efficient |
| 8192 | float16 | default (forward_backward) | dispatched -> efficient |
