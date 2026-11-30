### Checkpoints: rule 'final' (dev forward KL = diagnostic only)

fixed rule: the final checkpoint (update 157) of every method/seed; the token-weighted development forward KL(p_T || q) of the saved intermediate checkpoints is logged as a diagnostic only and selects nothing

| run | update | dev_fkl | chosen |
|---|---|---|---|
| offpolicy_s6304 | 40 | 0.1377 | False |
| offpolicy_s6304 | 79 | 0.1342 | False |
| offpolicy_s6304 | 118 | 0.1316 | False |
| offpolicy_s6304 | 157 | 0.1279 | True |
| offpolicy_s6305 | 40 | 0.135 | False |
| offpolicy_s6305 | 79 | 0.135 | False |
| offpolicy_s6305 | 118 | 0.1244 | False |
| offpolicy_s6305 | 157 | 0.1234 | True |
| onpolicy_s6304 | 40 | 0.1496 | False |
| onpolicy_s6304 | 79 | 0.1392 | False |
| onpolicy_s6304 | 118 | 0.1383 | False |
| onpolicy_s6304 | 157 | 0.1371 | True |
| onpolicy_s6305 | 40 | 0.1395 | False |
| onpolicy_s6305 | 79 | 0.1343 | False |
| onpolicy_s6305 | 118 | 0.1308 | False |
| onpolicy_s6305 | 157 | 0.1312 | True |
