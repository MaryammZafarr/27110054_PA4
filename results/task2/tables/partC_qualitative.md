### Fixed qualitative cases (rule: case 00 of each length x position cell at 8 distractors)

**KV-2048-start-8-00** - gold code `67030`, context 2607 tokens, evidence tokens 241-267

| policy | output | correct | evidence kept/FP16 | answer NLL | KL first token |
|---|---|---|---|---|---|
| fp16_full | `'67030'` | True |  | 5.517e-04 | 0.0000 |
| evict_sink_recent | `'74262'` | False | 0.0000 | 3.5040 | 5.2662 |
| evict_question | `'67030'` | True | 1.0000 | 4.179e-04 | 1.481e-04 |
| int4_tokenwise | `' warehouse warehouse warehouse  warehous'` | False |  | 3.8794 | 3.3446 |
| int4_kivi | `'67030'` | True |  | 0.0010 | 9.123e-04 |
| hybrid_int2 | `'67030'` | True | 1.0000 | 4.640e-04 | 2.175e-04 |

**KV-2048-middle-8-00** - gold code `84561`, context 2613 tokens, evidence tokens 1271-1297

| policy | output | correct | evidence kept/FP16 | answer NLL | KL first token |
|---|---|---|---|---|---|
| fp16_full | `'84561'` | True |  | 0.0118 | 0.0000 |
| evict_sink_recent | `'20488'` | False | 0.0000 | 2.5431 | 3.9857 |
| evict_question | `'84561'` | True | 1.0000 | 0.0026 | 0.0615 |
| int4_tokenwise | `' river river river river river river riv'` | False |  | 4.9425 | 5.3419 |
| int4_kivi | `'84561'` | True |  | 0.0134 | 0.0051 |
| hybrid_int2 | `'84561'` | True | 1.0000 | 0.0204 | 0.0119 |

**KV-2048-end-8-00** - gold code `33634`, context 2614 tokens, evidence tokens 2344-2369

| policy | output | correct | evidence kept/FP16 | answer NLL | KL first token |
|---|---|---|---|---|---|
| fp16_full | `'33634'` | True |  | 8.194e-04 | 0.0000 |
| evict_sink_recent | `'33634'` | True | 1.0000 | 1.430e-04 | 0.0109 |
| evict_question | `'33634'` | True | 1.0000 | 4.688e-04 | 6.718e-04 |
| int4_tokenwise | `'8 parcels  warehouse  warehouse 3 wareho'` | False |  | 4.0735 | 4.1750 |
| int4_kivi | `'33634'` | True |  | 0.0018 | 0.0018 |
| hybrid_int2 | `'33634'` | True | 1.0000 | 0.0013 | 6.581e-04 |

**KV-4096-start-8-00** - gold code `21406`, context 5201 tokens, evidence tokens 435-461

| policy | output | correct | evidence kept/FP16 | answer NLL | KL first token |
|---|---|---|---|---|---|
| fp16_full | `'21406'` | True |  | 1.080e-04 | 0.0000 |
| evict_sink_recent | `'15576'` | False | 0.0000 | 2.8124 | 4.7529 |
| evict_question | `'21406'` | True | 1.0000 | 1.305e-04 | 2.638e-05 |
| int4_tokenwise | `' 6 river   river river  river   river ri'` | False |  | 5.2443 | 7.2069 |
| int4_kivi | `'21406'` | True |  | 1.890e-04 | 1.234e-04 |
| hybrid_int2 | `'21406'` | True | 1.0000 | 7.754e-05 | 4.093e-05 |

**KV-4096-middle-8-00** - gold code `73510`, context 5209 tokens, evidence tokens 2506-2532

| policy | output | correct | evidence kept/FP16 | answer NLL | KL first token |
|---|---|---|---|---|---|
| fp16_full | `'73510'` | True |  | 0.0015 | 0.0000 |
| evict_sink_recent | `'62526'` | False | 0.0000 | 2.8934 | 4.4626 |
| evict_question | `'73510'` | True | 1.0000 | 0.0016 | 1.435e-04 |
| int4_tokenwise | `'  river  river warehouse  river  river r'` | False |  | 3.9866 | 5.0287 |
| int4_kivi | `'73510'` | True |  | 0.0017 | 2.671e-04 |
| hybrid_int2 | `'73510'` | True | 1.0000 | 0.0025 | 0.0018 |

**KV-4096-end-8-00** - gold code `59145`, context 5201 tokens, evidence tokens 4694-4719

| policy | output | correct | evidence kept/FP16 | answer NLL | KL first token |
|---|---|---|---|---|---|
| fp16_full | `'59145'` | True |  | 6.040e-04 | 0.0000 |
| evict_sink_recent | `'59145'` | True | 1.0000 | 8.461e-04 | 0.0050 |
| evict_question | `'59145'` | True | 1.0000 | 3.688e-04 | 6.335e-04 |
| int4_tokenwise | `'                '` | False |  | 3.9921 | 4.7460 |
| int4_kivi | `'59145'` | True |  | 8.529e-04 | 3.814e-04 |
| hybrid_int2 | `'59145'` | True | 1.0000 | 6.815e-04 | 5.245e-05 |

