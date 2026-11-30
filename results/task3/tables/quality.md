### Standalone answer quality (T = 1, caps 512 maths / 32 extraction, 2 repetitions)

measures each model on its own; speculative outputs are never used for this. accuracy = the required fixed extractor (maths: extracted number; extraction: exact format match). gold_contained_posthoc is a POST-HOC LENIENT DIAGNOSTIC added after launch 2: the gold answer appears as a standalone token anywhere in the response, whatever the format; it does not replace accuracy

| model | workload | responses | accuracy | extractable | truncated | format_compliant | relaxed_match | gold_contained_posthoc | mean_tokens |
|---|---|---|---|---|---|---|---|---|---|
| target | familiar | 60 | 0.3333 | 1 | 0.2167 | 0.3333 | 0.3667 | 0.9833 | 14.48 |
| target | math | 120 | 0.6833 | 1 | 0.04167 |  |  |  | 281.5 |
| target | shifted | 60 | 0.65 | 1 | 0.08333 | 0.65 | 0.7 | 0.9167 | 8.883 |
| original | familiar | 60 | 0.3167 | 1 | 0.3667 | 0.3167 | 0.3333 | 0.75 | 16.08 |
| original | math | 120 | 0.35 | 1 | 0.1333 |  |  |  | 307.9 |
| original | shifted | 60 | 0.8 | 1 | 0.01667 | 0.8167 | 0.9 | 0.9667 | 4.25 |
| offpolicy_s6304 | familiar | 60 | 0.35 | 1 | 0.2833 | 0.35 | 0.35 | 0.9667 | 16.15 |
| offpolicy_s6304 | math | 120 | 0.2917 | 1 | 0.1167 |  |  |  | 302.5 |
| offpolicy_s6304 | shifted | 60 | 0.7 | 1 | 0.05 | 0.7 | 0.8 | 0.9667 | 5.55 |
| offpolicy_s6305 | familiar | 60 | 0.3667 | 1 | 0.1167 | 0.3667 | 0.3667 | 0.9833 | 12.85 |
| offpolicy_s6305 | math | 120 | 0.3 | 1 | 0.1333 |  |  |  | 298.1 |
| offpolicy_s6305 | shifted | 60 | 0.7833 | 1 | 0.03333 | 0.7833 | 0.8833 | 1 | 4.55 |
| onpolicy_s6304 | familiar | 60 | 0.35 | 1 | 0.2333 | 0.35 | 0.3667 | 0.9167 | 13.93 |
| onpolicy_s6304 | math | 120 | 0.2583 | 1 | 0.1667 |  |  |  | 302.6 |
| onpolicy_s6304 | shifted | 60 | 0.7833 | 1 | 0.03333 | 0.7833 | 0.8833 | 0.9833 | 4.433 |
| onpolicy_s6305 | familiar | 60 | 0.3667 | 1 | 0.2167 | 0.3667 | 0.3667 | 1 | 14.22 |
| onpolicy_s6305 | math | 120 | 0.2917 | 1 | 0.2083 |  |  |  | 309.4 |
| onpolicy_s6305 | shifted | 60 | 0.7833 | 1 | 0.01667 | 0.7833 | 0.8833 | 0.9833 | 4.15 |
