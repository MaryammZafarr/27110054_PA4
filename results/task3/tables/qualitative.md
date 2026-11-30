### Matched-prompt continuations (fixed rule: first maths, familiar and shifted test prompt; gamma 4, rep 0; 64-token cap, so maths outputs are not complete solutions)

| prompt_id | condition | output_tokens | accepted/examined | text |
|---|---|---|---|---|
| GSM8K-0000 | target-only (seed of rep 0) | 64 |  | Let's calculate how many eggs Janet has available after feeding her ducks and baking muffins.\n\nJanet's ducks lay 16 eggs per day.\n\nShe consumes 3 eggs per morning for breakfast.\n\nSo, the number of eggs consumed per day is 3.\n\nThe remaining eggs available for baking muffins and selling at |
| GSM8K-0000 | speculative, draft=original, gamma=4 | 64 | 0.8036 | To determine how much Janet makes every day at the farmers' market, we'll start by calculating the number of eggs she does not eat or bake and then figure out how much she sells the rest for.\n\nJanet's ducks lay 16 eggs per day.\n\nFirst, she eats eggs for breakfast:\nShe eats  |
| GSM8K-0000 | speculative, draft=offpolicy_s6304, gamma=4 | 64 | 0.7719 | For the past four days, Janet gave away 33 eggs because 3 per day for breakfast = 3 x 4 = 12 eggs. The total eggs she sells at the market are twelve because 16 - 3 - 4 = 9 eggs. The total sales amount to $1 |
| GSM8K-0000 | speculative, draft=offpolicy_s6305, gamma=4 | 64 | 0.9057 | To determine how much Janet makes every day at the farmers' market, we'll follow these steps:\n\n1. **Calculate the total number of eggs laid per day:**\n   \[\n   \text{Total eggs per day} = 16\n   \]\n\n2. **Determine the number of eggs Janet |
| GSM8K-0000 | speculative, draft=onpolicy_s6304, gamma=4 | 64 | 0.9245 | To determine how much Janet makes every day at the farmers' market, we'll break down the problem into steps.\n\n1. First, we calculate the number of eggs laid per day.\n   Janet's ducks lay 16 eggs per day.\n\n2. Next, we subtract the number of eggs Janet eats for breakfast.\n |
| GSM8K-0000 | speculative, draft=onpolicy_s6305, gamma=4 | 64 | 0.7895 | First, let's calculate how many eggs Janet doesn't eat for breakfast each day. She eats three for breakfast every morning.\n\nSo she eats 3 eggs for breakfast.\n\nNext, we calculate how many eggs are left after breakfast by subtracting the eggs eaten for breakfast from the total number of eggs laid  |
| SHORT-familiar-0000 | target-only (seed of rep 0) | 2 |  | May</im_end/> |
| SHORT-familiar-0000 | speculative, draft=original, gamma=4 | 2 | 1 | May</im_end/> |
| SHORT-familiar-0000 | speculative, draft=offpolicy_s6304, gamma=4 | 2 | 1 | May</im_end/> |
| SHORT-familiar-0000 | speculative, draft=offpolicy_s6305, gamma=4 | 2 | 1 | May</im_end/> |
| SHORT-familiar-0000 | speculative, draft=onpolicy_s6304, gamma=4 | 2 | 1 | May</im_end/> |
| SHORT-familiar-0000 | speculative, draft=onpolicy_s6305, gamma=4 | 2 | 1 | May</im_end/> |
| SHORT-shifted-0000 | target-only (seed of rep 0) | 2 |  | October</im_end/> |
| SHORT-shifted-0000 | speculative, draft=original, gamma=4 | 2 | 1 | October</im_end/> |
| SHORT-shifted-0000 | speculative, draft=offpolicy_s6304, gamma=4 | 2 | 1 | October</im_end/> |
| SHORT-shifted-0000 | speculative, draft=offpolicy_s6305, gamma=4 | 2 | 1 | October</im_end/> |
| SHORT-shifted-0000 | speculative, draft=onpolicy_s6304, gamma=4 | 2 | 1 | October</im_end/> |
| SHORT-shifted-0000 | speculative, draft=onpolicy_s6305, gamma=4 | 2 | 1 | October</im_end/> |
