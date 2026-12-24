# Results: Reasoning Index v1

December 2026. The headline index holds every model to the same 64K output-token limit per puzzle (`index --cap 65536`); the full-budget index gives each model the limit it actually ran with. 16 puzzles: `frontier.json` (seed 4242), `frontier5.json` (seed 5050) and `frontier6.json` (seed 6060). gridbench 1.4 (1.4.1 is faster and scores the same).

| Model | Where it ran | Full budget | Index, full budget | Solved | frontier | T5 | T6 | Efficiency | **Index at 64K** |
|---|---|---|---|---|---|---|---|---|---|
| Claude Opus 5.5 | OpenRouter, effort xhigh | 128K | 454.8 | 16/16 | 155.1 | 114.1 | 185.6 | ×1.20 | **418.8** |
| Mistral 5 Nano | local: Maya-L (MXFP4, lossless), Project Maya 1.2.35, 4 GPUs, thinking budget raised to 192K | 192K | 403.6 | 16/16 | 146.9 | 89.5 | 167.3 | ×1.07 | **360.7** |
| DeepSeek V4.1 Flash 1214 | local: EXL3 2.9 bpw, Project Maya, tensor parallel on 4 GPUs | 192K | 363.6 | 15/16 | 134.8 | 86.6 | 142.1 | ×1.03 | **344.1** |
| Mistral 5 Flash | OpenRouter, effort xhigh | 192K | 389.1 | 15/16 | 124.0 | 96.9 | 168.3 | ×1.12 | **325.5** |
| Gemini 4 Neon | OpenRouter, effort xhigh | 64K (Google's per-response limit) | 278.0 | 13/16 | 102.7 | 93.7 | 81.6 | ×1.01 | **278.0** |
| Mistral 5 Nano | OpenRouter, effort xhigh | 192K | 335.1 | 15/16 | 131.8 | 84.8 | 118.5 | ×1.05 | **271.0** |
| Gemini 4 Hydrogen | OpenRouter, effort xhigh | 64K (Google's per-response limit) | 205.8 | 12/16 | 93.9 | 76.2 | 35.7 | ×0.95 | **205.8** |
| Gemini 3.8 Flash | OpenRouter, effort xhigh | 64K (Google's per-response limit) | 204.7 | 8/16 | 89.0 | 55.2 | 60.6 | ×0.94 | **204.7** |
| Qwen3.8-Flash-Next | local: 4-bit GGUF, Strata | 192K | 289.7 | 13/16 | 108.6 | 87.3 | 93.8 | ×0.92 | **204.6** |
| GPT-6 Luna | OpenRouter, effort xhigh | 192K | 167.5 | 9/16 | 120.7 | 46.8 | 0.0 | ×0.92 | **167.5** |
| Muse Glimmer 1.5 30B | local: Q8_0, llama.cpp | 192K | 229.0 | 13/16 | 93.3 | 73.1 | 62.6 | ×0.86 | **166.4** |
| Qwen4-35B-A3B Ultra | local: Strata Ultra quant, 1× RTX 5090 | 192K | 191.4 | 10/16 | 78.0 | 41.0 | 72.5 | ×0.85 | **122.2** |

Local hardware: AMD EPYC 7532 with 256 GB DDR4, 2× RTX 3090 Ti + 2× RTX 3090 (Ubuntu); Qwen4 on a separate Windows PC with one RTX 5090.

**Index at 64K** (the headline score) rescores the same replies as if every model had Gemini's 64K output limit: any reply longer than 64K tokens counts as unanswered (`index --cap 65536`). It is an estimate: a model that knew its limit might have answered sooner, or guessed.

**Efficiency** is the median, over solved puzzles, of `(reference tokens / tokens used) ^ 0.25`. Above ×1.00 means fewer tokens than the reference of 150 per unit of chain sum.

`python3 gridbench.py index` also shows how each model's unsolved puzzles ended (flagged, declined, disputed, unflagged or silent; see the README). That is reported, not scored.

## Caveats

- **One seed per tier.** Each model had one attempt at each of 16 puzzles. A single puzzle can move the index by 40 points, so close pairs (Hydrogen and Flash, for example) aren't really separated. Runs on more seeds would add error bars.
- **Output limits differ.** The local models had 192K output tokens per puzzle. The cloud models ran at their providers' limits: the three Gemini models at 64K (Google's standard per-response limit; longer output needs Google's separate long-decode mode, which OpenRouter's chat API doesn't offer), Claude Opus 5.5 at 128K, and Mistral 5 Flash and GPT-6 Luna were given 192K. Most Gemini failures were out-of-budget, so with a larger limit they would likely score higher. This measures each model as it can actually be used; the 64K column puts everyone on equal terms.
- **Most of the cloud models are not their lab's biggest.** Gemini 3.8 Flash, Gemini 4 Hydrogen and GPT-6 Luna are the fast, cheaper tiers of their families, and Gemini 4 Neon is Google's newest mid-to-upper tier. The largest models (Claude Fable, Gemini 4 Carbon and Argon, GPT-6 Sol and Astra) were not tested.
- **Reasoning effort:** cloud models ran at `xhigh` where offered. Local models ran with their servers' default settings.
- **Quantised local models.** DeepSeek ran at 2.9 bits per weight; full-precision weights may score higher.
- **Training data.** The puzzle sets are generated, not collected, but they are now public. To rule out memorisation, generate a fresh set with a new seed (see the README).

## Notes per model

- **Claude Opus 5.5** solved everything, with the best efficiency and the highest index on either budget. T6W-1 took it 95K tokens, so it loses that one at 64K.
- **DeepSeek V4.1 Flash 1214** missed one puzzle, with a wrong grid. It runs at 2.9 bits per weight on four used consumer GPUs plus system RAM, and all 15 of its solves came within 64K tokens.
- **Qwen3.8-Flash-Next** handed in three wrong grids rather than running out of budget.
- **Muse Glimmer 1.5 30B** failed T4-1, T6-1 and T6W-2 by running out of budget; it solved T6W-1 in 144K tokens.
- **Mistral 5 Nano (local)** is the result of the test: a 95B model with 7B parameters active per token, running entirely in the VRAM of four consumer cards at 130 to 160 tokens a second, solved all 16 puzzles, including T6-1 in 66K tokens. The only other model to solve everything was Claude Opus 5.5. At 64K it loses only T6-1, which took 210 tokens more than the limit.
- **Mistral 5 Nano (API)** solved 15: it declined T6-1 after 191K tokens. The same weights scored 68.5 points higher locally, and T6-1 alone is 43 of those. The settings differ too: the API run asked for effort `xhigh`, the local one ran at `high` (Maya also offers `max`, not tested), and the provider's serving setup is unknown. With one attempt per puzzle at temperature 1.0, treat the two as one model's range until more seeds are run.
- **Mistral 5 Flash** came third on full budgets (389.1, ahead of DeepSeek) and fourth at 64K, for about 10 US cents for the whole suite at its December 2026 price ($0.24 per million output tokens). It solved T6-1, the puzzle with the highest chain sum, in 19K tokens, far fewer than any other model, and T6W-1 in 84K. At 64K it loses T6W-1 and one frontier solve that took longer than 64K. It was released on 17 December 2026, before these puzzles were published. **T6-1 was rerun once:** the first reply ended with finish reason `error` after 17K tokens and no content at all (the provider's stream broke off), so it was a failed request, not an answer. Without T6-1's points it would still score 330.9.
- **Gemini 4 Neon** was one of the most token-thrifty models in the test: everything it solved took 11K to 61K tokens, including T6-1, the puzzle with the highest chain sum (431), with 4K to spare. Its three misses (T4-1, T6W-1, T6W-2) all ran into the 64K limit, so they score nothing, while Qwen3.8-Flash-Next's misses were wrong grids that still earn partial credit. That is why, on full budgets, Neon sits just below it with the same 13 solves. At 64K, the headline score, Neon is well ahead: 278.0 against 204.6.
- **Gemini 4 Hydrogen and Gemini 3.8 Flash**: nearly all failures hit the 64K limit. Hydrogen's were all silent; Flash handed in wrong grids, which earn partial credit, so the two end up level despite Hydrogen's 4 extra solves.
- **Qwen4-35B-A3B Ultra** (3B active parameters, about 300 tokens a second on one card) failed in two ways: quick, confident answers with a slip (T1-1, T4-2), or running out of budget (T4-1, T5W-2, T6-1, T6W-1). It never handed in a wrong grid after long thinking.
- **GPT-6 Luna** scored 0 on T6: on several hard puzzles it declined, or claimed the clues were contradictory (they are not), instead of answering. Its 192K budget earned it nothing extra: two of its failed attempts went past 64K tokens, but every solve came within 64K, and none of its failures came from running out of room.

## Mistral 5 Nano: three local runs

The same lossless weights on the same four cards, with one setting changed each time. Only the first is in the main table and the charts.

| Run | Results folder | Index, full budget | Solved | Index at 64K | Solved at 64K | Tokens, all 16 |
|---|---|---|---|---|---|---|
| Thinking budget 192K | `mistral-5-nano-local` | 403.6 | 16/16 | 360.7 | 15/16 | 402K |
| Thinking budget 192K, refusals switched off | `mistral-5-nano-local-refusals-off` | 364.6 | 16/16 | 228.6 | 12/16 | 671K |
| Project Maya's default thinking cap (32K) | `mistral-5-nano-local-maya-32k-default` | 234.6 | 10/16 | 234.6 | 10/16 | 344K |

- **Check your server's defaults.** Project Maya caps thinking at 32,768 tokens unless the model's config sets `thinking_budget`. All six wrong answers stopped between 33,132 and 33,169 tokens. With the budget raised, all six were solved.
- **Switching off refusals kept the accuracy.** Project Maya can suppress the model's internal "refuse" direction while it runs (refusal ablation). With that on, Nano still solved all 16, but used 67% more tokens, so four solves fall outside 64K. Don't read too much into the extra tokens: the unmodified model used 650K through the API, so this model varies a lot from run to run. More seeds would show how much is really due to the ablation.

## The puzzle that separates the top models

**T4-1** is labelled T4 because the frontier set was graded by the solver's guess count, but by chain sum (302, with nested 12-round chains) it is close to T6 grade. It stopped Gemini 4 Neon, Gemini 4 Hydrogen, Muse Glimmer 1.5 and Qwen4, while Claude Opus 5.5 (26K tokens), DeepSeek V4.1 Flash and Mistral 5 Nano (34K tokens locally, 70K through the API) solved it. It is worth about 30 points, the most in its set.

**T2-1** has a similar structure (chain sum 260, nested, 14-round longest chain), yet every strong model solves it quickly. The chain sum captures most of what makes a puzzle hard, not all of it.

Every reply is in `results-frontier/`, `results-frontier5/` and `results-frontier6/`, one JSON file per puzzle with the full reasoning.

Rebuild this table with `python3 gridbench.py index`.
