# gridbench

**A reasoning benchmark for LLMs that can't be gamed by memory, graded without a judge model, and runnable against any OpenAI-compatible endpoint, local or cloud.**

gridbench gives a model logic-grid puzzles ("zebra puzzles": five people, five houses, who owns the fish?) at increasing size and difficulty, and checks the answer cell by cell against the one correct solution. Every puzzle is generated from a seed and verified by a solver to have exactly one solution, so:

- **There is no judge model and no rubric.** An answer is right or it isn't.
- **New puzzles cost nothing.** Change the seed and you have a fresh set no model can have seen in training.
- **Difficulty is measured, not guessed.** Each puzzle's difficulty is the amount of what-if reasoning a solve needs (see *Chain sum* below).

It's a single Python file with no dependencies beyond the standard library.

![Reasoning Index v1](docs/reasoning-index.png)

## Results

The Reasoning Index v1 over 16 puzzles (frontier, T5 and T6), **with every model held to the same 64K output-token limit per puzzle**, the limit Google sets for its Gemini models (`index --cap 65536`). Full table, settings and per-puzzle notes in [RESULTS.md](RESULTS.md).

| Model | Where it ran | Index at 64K | Solved at 64K | Index, full budget | Solved, full budget |
|---|---|---|---|---|---|
| Claude Opus 5.5 | cloud (OpenRouter) | **418.8** | 15/16 | 454.8 (128K) | 16/16 |
| Mistral 5 Nano, Maya-L (MXFP4, lossless) | local, 4× RTX 3090/3090 Ti | **360.7** | 15/16 | 403.6 (192K) | 16/16 |
| DeepSeek V4.1 Flash 1214, EXL3 2.9 bpw | local, 4× RTX 3090/3090 Ti | **344.1** | 15/16 | 363.6 (192K) | 15/16 |
| Mistral 5 Flash | cloud (OpenRouter) | **325.5** | 13/16 | 389.1 (192K) | 15/16 |
| Gemini 4 Neon | cloud (OpenRouter) | **278.0** | 13/16 | 278.0 (64K) | 13/16 |
| Mistral 5 Nano | cloud (OpenRouter) | **271.0** | 13/16 | 335.1 (192K) | 15/16 |
| Gemini 4 Hydrogen | cloud (OpenRouter) | **205.8** | 12/16 | 205.8 (64K) | 12/16 |
| Gemini 3.8 Flash | cloud (OpenRouter) | **204.7** | 8/16 | 204.7 (64K) | 8/16 |
| Qwen3.8-Flash-Next | local, 4× RTX 3090/3090 Ti | **204.6** | 11/16 | 289.7 (192K) | 13/16 |
| GPT-6 Luna | cloud (OpenRouter) | **167.5** | 9/16 | 167.5 (192K) | 9/16 |
| Muse Glimmer 1.5 30B, Q8_0 | local, 4× RTX 3090/3090 Ti | **166.4** | 11/16 | 229.0 (192K) | 13/16 |
| Qwen4-35B-A3B Ultra | local, 1× RTX 5090 | **122.2** | 6/16 | 191.4 (192K) | 10/16 |

The charts show each model once, so Mistral 5 Nano appears there with its local run only. Its API run scored lower and is in the table above; the two are compared [below](#the-same-model-local-and-in-the-cloud).

Read the caveats in [RESULTS.md](RESULTS.md) before quoting these: one seed per tier, and the 64K scores are estimated from replies made with the full budget.

### Thinking budget matters, most of all for small models

With their full budgets, the top three gain only 6 to 12%: DeepSeek solved all 15 of its puzzles within 64K. The smaller local models at the bottom of the table gain 38 to 57% over their 64K score. They can solve the hard puzzles, they just need room to think: Qwen3.8-Flash-Next moves past Gemini 4 Neon, Muse Glimmer 1.5 past both Gemini 4 Hydrogen and Gemini 3.8 Flash, and Qwen4 past GPT-6 Luna. Through the API, where 192K was also allowed, Mistral 5 Flash gains 20% and Mistral 5 Nano 24%.

![What a bigger budget adds](docs/budget.png)

### The same model, local and in the cloud

Mistral 5 Nano ran both ways. On four RTX 3090/3090 Ti cards (Project Maya, the lossless MXFP4 Maya-L weights) it solved all 16 puzzles, 403.6 on its full budget, second only to Claude Opus 5.5. Through the API it scored 335.1, declining T6-1, which the local run solved in 66K tokens. With one attempt per puzzle and sampling at temperature 1.0, a single puzzle going either way is worth about 40 points, and T6-1 alone is 43 of the 68.5 points between them: more seeds are needed to say whether the two really differ.

Its first local run scored only 234.6. Maya caps a model's thinking at 32,768 tokens by default, and all six wrong answers stopped at about 33,000 tokens. Raising the budget to 192K (`"thinking_budget": 196608` in the model's Maya config) fixed it. Check for caps like this before comparing a local model with anything. A third local run, with the model's refusals switched off, also solved all 16 but used more tokens: see [RESULTS.md](RESULTS.md#mistral-5-nano-three-local-runs).

## The puzzles

| Set | Puzzles | Grid (houses × categories) | What makes it hard |
|---|---|---|---|
| `frontier.json` | T1 to T4, 8 puzzles | 6×6 and 7×7 | rising solver difficulty |
| `frontier5.json` | T5, T5W, 4 puzzles | 7×7 and 7×8 | long what-if chains |
| `frontier6.json` | T6, T6W, 4 puzzles | 7×7 and 7×8 | longer, nested what-if chains (chain sum 350+) |
| `puzzles.json` | starter ladder | 3×3 up to 7×7 | for quick tests and small models |

The model gets the clues and must return the full grid as JSON. Grading is per cell, plus two derived measures:

- **Solved:** every cell right.
- **Progress:** for a wrong grid, how many clues it satisfies beyond what a random grid would, scaled to 0-1: `(clues satisfied - random median) / (clues - random median)`. A grid that only gets lucky cells scores about 0.

### Chain sum: measuring difficulty

The solver's trial-and-error count turned out to be a poor measure of how hard a puzzle is *for a model*. gridbench instead measures, for every wrong hypothesis a solver has to rule out ("suppose the teacher is in house 3..."), how many rounds of deduction it takes to reach the contradiction. The **chain sum** adds those up over all the hypotheses a solve needs.

Across 16 puzzles, the chain sum's rank correlation with the reasoning tokens a strong model actually spent was 0.86, against 0.47 for the solver's count. `analyse` prints these measures for any set, and `generate --select chains` builds sets that require long nested chains.

## The Reasoning Index

One open-ended number per model, summed over the 16 puzzles of the suite:

- **Each puzzle is worth its chain sum ÷ 10.** A T1 is worth about 4-7 points, a T6 about 36-43, so the hard tiers decide the ranking.
- **A solve earns its worth × an efficiency factor:** `(reference tokens / tokens used) ^ 0.25`, where the reference is 150 tokens per unit of chain sum. Twice as many tokens as the reference costs 16%; half as many earns 19% extra. It has no upper limit.
- **A wrong grid earns half its worth × progress.** Verifiable partial work counts for something.
- **No grid earns nothing**, however the model explains itself. "I couldn't solve this" and "the puzzle is broken" score the same as silence: the test was not passed.

The index has no ceiling: a harder tier added later adds more points to win, so scores don't bunch up at 100.

How each unsolved puzzle ended is reported beside the index, but never scored: **flagged** (a wrong grid the model said it couldn't verify), **declined** (no grid, said it couldn't solve it), **disputed** (no grid, claimed the clues contradict each other; they never do), **unflagged** (a wrong grid presented as the answer) and **silent** (no grid, usually out of tokens).

## Running it

Needs Python 3.9+. Nothing to install.

```bash
# a local model behind any OpenAI-compatible server (llama.cpp, vLLM, Ollama, LM Studio, Strata, ...)
python3 gridbench.py --puzzles frontier.json run --name my-model \
    --base-url http://localhost:8080/v1 --model my-model --max-tokens 196608
python3 gridbench.py --puzzles frontier5.json run --name my-model \
    --base-url http://localhost:8080/v1 --model my-model --max-tokens 196608
python3 gridbench.py --puzzles frontier6.json run --name my-model \
    --base-url http://localhost:8080/v1 --model my-model --max-tokens 196608

python3 gridbench.py index --cap 65536   # the Reasoning Index on the published 64K basis
python3 gridbench.py index               # with each run's full budget
```

Use the **same run name** for all three sets so the index adds them up. If you used different names, merge them: `index --combine my-model=name1,name2,name3`.

Cloud models: `./cloudbench.sh <provider/model>` runs the whole suite through [OpenRouter](https://openrouter.ai) (key in `$OPENROUTER_KEY` or `~/.openrouter_key`). Run `./cloudbench.sh <provider/model> smoke` first: one easy puzzle, a few cents, checks the settings.

For a fair comparison with the published results:

- **Give the model 192K output tokens** (`--max-tokens 196608`), or say what you used. The headline index scores at 64K either way, but the full-budget score shows what the model can do with room to think, and the hardest puzzles take 100K+ tokens for most models.
- **Leave temperature at the model's default** (gridbench doesn't send one unless you ask).
- **Run local models one puzzle at a time** (the default `--parallel 1`), so speeds are comparable.
- **Make sure the server doesn't cut thinking short.** Some servers reserve room for the answer or cap reasoning separately (Project Maya caps thinking at 32,768 tokens by default); turn that off, or the model gets less budget than the run says. A run whose wrong answers all stop at the same token count has hit a cap.

### Other commands

| Command | What it does |
|---|---|
| `generate` | build a puzzle set from a seed (`--select chains` for chain-based hard sets) |
| `run` | run a model against a set (resumable: rerun to continue; `--force` to redo) |
| `report` | per-set table of every run: cells, solves, progress, tokens, time |
| `index` | the Reasoning Index across the suite; `--cap N` rescores as if every model's output limit were N tokens (the published headline uses `--cap 65536`) |
| `analyse` | each puzzle's chain measures, beside the tokens each run spent |
| `export` / `grade` | write prompts to text files for a chat app, then grade pasted answers |

Results go to `results-<set>/<run name>/`, one JSON file per puzzle with the model's full reasoning and answer, so every score can be checked by hand.

### Fresh puzzles

The published sets have fixed seeds so results are comparable. To check a model on puzzles it can't have seen, generate a new set with the same settings and a new seed, for example:

```bash
python3 gridbench.py --puzzles my-t6.json generate --seed 7777 --levels 7x7,7x8 --select chains \
    --min-chain-sum 350 --min-longest 12 --min-depth 2 --labels T6,T6W --jobs 8
```

Chain-based generation is CPU-heavy: it can take a while to find puzzles that hard.

## Contributing results

Open an issue or pull request with your `results-*/<run name>/` folders and a line on the setup (model, quant, server, hardware, token limit). Because every reply is saved in full, anyone can check a submitted score.

## License

MIT. See [LICENSE](LICENSE).
