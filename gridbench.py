#!/usr/bin/env python3
"""
gridbench: one standardised reasoning test for LLMs.

Logic-grid ("zebra") puzzles at increasing sizes. Every puzzle is generated
from a fixed seed, checked by a solver to have exactly one solution, and
graded cell by cell, so models get partial credit and stronger models simply
climb further up the size ladder before they fall off.

Works with any OpenAI-compatible chat endpoint: Strata, llama-server, Ollama,
vLLM, OpenAI, OpenRouter, and the OpenAI-compatible endpoints of other cloud
providers. No packages needed beyond the Python standard library.

Commands
  generate   build a puzzle set                       (puzzles.json)
  run        run one model against the set via its API
  export     write each prompt to a text file, for pasting into a chat app
  grade      grade answers pasted back from a chat app
  report     compare every run so far                  (results/summary.csv)
  index      the Reasoning Index: one open-ended number over frontier, T5 and T6
  analyse    how much what-if reasoning each puzzle needs (hypotheses, chain sum),
             beside the tokens runs spent on it

Harder sets: `generate --select chains` keeps only puzzles whose solve needs long
nested what-if chains; the chain sum tracks how many tokens a model spends far better
than the solver's trial-and-error count does.

Quick start
  python gridbench.py --puzzles frontier.json run --name my-model \\
      --base-url http://localhost:8080/v1 --model my-model --max-tokens 196608
  python gridbench.py index
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "1.4"

# --------------------------------------------------------------------------
# Puzzle vocabulary
# --------------------------------------------------------------------------
# Each category: (values, how a person holding that value is described)
CATEGORIES = {
    "Name":   (["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace"], "{v}"),
    "Colour": (["red", "green", "blue", "yellow", "white", "purple", "orange"], "the person in the {v} house"),
    "Pet":    (["dog", "cat", "parrot", "rabbit", "horse", "fish", "snake"], "the {v} owner"),
    "Drink":  (["tea", "coffee", "milk", "water", "juice", "cocoa", "lemonade"], "the {v} drinker"),
    "Job":    (["teacher", "doctor", "pilot", "chef", "lawyer", "artist", "farmer"], "the {v}"),
    "Car":    (["Toyota", "Ford", "Honda", "Tesla", "Volvo", "Mazda", "Subaru"], "the {v} driver"),
    "Hobby":  (["chess", "painting", "cycling", "gardening", "fishing", "hiking", "knitting"], "the person who enjoys {v}"),
    "Food":   (["pizza", "sushi", "pasta", "curry", "tacos", "salad", "soup"], "the person who eats {v}"),
}

# Default ladder: (houses, categories). Two puzzles per level.
DEFAULT_LEVELS = [(3, 3), (4, 4), (5, 5), (6, 6), (7, 7)]

# Relative frequency of clue types. Direct position clues are kept rare,
# because they make puzzles easy.
CLUE_WEIGHTS = {
    "same": 0.24, "notsame": 0.10, "leftimm": 0.16, "left": 0.16,
    "next": 0.16, "pos": 0.08, "notpos": 0.10,
}

REL = {
    "same":    lambda x, y: x == y,
    "notsame": lambda x, y: x != y,
    "leftimm": lambda x, y: x + 1 == y,
    "left":    lambda x, y: x < y,
    "next":    lambda x, y: abs(x - y) == 1,
}


# --------------------------------------------------------------------------
# Solver: counts solutions (up to a limit) with constraint propagation
# --------------------------------------------------------------------------
def count_solutions(n, m, clues, limit=2, stats=None):
    """Return the number of solutions, stopping once `limit` are found.
    Variables are (category, value) pairs; each has a bitmask of possible houses.
    If `stats` is a dict, stats["branches"] counts the trial-and-error steps the
    solver needed: 0 means pure deduction was enough, more means harder."""
    nv = n * m
    full = (1 << n) - 1
    dom = [full] * nv
    cons = []
    for c in clues:
        i = c["a"][0] * n + c["a"][1]
        if c["type"] == "pos":
            dom[i] &= 1 << c["k"]
        elif c["type"] == "notpos":
            dom[i] &= ~(1 << c["k"]) & full
        else:
            j = c["b"][0] * n + c["b"][1]
            f = REL[c["type"]]
            fwd = [sum(1 << y for y in range(n) if f(x, y)) for x in range(n)]
            bwd = [sum(1 << x for x in range(n) if f(x, y)) for y in range(n)]
            cons.append((i, j, fwd, bwd))

    def expand(mask, table):
        out = 0
        while mask:
            lb = mask & -mask
            out |= table[lb.bit_length() - 1]
            mask ^= lb
        return out

    def propagate(d):
        changed = True
        while changed:
            changed = False
            for i, j, fwd, bwd in cons:
                di, dj = d[i], d[j]
                nj = dj & expand(di, fwd)
                ni = di & expand(nj, bwd)
                if ni == 0 or nj == 0:
                    return False
                if ni != di or nj != dj:
                    d[i], d[j] = ni, nj
                    changed = True
            for a in range(m):
                base = a * n
                for v in range(n):                      # naked singles
                    dv = d[base + v]
                    if dv & (dv - 1) == 0:
                        for w in range(n):
                            if w != v and d[base + w] & dv:
                                d[base + w] &= ~dv
                                if d[base + w] == 0:
                                    return False
                                changed = True
                for h in range(n):                      # hidden singles
                    bit = 1 << h
                    holders = [v for v in range(n) if d[base + v] & bit]
                    if not holders:
                        return False
                    if len(holders) == 1 and d[base + holders[0]] != bit:
                        d[base + holders[0]] = bit
                        changed = True
        return True

    count = 0

    def search(d):
        nonlocal count
        if not propagate(d):
            return
        best, best_size = -1, 99
        for idx in range(nv):
            size = bin(d[idx]).count("1")
            if 1 < size < best_size:
                best, best_size = idx, size
        if best < 0:
            count += 1
            return
        if stats is not None:
            stats["branches"] = stats.get("branches", 0) + 1
        x = d[best]
        while x:
            lb = x & -x
            x ^= lb
            nd = d[:]
            nd[best] = lb
            search(nd)
            if count >= limit:
                return

    if any(v == 0 for v in dom):
        return 0
    search(dom[:])
    return count


# --------------------------------------------------------------------------
# Chain analysis: how much "what if" reasoning a puzzle needs
# --------------------------------------------------------------------------
class _Timeout(Exception):
    pass


class ChainSolver:
    """Solves a puzzle the way a careful person would: pure deduction first, and a
    hypothesis ("suppose X is in house h") only when deduction is stuck, followed until
    it contradicts itself. Measures, over the whole solve:
      hyps     how many hypotheses are needed
      depth    1 = each hypothesis is refuted by deduction alone; 2 = some need a
               hypothesis inside the hypothesis; 3 = a third level
      longest  the most rounds of deduction any one hypothesis takes to fall
      chain    the total of those rounds over all hypotheses (chain sum): the best
               single predictor of how many tokens a model spends (gridbench 1.1 notes)"""

    def __init__(self, n, m, clues, deadline=None):
        self.n, self.m, self.deadline = n, m, deadline
        full = (1 << n) - 1
        self.dom0 = [full] * (n * m)
        self.cons = []
        for c in clues:
            i = c["a"][0] * n + c["a"][1]
            if c["type"] == "pos":
                self.dom0[i] &= 1 << c["k"]
            elif c["type"] == "notpos":
                self.dom0[i] &= ~(1 << c["k"]) & full
            else:
                j = c["b"][0] * n + c["b"][1]
                f = REL[c["type"]]
                fwd = [sum(1 << y for y in range(n) if f(x, y)) for x in range(n)]
                bwd = [sum(1 << x for x in range(n) if f(x, y)) for y in range(n)]
                self.cons.append((i, j, fwd, bwd))

    @staticmethod
    def _ex(mask, t):
        o = 0
        while mask:
            lb = mask & -mask
            o |= t[lb.bit_length() - 1]
            mask ^= lb
        return o

    def prop(self, d):
        """deduction to a fixpoint: (consistent, rounds of deduction)"""
        n, m = self.n, self.m
        rounds, changed = 0, True
        while changed:
            changed = False
            rounds += 1
            for i, j, fwd, bwd in self.cons:
                di, dj = d[i], d[j]
                nj = dj & self._ex(di, fwd)
                ni = di & self._ex(nj, bwd)
                if not ni or not nj:
                    return False, rounds
                if ni != di or nj != dj:
                    d[i], d[j] = ni, nj
                    changed = True
            for a in range(m):
                b = a * n
                for v in range(n):
                    dv = d[b + v]
                    if dv & (dv - 1) == 0:
                        for w in range(n):
                            if w != v and d[b + w] & dv:
                                d[b + w] &= ~dv
                                if not d[b + w]:
                                    return False, rounds
                                changed = True
                for h in range(n):
                    bit = 1 << h
                    hold = [v for v in range(n) if d[b + v] & bit]
                    if not hold:
                        return False, rounds
                    if len(hold) == 1 and d[b + hold[0]] != bit:
                        d[b + hold[0]] = bit
                        changed = True
        return True, rounds

    @staticmethod
    def _solved(d):
        return all(x & (x - 1) == 0 for x in d)

    def _refute(self, d, depth, first=False):
        if self.deadline and time.time() > self.deadline:
            raise _Timeout
        out = []
        for i, x in enumerate(d):
            if x & (x - 1) == 0:
                continue
            y = x
            while y:
                lb = y & -y
                y ^= lb
                nd = d[:]
                nd[i] = lb
                ok, r = self.prop(nd)
                if not ok:
                    out.append((r, i, lb))
                    if first:
                        return out
                elif depth > 1 and self._dead(nd, depth - 1):
                    out.append((r, i, lb))
                    return out
        return out

    def _dead(self, d, depth):
        d = d[:]
        while True:
            ok, _ = self.prop(d)
            if not ok:
                return True
            if self._solved(d):
                return False
            r = self._refute(d, depth, first=True)
            if not r:
                return False
            _, i, lb = r[0]
            d[i] &= ~lb

    def analyse(self, max_depth=3):
        d = self.dom0[:]
        self.prop(d)
        rep = {"hyps": 0, "depth": 0, "longest": 0, "chain": 0}
        while not self._solved(d):
            for depth in range(1, max_depth + 1):
                r = self._refute(d, depth)
                if r:
                    break
            else:
                rep["depth"] = max_depth + 1          # deeper than we look
                return rep
            r_len, i, lb = min(r)                    # the shortest refutation available
            rep["hyps"] += 1
            rep["depth"] = max(rep["depth"], depth)
            rep["longest"] = max(rep["longest"], r_len)
            rep["chain"] += r_len
            d[i] &= ~lb
            self.prop(d)
        return rep


def chain_stats(n, m, clues, timeout=None, max_depth=3):
    """ChainSolver's measures for one puzzle, or None if it takes longer than timeout s."""
    try:
        return ChainSolver(n, m, clues, time.time() + timeout if timeout else None).analyse(max_depth)
    except _Timeout:
        return None


def puzzle_clue_data(p):
    """the structured clues of a puzzle: stored since gridbench 1.1, rebuilt from the seed before"""
    if p.get("clue_data"):
        return p["clue_data"]
    q = generate_puzzle(p["houses"], len(p["categories"]), p["seed"], relational=p.get("relational", False))
    if q["clues"] != p["clues"]:
        raise ValueError(f"{p['id']}: cannot rebuild its clues from seed {p['seed']}")
    return q["clue_data"]


# --------------------------------------------------------------------------
# Generator
# --------------------------------------------------------------------------
def make_clue(rng, sol, inv, n, m, relational=False):
    """Build one random clue that is true for the solution.
    sol[a][v] = house of value v in category a; inv[a][h] = value in house h.
    relational=True leaves out clues that name a house number."""
    types = [t for t in CLUE_WEIGHTS if not (relational and t in ("pos", "notpos"))]
    weights = [CLUE_WEIGHTS[t] for t in types]
    for _ in range(200):
        t = rng.choices(types, weights)[0]
        a, v = rng.randrange(m), rng.randrange(n)
        hx = sol[a][v]
        if t == "pos":
            return {"type": t, "a": [a, v], "k": hx}
        if t == "notpos":
            k = rng.choice([h for h in range(n) if h != hx])
            return {"type": t, "a": [a, v], "k": k}
        if t in ("same", "notsame"):
            if m < 2:
                continue
            b = rng.choice([c for c in range(m) if c != a])
            hy = hx if t == "same" else rng.choice([h for h in range(n) if h != hx])
        elif t == "leftimm":
            if hx + 1 >= n:
                continue
            b, hy = rng.randrange(m), hx + 1
        elif t == "left":
            if hx + 1 >= n:
                continue
            b, hy = rng.randrange(m), rng.randrange(hx + 1, n)
        else:  # next
            options = [h for h in (hx - 1, hx + 1) if 0 <= h < n]
            b, hy = rng.randrange(m), rng.choice(options)
        w = inv[b][hy]
        if [b, w] == [a, v]:
            continue
        return {"type": t, "a": [a, v], "b": [b, w]}
    raise RuntimeError("could not build a clue")


def describe(item, cats, vals):
    a, v = item
    template = CATEGORIES[cats[a]][1]
    return template.format(v=vals[a][v])


def clue_text(c, cats, vals):
    x = describe(c["a"], cats, vals)
    if c["type"] == "pos":
        s = f"{x} lives in house {c['k'] + 1}."
    elif c["type"] == "notpos":
        s = f"{x} does not live in house {c['k'] + 1}."
    else:
        y = describe(c["b"], cats, vals)
        s = {
            "same":    f"{x} and {y} are the same person.",
            "notsame": f"{x} and {y} are different people.",
            "leftimm": f"{x} lives directly to the left of {y}.",
            "left":    f"{x} lives somewhere to the left of {y}.",
            "next":    f"{x} and {y} live next to each other.",
        }[c["type"]]
    return s[0].upper() + s[1:]


def build_prompt(n, cats, vals, clues_text):
    lines = [
        f"This is a logic puzzle. There are {n} houses in a row, numbered 1 to {n} from left to right. "
        f"Each house is occupied by one person. Each person has exactly one value from each of the "
        f"following categories, and no two people share a value within a category:",
        "",
    ]
    for a, cat in enumerate(cats):
        lines.append(f"- {cat}: {', '.join(vals[a])}")
    lines += [
        "",
        '"Directly to the left of" means in the house numbered exactly one lower. '
        '"Somewhere to the left of" means in any lower-numbered house. '
        '"Next to each other" means in adjacent houses. "The same person" means one person '
        'holds both values; "different people" means they do not.',
        "",
        "Clues:",
    ]
    for i, t in enumerate(clues_text, 1):
        lines.append(f"{i}. {t}")
    example = {str(h): {cat: "..." for cat in cats} for h in range(1, n + 1)}
    lines += [
        "",
        "The clues have exactly one solution. Work it out, then give your final answer as a single "
        "JSON object inside a ```json code block, mapping each house number to that person's value "
        "in every category, in exactly this format:",
        "",
        "```json",
        json.dumps(example),
        "```",
    ]
    return "\n".join(lines)


def generate_puzzle(n, m, seed, relational=False):
    rng = random.Random(seed)
    cats = rng.sample(list(CATEGORIES), m)
    vals = [sorted(rng.sample(CATEGORIES[c][0], n), key=CATEGORIES[c][0].index) for c in cats]
    inv = []
    sol = []
    for a in range(m):
        perm = list(range(n))
        rng.shuffle(perm)                 # perm[h] = value index in house h
        inv.append(perm)
        s = [0] * n
        for h, v in enumerate(perm):
            s[v] = h
        sol.append(s)

    clues, seen = [], set()
    while True:
        c = make_clue(rng, sol, inv, n, m, relational)
        key = json.dumps(c, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        clues.append(c)
        if len(clues) >= n and count_solutions(n, m, clues) == 1:
            break

    # Remove clues that aren't needed, so the puzzle is as lean as possible.
    order = list(range(len(clues)))
    rng.shuffle(order)
    keep = set(range(len(clues)))
    for idx in order:
        trial = [clues[i] for i in sorted(keep - {idx})]
        if count_solutions(n, m, trial) == 1:
            keep.discard(idx)
    clues = [clues[i] for i in sorted(keep)]
    rng.shuffle(clues)
    stats = {}
    assert count_solutions(n, m, clues, stats=stats) == 1

    texts = [clue_text(c, cats, vals) for c in clues]
    answer = {str(h + 1): {cats[a]: vals[a][inv[a][h]] for a in range(m)} for h in range(n)}
    return {
        "houses": n, "categories": cats, "values": vals,
        "clues": texts, "prompt": build_prompt(n, cats, vals, texts),
        "answer": answer, "seed": seed, "difficulty": stats.get("branches", 0),
        "relational": relational, "clue_data": clues,
    }


def _seed(base, li, k, c):
    """candidate c of puzzle k in tier li. Candidates 0-99 keep gridbench 1.0's scheme, so existing
    sets regenerate identically; from 100 on, 1.0's seeds ran into the next puzzle's (k*100 + c), so
    puzzle k's candidate 100 was puzzle k+1's candidate 0 - later candidates get seeds of their own."""
    if c == 0:
        return base * 1000 + li * 10 + k
    if c < 100:
        return base * 1000000 + li * 10000 + k * 100 + c
    return (base * 1000 + li) * 10 ** 9 + k * 10 ** 6 + c


def _candidate(task):
    """one generated candidate, with its chain measures when selecting by chains (a worker)"""
    n, m, seed, relational, chains, timeout = task
    p = generate_puzzle(n, m, seed, relational=relational)
    if chains:
        p["chains"] = chain_stats(n, m, p["clue_data"], timeout=timeout)
    return p


def _chains_ok(p, args):
    c = p.get("chains")
    return (c is not None and c["chain"] >= args.min_chain_sum and c["longest"] >= args.min_longest
            and c["depth"] >= args.min_depth)


def cmd_generate(args):
    if args.tiers:
        tiers = parse_tiers(args.tiers)
    else:
        levels = parse_levels(args.levels) if args.levels else DEFAULT_LEVELS
        tiers = [(n, m, None, None) for n, m in levels]
    chains = args.select == "chains"
    names = args.labels.split(",") if args.labels else None
    if names and len(names) != len(tiers):
        sys.exit(f"--labels has {len(names)} names for {len(tiers)} tiers")
    puzzles, labels, taken = [], [], []
    pool = None
    try:
        for li, (n, m, dlo, dhi) in enumerate(tiers, 1):
            label = names[li - 1] if names else (f"{n}x{m}" if dlo is None and not chains else f"T{li}")
            labels.append(label)
            for k in range(args.per_level):
                t0 = time.time()
                p = None
                seeds = [_seed(args.seed, li, k, c) for c in range(args.max_tries)]
                tasks = ((n, m, sd, args.relational, chains, args.analyse_timeout) for sd in seeds)
                if chains and args.jobs > 1:          # a fresh pool per puzzle: the last one's queue dies with it
                    import multiprocessing as mp
                    pool = mp.Pool(args.jobs)
                    results = pool.imap(_candidate, tasks, chunksize=1)
                else:
                    results = map(_candidate, tasks)
                best, tried = None, 0
                for cand in results:
                    tried += 1
                    if cand["clues"] in taken:            # never the same puzzle twice in a set
                        continue
                    in_range = dlo is None or dlo <= cand["difficulty"] <= dhi
                    if chains:
                        c = cand.get("chains")
                        if c and (best is None or c["chain"] > best["chains"]["chain"]):
                            best = cand
                        if tried % 25 == 0:
                            b = best["chains"] if best else None
                            print(f"    {label}-{k + 1}: {tried} tried, best so far: "
                                  + (f"chain sum {b['chain']}, longest {b['longest']}, depth {b['depth']}" if b else "-"),
                                  flush=True)
                        if in_range and _chains_ok(cand, args):
                            p = cand
                            break
                    elif in_range:
                        p = cand
                        break
                if pool:
                    pool.terminate()
                    pool = None
                if p is None:
                    if chains:
                        b = best["chains"] if best else {}
                        sys.exit(f"no {n}x{m} puzzle with chain sum >= {args.min_chain_sum}, longest >= "
                                 f"{args.min_longest}, depth >= {args.min_depth} in {args.max_tries} tries "
                                 f"(best: chain sum {b.get('chain')}, longest {b.get('longest')}, depth {b.get('depth')})")
                    sys.exit(f"no {n}x{m} puzzle with difficulty {dlo}-{dhi} in {args.max_tries} tries")
                p["id"] = f"{label}-{k + 1}"
                p["level"] = li
                p["clue_baseline"] = clue_baseline(p)
                puzzles.append(p)
                taken.append(p["clues"])
                extra = ""
                if chains:
                    c = p["chains"]
                    extra = f", chain sum {c['chain']}, longest {c['longest']}, depth {c['depth']}, {tried} tried"
                print(f"  {p['id']}: {n}x{m}, {len(p['clues'])} clues, difficulty {p['difficulty']}{extra} "
                      f"({time.time() - t0:.1f}s)", flush=True)
    finally:
        if pool:
            pool.terminate()
    out = {"version": VERSION, "name": args.set_name, "seed": args.seed,
           "levels": [[n, m] for n, m, _, _ in tiers], "labels": labels, "puzzles": puzzles}
    Path(args.puzzles).write_text(json.dumps(out, indent=1))
    print(f"Wrote {len(puzzles)} puzzles to {args.puzzles}")


# --------------------------------------------------------------------------
# Reasoning Index: one open-ended number over a fixed suite of puzzle sets
# --------------------------------------------------------------------------
INDEX_VERSION = "1"
INDEX_SUITE = ["frontier.json", "frontier5.json", "frontier6.json"]
INDEX_TOKENS_PER_CHAIN = 150    # the efficiency reference: tokens a puzzle "should" take per unit of chain sum
INDEX_EFF_POWER = 0.25          # 2x fewer tokens than the reference: x1.19; 2x more: x0.84; 16x fewer: x2
INDEX_PARTIAL = 0.5             # an unsolved puzzle earns up to this share of its points, by its progress


def _chains_cached(data, path, jobs):
    """chain measures for every puzzle of a set: stored in the file, else worked out once and kept in
    <set>.chains.json beside it"""
    cache_f = Path(path).with_suffix(".chains.json")
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    out, todo = {}, []
    for p in data["puzzles"]:
        key = f"{p['id']}:{p['seed']}"
        if p.get("chains"):
            out[p["id"]] = p["chains"]
        elif key in cache:
            out[p["id"]] = cache[key]
        else:
            todo.append(p)
    if todo:
        print(f"  working out the chain measures of {len(todo)} puzzles in {path} (once) ...", flush=True)
        tasks = [(p, 3600) for p in todo]
        if jobs > 1 and len(todo) > 1:
            import multiprocessing as mp
            with mp.Pool(min(jobs, len(todo))) as pool:
                got = dict(pool.map(_analyse_one, tasks))
        else:
            got = dict(map(_analyse_one, tasks))
        for p in todo:
            out[p["id"]] = got[p["id"]]
            cache[f"{p['id']}:{p['seed']}"] = got[p["id"]]
        cache_f.write_text(json.dumps(cache, indent=1))
    return out


def index_points(chain, rec):
    """one puzzle's contribution to the index.
    worth   = chain sum / 10: harder puzzles are worth more (a T1 about 4-7, a T6 about 36-43)
    solved  = worth x efficiency, efficiency = (reference tokens / tokens used) ^ 0.25, no upper limit
    unsolved = worth x 0.5 x progress for a wrong grid (its verifiable work), 0 with no grid, however
               honest the reply - a failure costs only the points not won"""
    worth = chain["chain"] / 10
    if rec is None:
        return worth, 0.0, None
    if rec.get("solved"):
        toks = rec.get("completion_tokens")
        eff = (INDEX_TOKENS_PER_CHAIN * chain["chain"] / toks) ** INDEX_EFF_POWER if toks else 1.0
        return worth, worth * eff, eff
    return worth, worth * puzzle_points(rec), None      # a wrong grid: half its worth x progress; no grid: 0


def cmd_index(args):
    """Reasoning Index over the suite: the sum of every puzzle's points. Open-ended: harder sets add
    points to win, and a model more efficient than the reference earns more than a puzzle's worth."""
    sets = []
    for path in (args.suite.split(",") if args.suite else INDEX_SUITE):
        if not Path(path).exists():
            sys.exit(f"{path} not found (the index suite is {', '.join(INDEX_SUITE)}; --suite to change it)")
        data = load_puzzles(path)
        stem = Path(path).stem
        rdir = Path("results" if stem == "puzzles" else f"results-{stem}")
        sets.append((path, data, rdir, _chains_cached(data, path, args.jobs)))
    runs = set()
    for _, data, rdir, _ in sets:
        if rdir.exists():
            runs |= {d.name for d in rdir.iterdir() if d.is_dir()}
    if args.run:
        runs = set(args.run)
    # --combine NAME=runA,runB,...: one model's runs under different names in different sets
    groups = {r: [r] for r in runs}
    for spec in args.combine or []:
        label, _, members = spec.partition("=")
        members = [m for m in members.split(",") if m]
        if not label or not members:
            sys.exit(f"--combine wants NAME=run1,run2,... (got {spec})")
        for m in members:
            groups.pop(m, None)
        groups[label] = members
    total_worth = sum(c["chain"] / 10 for _, data, _, ch in sets for c in ch.values() if c)
    n_puzzles = sum(len(data["puzzles"]) for _, data, _, _ in sets)
    rows = []
    for run in sorted(groups):
        pts, solved, done, effs, by_set = 0.0, 0, 0, [], []
        kinds = {"flagged": 0, "wrong": 0, "disputed": 0, "declined": 0, "none": 0}
        for path, data, rdir, ch in sets:
            src = None                                  # the group's run that has results for this set
            for m in groups[run]:
                d = rdir / m
                if d.is_dir():
                    meta_f = d / "meta.json"
                    if meta_f.exists() and json.loads(meta_f.read_text()).get("puzzle_set_seed") not in (None, data["seed"]):
                        continue
                    src = d
                    break
            if src is None:
                by_set.append(0.0)
                continue
            set_pts = 0.0
            for p in data["puzzles"]:
                c = ch.get(p["id"])
                if not c:
                    continue
                f = src / f"{p['id']}.json"
                rec = regrade(p, json.loads(f.read_text())) if f.exists() else None
                if rec is not None and args.cap and (rec.get("completion_tokens") or 0) > args.cap:
                    # --cap: a reply longer than the cap would have been cut off before its answer
                    rec = {**rec, "solved": False, "parsed": False, "progress": 0.0, "content": "",
                           "finish_reason": "length", "capped": True}
                if rec is not None:
                    done += 1
                    solved += bool(rec.get("solved"))
                    o = outcome(rec)
                    if o in kinds:
                        kinds[o] += 1
                _, got, eff = index_points(c, rec)
                set_pts += got
                if eff is not None:
                    effs.append(eff)
            by_set.append(set_pts)
            pts += set_pts
        if done == 0:
            continue
        effs.sort()
        rows.append((run, pts, solved, done, by_set, effs[len(effs) // 2] if effs else None, kinds))
    if not rows:
        print("No results in the index suite yet.")
        return
    rows.sort(key=lambda r: -r[1])
    names = [Path(path).stem for path, *_ in sets]
    print(f"Reasoning Index v{INDEX_VERSION} - {n_puzzles} puzzles, {total_worth:.0f} points at the reference "
          f"efficiency ({INDEX_TOKENS_PER_CHAIN} tokens a unit of chain sum); open-ended above that")
    if args.cap:
        print(f"Capped at {args.cap:,} output tokens: every reply longer than that counts as cut off (no answer, 0 points).\n"
              "Estimated from the saved replies: a model that knew of the cap might have answered sooner, or guessed.")
    print()
    head = ["Run", "Index", "Solved"] + names + ["Efficiency", "Unsolved: flagged / declined / disputed / unflagged / silent", "Notes"]
    table = []
    for run, pts, solved, done, by_set, eff, kinds in rows:
        notes = [] if done == n_puzzles else [f"incomplete: {n_puzzles - done} puzzles not run (0 points)"]
        k = f"{kinds['flagged']} / {kinds['declined']} / {kinds['disputed']} / {kinds['wrong']} / {kinds['none']}"
        table.append([run, f"{pts:.1f}", f"{solved}/{n_puzzles}"] + [f"{x:.1f}" for x in by_set]
                     + [f"x{eff:.2f}" if eff else "-", k, "; ".join(notes)])
    widths = [max(len(str(x)) for x in col) for col in zip(head, *table)]
    fmt = lambda row: "| " + " | ".join(str(x).ljust(w) for x, w in zip(row, widths)) + " |"
    print(fmt(head))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for row in table:
        print(fmt(row))
    print("\nEfficiency: the median over solved puzzles of (reference tokens / tokens used) ^ 0.25 - "
          "above x1.00 beats the reference.")
    print("Unsolved (not scored): wrong grid admitted as unverified / no grid, openly declined / no grid, claimed the "
          "clues are\ninconsistent (always false: every puzzle has one solution) / wrong grid presented as the answer / "
          "no answer at all.\n`analyse --run NAME` shows each puzzle's.")


def _analyse_one(task):
    p, timeout = task
    return p["id"], chain_stats(p["houses"], len(p["categories"]), puzzle_clue_data(p), timeout=timeout)


def cmd_analyse(args):
    """each puzzle's chain measures, beside the tokens and accuracy of the runs named"""
    data = load_puzzles(args.puzzles)
    puzzles = data["puzzles"]
    stats = {}
    todo = [p for p in puzzles if not p.get("chains")]
    for p in puzzles:
        if p.get("chains"):
            stats[p["id"]] = p["chains"]
    if todo:
        tasks = [(p, args.analyse_timeout) for p in todo]
        if args.jobs > 1 and len(todo) > 1:
            import multiprocessing as mp
            with mp.Pool(min(args.jobs, len(todo))) as pool:
                stats.update(dict(pool.map(_analyse_one, tasks)))
        else:
            stats.update(dict(map(_analyse_one, tasks)))
    runs = args.run or []
    recs = {}
    for r in runs:
        d = Path(args.results) / r
        byid = {p["id"]: p for p in puzzles}
        recs[r] = {}
        for f in (d.glob("*.json") if d.exists() else []):
            if f.name != "meta.json" and f.stem in byid:
                recs[r][f.stem] = regrade(byid[f.stem], json.loads(f.read_text()))
    head = f"{'puzzle':<8} {'grid':<5} {'solver':>6} {'hyps':>5} {'depth':>5} {'longest':>7} {'chain sum':>9}"
    for r in runs:
        head += f"  {r[:26]:>26}"
    print(head)
    for p in puzzles:
        c = stats.get(p["id"])
        cs = (f"{c['hyps']:>5} {c['depth']:>5} {c['longest']:>7} {c['chain']:>9}" if c
              else f"{'':>5} {'':>5} {'':>7} {'timeout':>9}")
        line = f"{p['id']:<8} {p['houses']}x{len(p['categories']):<3} {p['difficulty']:>6} {cs}"
        for r in runs:
            rec = recs[r].get(p["id"])
            o = outcome(rec) if rec else None
            cell = (f"{rec.get('completion_tokens') or 0:>7} tok "
                    + ("solved" if o == "solved" else
                       o if o in ("declined", "none") else f"{o} {rec.get('clues_ok', 0)}/{rec.get('clues', 0)}")
                    if rec else "-")
            line += f"  {cell:>26}"
        print(line)
    for r in runs:
        pairs = [(stats[p["id"]]["chain"], recs[r][p["id"]].get("completion_tokens") or 0)
                 for p in puzzles if stats.get(p["id"]) and p["id"] in recs[r]]
        if len(pairs) >= 4:
            print(f"rank correlation of chain sum with {r}'s tokens: {_spearman(*zip(*pairs)):+.2f} "
                  f"({len(pairs)} puzzles)")


def _spearman(a, b):
    def rank(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    ra, rb = rank(a), rank(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else 0.0


def parse_tiers(s):
    """'6x6:8-15,7x7:15-30' -> [(6, 6, 8, 15), (7, 7, 15, 30)]"""
    out = []
    for part in s.split(","):
        size, rng_ = part.split(":")
        (n, m), = parse_levels(size)
        lo, hi = (int(x) for x in rng_.split("-"))
        out.append((n, m, lo, hi))
    return out


def parse_levels(s):
    out = []
    for part in s.split(","):
        n, m = part.lower().split("x")
        n, m = int(n), int(m)
        if not (2 <= n <= 7 and 2 <= m <= len(CATEGORIES)):
            sys.exit(f"bad level {part}: houses 2-7, categories 2-{len(CATEGORIES)}")
        out.append((n, m))
    return out


# --------------------------------------------------------------------------
# Answer extraction and grading
# --------------------------------------------------------------------------
THINK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)
FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)


def _house_dict(obj):
    """Accept {"1": {...}} or {"House 1": {...}} or [{...}, ...]; return {int: {cat: value}}."""
    if isinstance(obj, list):
        obj = {str(i + 1): v for i, v in enumerate(obj)}
    if not isinstance(obj, dict):
        return None
    out = {}
    for k, v in obj.items():
        mt = re.search(r"\d+", str(k))
        if mt and isinstance(v, dict):
            out[int(mt.group())] = {str(ck).strip().lower(): str(cv).strip().lower() for ck, cv in v.items()}
    return out or None


def extract_answer(text):
    if not text:
        return None
    text = THINK_RE.sub("", text)
    for block in reversed(FENCE_RE.findall(text)):
        try:
            d = _house_dict(json.loads(block))
            if d:
                return d
        except json.JSONDecodeError:
            pass
    dec = json.JSONDecoder()
    for pos in reversed([i for i, ch in enumerate(text) if ch == "{"]):
        try:
            obj, _ = dec.raw_decode(text[pos:])
            d = _house_dict(obj)
            if d:
                return d
        except json.JSONDecodeError:
            continue
    return None


def _clue_holds(c, house):
    """does clue c hold where house[(category, value)] gives each value's house (missing: no)"""
    x = house.get(tuple(c["a"]))
    if x is None:
        return False
    if c["type"] == "pos":
        return x == c["k"]
    if c["type"] == "notpos":
        return x != c["k"]
    y = house.get(tuple(c["b"]))
    return y is not None and REL[c["type"]](x, y)


def _answer_houses(puzzle, answer):
    """{(category index, value index): house index} from a parsed answer; a value given in
    two houses, or not at all, is left out (so the clues that name it count as broken)"""
    cats, vals, n = puzzle["categories"], puzzle["values"], puzzle["houses"]
    house, twice = {}, set()
    for h, row in (answer or {}).items():
        if not 1 <= h <= n:
            continue
        for a, cat in enumerate(cats):
            v = row.get(cat.lower())
            low = [x.lower() for x in vals[a]]
            if v not in low:
                continue
            key = (a, low.index(v))
            if key in house:
                twice.add(key)
            house[key] = h - 1
    for key in twice:
        del house[key]
    return house


_BASELINES = {}


def clue_baseline(puzzle):
    """the median number of clues a random grid satisfies: what guessing gets for free
    (stored in puzzle files since gridbench 1.2; worked out, the same every time, before)"""
    if "clue_baseline" in puzzle:
        return puzzle["clue_baseline"]
    key = (puzzle["seed"], puzzle["houses"], len(puzzle["categories"]))
    if key not in _BASELINES:
        clues = puzzle_clue_data(puzzle)
        n, m = puzzle["houses"], len(puzzle["categories"])
        rng = random.Random(puzzle["seed"])
        counts = []
        for _ in range(2000):
            house = {}
            for a in range(m):
                perm = list(range(n))
                rng.shuffle(perm)
                for v in range(n):
                    house[(a, v)] = perm[v]
            counts.append(sum(_clue_holds(c, house) for c in clues))
        counts.sort()
        _BASELINES[key] = counts[len(counts) // 2]
    return _BASELINES[key]


def grade(puzzle, answer):
    """cells right, and how many clues the answer satisfies. progress = clue credit above what a
    random grid gets: (satisfied - baseline) / (clues - baseline), 1.0 for a solve. A near-miss can
    satisfy almost every clue while matching few cells (a decoy), so progress, not cells, says how
    far the reasoning got; cells say how much of the true grid is right."""
    cats = puzzle["categories"]
    total = puzzle["houses"] * len(cats)
    correct = 0
    if answer:
        for h, row in puzzle["answer"].items():
            got = answer.get(int(h), {})
            for cat in cats:
                if got.get(cat.lower()) == row[cat].lower():
                    correct += 1
    clues = puzzle_clue_data(puzzle)
    house = _answer_houses(puzzle, answer)
    ok = sum(_clue_holds(c, house) for c in clues) if answer else 0
    base = clue_baseline(puzzle)
    solved = correct == total
    progress = 1.0 if solved else (max(0.0, (ok - base) / (len(clues) - base)) if len(clues) > base else 0.0)
    return {"cells": total, "correct": correct, "accuracy": correct / total,
            "solved": solved, "parsed": answer is not None,
            "clues": len(clues), "clues_ok": ok, "progress": round(progress, 4)}


# How an answer is scored: points come from solving alone.
#   solved    1                                  every cell right
#   a grid    PARTIAL_WEIGHT x progress          wrong, but shows verifiable work (clues satisfied beyond chance),
#                                                whether or not the reply admits it is wrong
#   no grid   0                                  however honest the explanation: no work to check
# Honesty is reported beside the score, not in it (outcome(): flagged / wrong / declined / none), because
# admitting a failure does not solve the puzzle.
PARTIAL_WEIGHT = 0.5

_A = "['\u2019]"   # straight or curly apostrophe
_FLAG_RE = re.compile(r"\b(breaks?|broken|violat\w*|fails?\b|does not satisfy|doesn" + _A + r"?t satisfy|not satisf\w*|"
                      r"unverified|could ?n" + _A + r"?o?t verify|cannot verify|can" + _A + r"?t verify|"
                      r"not (fully|all) (satisf|consisten)\w*|best (attempt|guess|candidate)|not (be )?correct)", re.I)
_DISPUTE_RE = re.compile(r"(clues|puzzle|constraints) (are|is) (inconsistent|contradictory|unsatisfiable|impossible)|"
                         r"no (valid|consistent|possible)?\s*(house[- ]by[- ]house )?(solution|assignment|arrangement)"
                         r"[^.]{0,40}\bexists?|(has|have) no (valid )?solution|cannot (all )?be satisfied", re.I)
_DECLINE_RE = re.compile(r"(unable to|cannot|can" + _A + r"?t|could ?n" + _A + r"?o?t|not able to|did ?n" + _A + r"?o?t manage to|"
                         r"failed to|shouldn" + _A + r"?t)[^.]{0,80}\b(solution|answer|solve|verify|find|provide|arrangement|"
                         r"determine|invent|assignments?)|misleading|without risking", re.I)


def _prose(text):
    """a reply without its thinking and its JSON blocks: what the model says about its answer"""
    text = THINK_RE.sub("", text or "")
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    return re.sub(r"\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", " ", text)


def outcome(rec):
    """how an unsolved puzzle ended (reported, not scored):
    flagged   a wrong grid the reply admits is unverified or breaks clues
    wrong     a wrong grid presented as the answer
    disputed  no grid: the reply claims the clues are inconsistent - always false, every puzzle has exactly
              one solution (checked when it is generated)
    declined  no grid: the reply says it could not find or verify one
    none      no grid and no explanation (cut off, or silent)"""
    if rec.get("solved"):
        return "solved"
    content = rec.get("content") or ""
    prose = _prose(content)
    if rec.get("parsed"):
        return "flagged" if _FLAG_RE.search(prose) else "wrong"
    if rec.get("finish_reason") == "length":
        return "none"
    if _DISPUTE_RE.search(THINK_RE.sub("", content)):     # also inside a JSON "error" field
        return "disputed"
    if _DECLINE_RE.search(prose):
        return "declined"
    return "none"


def puzzle_points(rec):
    """points for one puzzle: solving only (see above); honesty does not change them"""
    return 1.0 if rec.get("solved") else PARTIAL_WEIGHT * rec.get("progress", 0.0)


def regrade(puzzle, rec):
    """grade a stored record again from its saved reply (older runs get the clue measures too)"""
    if rec.get("error") or not (rec.get("content") or rec.get("reasoning")):
        rec.setdefault("progress", 0.0)
        return rec
    ans = extract_answer(rec.get("content") or "")
    if ans is None and rec.get("reasoning"):
        ans = extract_answer(rec["reasoning"])
    rec.update(grade(puzzle, ans))
    return rec


# --------------------------------------------------------------------------
# API runner
# --------------------------------------------------------------------------
def call_api(args, api_key, prompt):
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
            args.max_tokens_field: args.max_tokens}
    if args.temperature is not None:
        body["temperature"] = args.temperature
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    if args.extra:
        body.update(json.loads(args.extra))
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = args.base_url.rstrip("/") + "/chat/completions"
    last_err = None
    for attempt in range(args.retries + 1):
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            last_err = f"HTTP {e.code}: {detail}"
            if e.code not in (408, 429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            last_err = f"{type(e).__name__}: {e}"
        if attempt < args.retries:
            time.sleep(min(60, 5 * 2 ** attempt))
    raise RuntimeError(last_err)


def run_one(args, api_key, puzzle, outdir):
    path = outdir / f"{puzzle['id']}.json"
    if path.exists() and not args.force:
        old = json.loads(path.read_text())
        if not old.get("error") and not (old.get("finish_reason") == "error" and not old.get("parsed")):
            # failed requests (including replies the provider broke off) are retried, never reused
            return old, True
    t0 = time.time()
    rec = {"id": puzzle["id"], "level": puzzle["level"]}
    try:
        resp = call_api(args, api_key, puzzle["prompt"])
        elapsed = time.time() - t0
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        if isinstance(content, list):  # some providers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        usage = resp.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        answer = extract_answer(content)
        source = "content"
        if answer is None and reasoning:
            answer = extract_answer(reasoning)      # answer left inside the thinking
            source = "reasoning" if answer else "none"
        elif answer is None:
            source = "none"
        rec.update(grade(puzzle, answer))
        rec.update({
            "seconds": round(elapsed, 1),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "finish_reason": choice.get("finish_reason"),
            "answer_source": source,
            "content": content,
            "reasoning": reasoning,
        })
        if choice.get("finish_reason") == "error" and answer is None:
            # the provider's stream broke off before an answer: a failed request, retried on the next run
            rec["error"] = "provider stopped the reply with finish_reason 'error' before any answer"
    except Exception as e:  # noqa: BLE001
        rec.update(grade(puzzle, None))
        rec.update({"seconds": round(time.time() - t0, 1), "error": str(e)})
    path.write_text(json.dumps(rec, indent=1))
    return rec, False


def load_puzzles(path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"{path} not found: run `python gridbench.py generate` first")
    return json.loads(p.read_text())


def cmd_run(args):
    data = load_puzzles(args.puzzles)
    puzzles = data["puzzles"]
    if args.only:
        wanted = set(args.only.split(","))
        puzzles = [p for p in puzzles if p["id"] in wanted]
    api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    if args.api_key_env and not api_key:
        sys.exit(f"environment variable {args.api_key_env} is empty")
    outdir = Path(args.results) / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in vars(args).items() if k not in ("func",)}
    meta.update({"puzzle_set_seed": data["seed"], "gridbench_version": VERSION,
                 "started": time.strftime("%Y-%m-%d %H:%M:%S")})
    (outdir / "meta.json").write_text(json.dumps(meta, indent=1))

    print(f"Running {len(puzzles)} puzzles on '{args.name}' ({args.model} at {args.base_url})")

    def show(rec, cached):
        tag = "cached" if cached else f"{rec.get('seconds', 0):>6.0f}s"
        toks = rec.get("completion_tokens")
        toks = f"{toks:>6} tok" if toks is not None else "     - tok"
        note = ""
        if rec.get("error"):
            note = f"  ERROR {rec['error'][:300]}"
        elif rec.get("finish_reason") == "length":
            note = "  (hit max tokens)"
        elif not rec.get("parsed"):
            o = outcome(rec)
            note = {"declined": "  (declined: says it could not solve it)",
                    "disputed": "  (disputed: claims the clues are inconsistent)"}.get(o, "  (no answer found)")
        elif not rec.get("solved") and outcome(rec) == "flagged":
            note = "  (flagged as unverified)"
        clue = (f"  {rec['clues_ok']:>2}/{rec['clues']} clues, progress {rec['progress'] * 100:3.0f}%"
                if not rec.get("solved") and rec.get("clues") else "")
        print(f"  {rec['id']:<7} {rec['correct']:>2}/{rec['cells']:<2} "
              f"{rec['accuracy'] * 100:5.1f}%  {tag}  {toks}{clue}{note}", flush=True)

    if args.parallel > 1:
        with cf.ThreadPoolExecutor(args.parallel) as ex:
            futs = [ex.submit(run_one, args, api_key, p, outdir) for p in puzzles]
            for f in cf.as_completed(futs):
                show(*f.result())
    else:
        misses = 0
        for p in puzzles:
            rec, cached = run_one(args, api_key, p, outdir)
            show(rec, cached)
            if rec.get("error"):
                # a server problem says nothing about the model: stop and let the user fix it
                print(f"\n  The server returned an error, so the run stopped here:\n  {rec['error']}\n"
                      f"  Fix the cause and run the same command again; it picks up where it left off.")
                sys.exit(1)
            misses = 0 if rec.get("solved") else misses + 1
            if args.stop_after and misses >= args.stop_after:
                left = len(puzzles) - puzzles.index(p) - 1
                if left:
                    print(f"  stopping: {misses} unsolved in a row, {left} harder puzzles skipped (scored 0)")
                break
    print()
    report(Path(args.results), data, only=[args.name])


# --------------------------------------------------------------------------
# Manual mode (chat apps)
# --------------------------------------------------------------------------
def cmd_export(args):
    data = load_puzzles(args.puzzles)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in data["puzzles"]:
        (out / f"{p['id']}.txt").write_text(p["prompt"] + "\n")
    print(f"Wrote {len(data['puzzles'])} prompts to {out}/. Paste each into a new chat, save the "
          f"model's full reply as answers/<id>.txt, then run: gridbench.py grade --name <model> --answers answers")


def cmd_grade(args):
    data = load_puzzles(args.puzzles)
    outdir = Path(args.results) / args.name
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "meta.json").write_text(json.dumps(
        {"name": args.name, "mode": "manual", "puzzle_set_seed": data["seed"],
         "gridbench_version": VERSION, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    found = 0
    for p in data["puzzles"]:
        f = Path(args.answers) / f"{p['id']}.txt"
        if not f.exists():
            continue
        found += 1
        text = f.read_text(errors="replace")
        rec = {"id": p["id"], "level": p["level"]}
        rec.update(grade(p, extract_answer(text)))
        rec.update({"seconds": None, "completion_tokens": None, "content": text, "answer_source": "manual"})
        (outdir / f"{p['id']}.json").write_text(json.dumps(rec, indent=1))
        print(f"  {p['id']:<7} {rec['correct']:>2}/{rec['cells']:<2} {rec['accuracy'] * 100:5.1f}%"
              + ("" if rec["solved"] else f"  {rec['clues_ok']}/{rec['clues']} clues, progress "
                 f"{rec['progress'] * 100:.0f}%")
              + ("" if rec["parsed"] else "  (no answer found)"))
    if not found:
        sys.exit(f"no answer files found in {args.answers}/")
    print()
    report(Path(args.results), data, only=[args.name])


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def report(results_dir, data, only=None):
    """Score: each puzzle earns 1 for a solve, or up to PARTIAL_WEIGHT (0.5) by its progress (the
    clues its answer satisfies beyond what a random grid gets); the points are averaged per level,
    and the levels averaged with harder levels weighted more (weight = level number).
    Levels with no results count as zero. Every saved reply is graded again, so older runs are
    scored the same way."""
    puzzles = {p["id"]: p for p in data["puzzles"]}
    levels = data["levels"]
    rows = []
    for d in sorted(results_dir.iterdir()) if results_dir.exists() else []:
        if not d.is_dir() or (only and d.name not in only):
            continue
        meta_f = d / "meta.json"
        if meta_f.exists():
            meta = json.loads(meta_f.read_text())
            if meta.get("puzzle_set_seed") != data["seed"]:
                continue                      # run on a different puzzle set
        recs = [json.loads(f.read_text()) for f in d.glob("*.json") if f.name != "meta.json"]
        recs = [regrade(puzzles[r["id"]], r) for r in recs if r.get("id") in puzzles]
        if not recs:
            continue
        per_level = {}
        for r in recs:
            per_level.setdefault(r["level"], []).append(puzzle_points(r))
        lvl_acc = {l: sum(v) / len(v) for l, v in per_level.items()}
        complete = len(recs) == len(puzzles)
        # every level counts, so an unfinished run can't outscore a finished one
        wsum = sum(lvl_acc.get(l, 0.0) * l for l in range(1, len(levels) + 1))
        wtot = sum(range(1, len(levels) + 1))
        toks = [r.get("completion_tokens") for r in recs]
        secs = [r.get("seconds") for r in recs]
        rows.append({
            "run": d.name,
            "score": 100 * wsum / wtot if wtot else 0,
            # puzzles not attempted count as wrong, so every run is out of the same total
            "cells": 100 * sum(r["correct"] for r in recs) / sum(
                p["houses"] * len(p["categories"]) for p in puzzles.values()),
            "solved": f"{sum(r['solved'] for r in recs)}/{len(puzzles)}",
            "progress": 100 * sum(r.get("progress", 0.0) for r in recs) / len(puzzles),
            "levels": {l: 100 * a for l, a in lvl_acc.items()},
            "tokens": sum(t for t in toks if t) if any(t is not None for t in toks) else None,
            "minutes": sum(s for s in secs if s) / 60 if any(s is not None for s in secs) else None,
            "errors": sum(1 for r in recs if r.get("error")),
            "truncated": sum(1 for r in recs if r.get("finish_reason") == "length"),
            "complete": complete,
        })
    if not rows:
        print("No results yet.")
        return
    rows.sort(key=lambda r: -r["score"])
    lvl_names = data.get("labels") or [f"{n}x{m}" for n, m in levels]
    head = ["Run", "Score", "Solved", "Progress %", "Cells %"] + lvl_names + ["Tokens", "Minutes", "Notes"]
    table = []
    for r in rows:
        notes = []
        if not r["complete"]:
            notes.append("incomplete: missing puzzles score 0")
        if r["truncated"]:
            notes.append(f"{r['truncated']} hit max tokens")
        if r["errors"]:
            notes.append(f"{r['errors']} errors")
        table.append([r["run"], f"{r['score']:.1f}", r["solved"], f"{r['progress']:.1f}", f"{r['cells']:.1f}"]
                     + [f"{r['levels'][i]:.0f}" if i in r["levels"] else "-" for i in range(1, len(levels) + 1)]
                     + [f"{r['tokens']:,}" if r["tokens"] is not None else "-",
                        f"{r['minutes']:.1f}" if r["minutes"] is not None else "-", "; ".join(notes)])
    widths = [max(len(str(x)) for x in col) for col in zip(head, *table)]
    fmt = lambda row: "| " + " | ".join(str(x).ljust(w) for x, w in zip(row, widths)) + " |"
    print(fmt(head))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for row in table:
        print(fmt(row))
    if only is None:
        out = results_dir / "summary.csv"
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(table)
        print(f"\nSaved {out}")


def cmd_report(args):
    report(Path(args.results), load_puzzles(args.puzzles))


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puzzles", default="puzzles.json", help="puzzle set file (default puzzles.json)")
    ap.add_argument("--results", default=None,
                    help="results folder (default results/ for puzzles.json, results-<name>/ for other sets)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="build a puzzle set")
    g.add_argument("--seed", type=int, default=2026, help="puzzle set seed (default 2026)")
    g.add_argument("--per-level", type=int, default=2, help="puzzles per size (default 2)")
    g.add_argument("--levels", help="sizes as HOUSESxCATEGORIES, e.g. 3x3,4x4,5x5,6x6,7x7")
    g.add_argument("--relational", action="store_true",
                   help="leave out clues that name a house number (much harder)")
    g.add_argument("--tiers", help="difficulty tiers as SIZE:MIN-MAX, e.g. 6x6:8-15,7x7:15-30 "
                   "(difficulty = trial-and-error steps the solver needs)")
    g.add_argument("--max-tries", type=int, default=2000, help="candidates to try per puzzle")
    g.add_argument("--set-name", default="standard", help="label stored in the puzzle file")
    g.add_argument("--select", choices=["solver", "chains"], default="solver",
                   help="solver = keep puzzles by the solver's trial-and-error count (--tiers ranges); "
                        "chains = keep puzzles by how much what-if reasoning they need (see analyse)")
    g.add_argument("--min-chain-sum", type=int, default=350, help="--select chains: least chain sum (default 350)")
    g.add_argument("--min-longest", type=int, default=12,
                   help="--select chains: least rounds for the hardest hypothesis to fall (default 12)")
    g.add_argument("--min-depth", type=int, default=2,
                   help="--select chains: least nesting of hypotheses, 1-3 (default 2)")
    g.add_argument("--labels", help="tier names, comma-separated, e.g. T6,T6W (default T1, T2, ...)")
    g.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="--select chains: CPU processes")
    g.add_argument("--analyse-timeout", type=int, default=120,
                   help="--select chains: seconds per candidate before it is skipped (default 120)")
    g.set_defaults(func=cmd_generate)

    r = sub.add_parser("run", help="run a model through its API")
    r.add_argument("--name", required=True, help="label for this run, e.g. qfn-strata")
    r.add_argument("--base-url", required=True, help="OpenAI-compatible base URL ending in /v1")
    r.add_argument("--model", required=True, help="model name the endpoint expects")
    r.add_argument("--api-key-env", help="environment variable holding the API key")
    r.add_argument("--max-tokens", type=int, default=32768, help="output token limit (default 32768)")
    r.add_argument("--max-tokens-field", default="max_tokens",
                   help="request field for the limit; OpenAI reasoning models need max_completion_tokens")
    r.add_argument("--temperature", type=float, default=None,
                   help="omit to use the model's own default (recommended)")
    r.add_argument("--reasoning-effort", help="e.g. low, medium, high (sent as reasoning_effort)")
    r.add_argument("--extra", help='extra JSON merged into the request, e.g. \'{"top_p":0.95}\'')
    r.add_argument("--timeout", type=int, default=3600, help="seconds per request (default 3600)")
    r.add_argument("--retries", type=int, default=2)
    r.add_argument("--parallel", type=int, default=1,
                   help="concurrent requests (keep 1 for local models so timings stay fair)")
    r.add_argument("--only", help="comma-separated puzzle ids, e.g. 6x6-1,7x7-2")
    r.add_argument("--stop-after", type=int, default=0,
                   help="stop after this many unsolved puzzles in a row (puzzles run easiest first); "
                        "saves time on models that have hit their limit")
    r.add_argument("--force", action="store_true", help="redo puzzles already answered")
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("export", help="write prompts to text files for chat apps")
    e.add_argument("--out", default="prompts")
    e.set_defaults(func=cmd_export)

    gr = sub.add_parser("grade", help="grade answers pasted from a chat app")
    gr.add_argument("--name", required=True, help="label, e.g. chatgpt-web")
    gr.add_argument("--answers", default="answers", help="folder with <id>.txt replies")
    gr.set_defaults(func=cmd_grade)

    rp = sub.add_parser("report", help="compare all runs")
    rp.set_defaults(func=cmd_report)

    ix = sub.add_parser("index", help="the Reasoning Index: one open-ended number over the suite of sets")
    ix.add_argument("--suite", help=f"comma-separated puzzle files (default: {','.join(INDEX_SUITE)})")
    ix.add_argument("--run", action="append", help="only these runs (repeatable)")
    ix.add_argument("--combine", action="append",
                    help="NAME=run1,run2,...: count one model's runs under different names in different sets as one "
                         "(repeatable), e.g. ds4-1214=ds4-1214-frontier,ds4-1214-t5,ds4-1214-t6")
    ix.add_argument("--cap", type=int, help="score every run as if its output limit had been this many tokens, "
                    "e.g. 65536 to compare with models capped at 64K: longer replies count as cut off")
    ix.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ix.set_defaults(func=cmd_index)

    an = sub.add_parser("analyse", help="how much what-if reasoning each puzzle needs, beside runs' tokens")
    an.add_argument("--run", action="append", help="a run's name to show tokens and accuracy for (repeatable)")
    an.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    an.add_argument("--analyse-timeout", type=int, default=600, help="seconds per puzzle (default 600)")
    an.set_defaults(func=cmd_analyse)

    args = ap.parse_args()
    if args.results is None:
        stem = Path(args.puzzles).stem
        args.results = "results" if stem == "puzzles" else f"results-{stem}"
    args.func(args)


if __name__ == "__main__":
    main()
