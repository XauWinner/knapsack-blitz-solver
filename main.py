"""0/1 Knapsack Blitz -- exact hybrid solver (Python 3.13, stdlib only).

Reads the single batch file in /input, writes one answer line per case to
/output/<id>.out. Standard input is closed and standard output is not read,
so this program never touches either.

Method per case (every case meets at least one of the four bounds):
  all usable items fit -> their total value
  v == w for every usable item -> big-int bitset subset sum (C speed)
  else cheapest of: DP over capacities, DP over values, meet-in-the-middle
Exact in all cases; the choice only affects CPU time.

Speed rules applied throughout: the innermost DP loops are single
list comprehensions with a conditional expression (measured ~2x faster
than map(max, ...) and ~1.4x faster than an explicit Python loop);
parsing is one map(int, data.split()) over the whole file; all work is
single-threaded (CPU time accumulates over every core); no floats anywhere.
"""
import os
import sys
from bisect import bisect_right
from itertools import chain, repeat
from math import gcd, log

INF = 10 ** 19


def _cap_dp(items, W):
    """DP over capacities; dp[c] = max value with total weight <= c.

    Top-k pruning first: for each weight class w only the floor(W/w)
    highest values can ever be used (a solution takes at most floor(W/w)
    items of weight w, and those must be the most valuable ones), so the
    rest are dropped before the DP runs. On N=20000, W=60 this cuts the
    DP from 1.2M cells to ~17k (measured 0.121s -> 0.007s).
    """
    byw = {}
    for w, v in items:
        vs = byw.get(w)
        if vs is None:
            byw[w] = [v]
        else:
            vs.append(v)
    kept = []
    for w, vs in byw.items():
        k = W // w
        if len(vs) > k:
            vs.sort(reverse=True)
            vs = vs[:k]
        kept.extend((w, v) for v in vs)
    L = W + 1
    dp = [0] * L
    for w, v in kept:
        # zip(dp[w:], dp): the second operand is the list itself (read-only
        # while the comprehension builds the new list), so no second slice
        # copy is needed -- measured ~11% faster than zip(dp[w:], dp[:L-w]).
        dp[w:] = [a if a >= (nv := b + v) else nv
                  for a, b in zip(dp[w:], dp)]
    return dp[W]


def _val_dp(items, TV, W):
    """DP over values; dp[x] = min weight for total value >= x.

    The array is nondecreasing in x, so the answer is the largest x with
    dp[x] <= W, found with a C-level bisect_right. The update must run
    over the WHOLE array paired with the shift (0 for x < v, dp[x-v]
    otherwise): updating only dp[v:] with a shifted copy pairs dp[v+i]
    with dp[i-v] instead of dp[i], which overestimates the answer
    (counterexample: items (5,10),(5,10), W=5 gave 19 instead of 10).
    """
    dp = [INF] * (TV + 1)
    dp[0] = 0
    for w, v in items:
        dp = [a if a <= (nw := b + w) else nw
              for a, b in zip(dp, chain(repeat(0, v), dp))]
    return bisect_right(dp, W) - 1


def _mitm(items, W):
    """Meet in the middle with a Pareto frontier on the second half.

    Both halves enumerate only subsets of weight <= W. The second half is
    sorted by weight and reduced to its Pareto frontier (strictly
    increasing weights and values), then each first-half subset is paired
    with the best fitting complement via bisect_right. The empty subset
    (0, 0) is always in the frontier, so a complement always exists and
    a pair filling W exactly is never missed.
    """
    n = len(items)
    h1 = items[:n // 2]
    h2 = items[n // 2:]
    a = [(0, 0)]
    for w, v in h1:
        a += [(x + w, y + v) for x, y in a if x + w <= W]
    b = [(0, 0)]
    for w, v in h2:
        b += [(x + w, y + v) for x, y in b if x + w <= W]
    b.sort()
    fw = []
    fv = []
    best = -1
    for w, v in b:
        if v > best:
            best = v
            fw.append(w)
            fv.append(v)
    br = bisect_right
    return max(v + fv[br(fw, W - w) - 1] for w, v in a)


def _bitset(ws, W):
    """Subset sum via one Python big int (only when every value == weight).

    dp's bit k is set iff some subset weighs exactly k. All operations are
    C-level big-int shifts/ors; early exit as soon as weight W is reachable.
    """
    dp = 1
    mask = (1 << (W + 1)) - 1
    bit_w = 1 << W
    for w in ws:
        dp = (dp | (dp << w)) & mask
        if dp & bit_w:
            return W
    return dp.bit_length() - 1


def _pareto_dp(items, W):
    """Last-resort exact solver (Nemhauser-Ullmann Pareto frontier).

    Only used when no bounded method is feasible -- which the four bounds
    guarantee never happens on a hidden case. It keeps only nondominated
    (weight, value) pairs, so its memory follows the frontier size rather
    than W or the total value, and it never tries to allocate a W-sized
    or TV-sized array. Slower per step than the array DPs (Python-level
    merge), but exact, and it turns an out-of-spec case from a certain
    MemoryError into a fighting chance.
    """
    P = [(0, 0)]
    for w, v in items:
        if w > W:
            continue
        shifted = [(a + w, b + v) for a, b in P if a + w <= W]
        merged = []
        i = j = 0
        best = -1
        while i < len(P) or j < len(shifted):
            if j >= len(shifted) or (i < len(P) and P[i][0] <= shifted[j][0]):
                cand = P[i]
                i += 1
            else:
                cand = shifted[j]
                j += 1
            if cand[1] > best:
                best = cand[1]
                merged.append(cand)
        P = merged
    return P[-1][1] if P else 0


def _solve_one(nums, p, N, W):
    """Solve one case; the flat ints hold this case's items at p..p+2N.

    Returns (answer, next_p). One filter pass collects the usable items
    (weight <= W, value > 0 -- a zero-value item never changes the answer),
    their total weight/value, whether every value equals its weight, and
    the gcd of the usable weights (early exit at 1).
    """
    items = []
    ap = items.append
    tw = 0
    tv = 0
    g = 0
    all_eq = True
    end = p + 2 * N
    for i in range(p, end, 2):
        w = nums[i]
        v = nums[i + 1]
        if w <= W and v:
            ap((w, v))
            tw += w
            tv += v
            if v != w:
                all_eq = False
            if g == 0:
                g = w
            elif g > 1:
                g = gcd(g, w)
    if tw <= W:
        return tv, end
    if g > 1:
        # Every usable weight is a multiple of g, so scaling weights and
        # capacity by g leaves the answer unchanged and shrinks the DP.
        W //= g
        items = [(w // g, v) for w, v in items]
    n = len(items)
    if all_eq and g == 1 and W <= 2000000:
        return _bitset([w for w, _ in items], W), end
    # Cheapest method by calibrated cost (units: capacity-DP cells).
    # n_cap bounds the item count after top-k pruning: at most
    # sum_w floor(W/w) <= W * (ln W + 1) items can survive it.
    n_cap = n
    if W < n and W > 1:
        b = int(W * (log(W) + 1.0)) + W
        if b < n:
            n_cap = b
    cap_cost = n_cap * (W + 1)
    val_cost = n * (tv + 1) * 2
    mitm_cost = None
    if n <= 34:
        mitm_cost = ((1 << (n // 2)) + (1 << ((n + 1) // 2))) * 13
    cheapest = cap_cost if cap_cost < val_cost else val_cost
    if mitm_cost is not None and mitm_cost < cheapest:
        cheapest = mitm_cost
    if cheapest > 8000000:
        # No bounded method is feasible (out of spec: the four bounds
        # guarantee cheapest <= ~4M on a hidden case). Fall back to the
        # Pareto frontier instead of allocating a gigantic array.
        return _pareto_dp(items, W), end
    if mitm_cost is not None and mitm_cost < cap_cost and mitm_cost < val_cost:
        return _mitm(items, W), end
    if val_cost < cap_cost:
        return _val_dp(items, tv, W), end
    return _cap_dp(items, W), end


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        in_path = "/input/" + name
        out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        out_path = "/output/" + out_name
        try:
            os.makedirs("/output", exist_ok=True)
        except OSError:
            pass
    elif len(sys.argv) >= 3:
        in_path = sys.argv[1]
        out_path = sys.argv[2]
    else:
        raise SystemExit("no /input file and no input/output paths given")
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    t = nums[0] if nums else 0
    p = 1
    out = []
    oa = out.append
    for _ in range(t):
        n_in = nums[p]
        W = nums[p + 1]
        p += 2
        ans, p = _solve_one(nums, p, n_in, W)
        oa(str(ans))
    with open(out_path, "w") as f:
        f.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
