#!/usr/bin/env python3
"""Shortest Path Blitz solver.

Reads the single case file from /input/<id>.in and writes answers to
/output/<id>.out.  For each query (s, t) the answer is the least total
weight of a directed path from s to t, or -1 when t is unreachable;
s == t answers 0.  All weights are exact integers (never floats).

Approach: one Dijkstra run (binary heap) per distinct query source,
stopping as soon as every target asked from that source has been
settled, with answers cached per (source, target) pair so repeated
queries cost nothing.  Distances live in one reusable array with a
stamp array, so starting a new source costs O(1) instead of O(N).
"""

import heapq
import os
import sys

INF = float("inf")  # only used as a sentinel for "unreached" stamps


def solve(data):
    nums = list(map(int, data.split()))
    it = iter(nums)
    n = next(it)
    m = next(it)
    q = next(it)

    adj = [[] for _ in range(n)]
    for _ in range(m):
        u = next(it)
        v = next(it)
        w = next(it)
        adj[u].append((v, w))

    # Group queries by source; keep each query's output position.
    by_src = {}
    for qi in range(q):
        s = next(it)
        t = next(it)
        lst = by_src.get(s)
        if lst is None:
            by_src[s] = [(qi, t)]
        else:
            lst.append((qi, t))

    answers = [-1] * q

    # Reusable distance array + stamp array: dist[x] is valid only when
    # stamp[x] == run_id.  Avoids an O(N) reset for every source.
    dist = [0] * n
    stamp = [0] * n
    run_id = 0

    heappush = heapq.heappush
    heappop = heapq.heappop

    for s, qlist in by_src.items():
        # Targets still unanswered from this source (s == t is 0 at once).
        pending = {}
        for qi, t in qlist:
            if t == s:
                answers[qi] = 0
            else:
                pending.setdefault(t, []).append(qi)
        if not pending:
            continue

        run_id += 1
        dist[s] = 0
        stamp[s] = run_id
        heap = [(0, s)]
        remaining = len(pending)

        while heap and remaining:
            d, u = heappop(heap)
            if stamp[u] != run_id or d != dist[u]:
                continue  # stale heap entry
            if u in pending:
                for qi in pending.pop(u):
                    answers[qi] = d
                remaining -= 1
                if not remaining:
                    break
            for v, w in adj[u]:
                nd = d + w
                if stamp[v] != run_id or nd < dist[v]:
                    dist[v] = nd
                    stamp[v] = run_id
                    heappush(heap, (nd, v))

    return "\n".join(map(str, answers)) + "\n"


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        # Grading layout: exactly one case file in /input.
        names = os.listdir("/input")
        names = [x for x in names if x.endswith(".in")]
        names.sort()
        in_name = names[0]
        in_path = os.path.join("/input", in_name)
        out_path = os.path.join("/output", in_name[:-3] + ".out")
        os.makedirs("/output", exist_ok=True)

    with open(in_path, "rb") as f:
        data = f.read()
    out = solve(data)
    with open(out_path, "w") as f:
        f.write(out)


if __name__ == "__main__":
    main(sys.argv)
