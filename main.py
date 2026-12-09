"""Shortest Path Blitz — fastest Dijkstra solver.

Reads the single case file in /input, writes answers to /output/<id>.out.
One Dijkstra run per distinct query source, stopping as soon as every
target asked from that source is settled; repeated (source, target) pairs
are answered from a cache. Exact integers throughout (no floats).
"""
import os
import sys
from heapq import heappop, heappush

INF = 1 << 62


def main():
    in_dir = "/input"
    out_dir = "/output"
    names = os.listdir(in_dir)
    in_path = os.path.join(in_dir, names[0])
    case_id = names[0][:-3] if names[0].endswith(".in") else names[0]
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    n, m, q = nums[0], nums[1], nums[2]
    # adjacency: adj[u] = list of (v, w)
    adj = [[] for _ in range(n)]
    idx = 3
    for _ in range(m):
        u = nums[idx]; v = nums[idx + 1]; w = nums[idx + 2]
        idx += 3
        adj[u].append((v, w))
    # queries grouped by source; per source, target -> [query indices]
    by_source = {}
    answers = [None] * q
    for qi in range(q):
        s = nums[idx]; t = nums[idx + 1]
        idx += 2
        if s == t:
            answers[qi] = 0
            continue
        per = by_source.get(s)
        if per is None:
            by_source[s] = {t: [qi]}
        else:
            lst = per.get(t)
            if lst is None:
                per[t] = [qi]
            else:
                lst.append(qi)
    if m == 0:
        # No edges: every non-trivial query is unreachable.
        for per in by_source.values():
            for lst in per.values():
                for qi in lst:
                    answers[qi] = -1
    else:
        for s, per in by_source.items():
            remaining = len(per)
            dist = [INF] * n
            dist[s] = 0
            heap = [(0, s)]
            push = heappush
            pop = heappop
            while heap and remaining:
                d, u = pop(heap)
                if d != dist[u]:
                    continue
                lst = per.get(u)
                if lst is not None:
                    for qi in lst:
                        answers[qi] = d
                    remaining -= 1
                    if not remaining:
                        break
                    del per[u]
                du = d
                for v, w in adj[u]:
                    nd = du + w
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd, v))
            if remaining:
                for lst in per.values():
                    for qi in lst:
                        answers[qi] = -1
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w") as f:
        f.write("\n".join(str(a) for a in answers))
        f.write("\n")


if __name__ == "__main__":
    main()
