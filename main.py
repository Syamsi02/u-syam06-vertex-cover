import os
import sys
sys.setrecursionlimit(10000)


def cover_size(adj, alive):
    cache = {}

    def matching_lb(alive):
        used = 0
        cnt = 0
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            if used & lsb:
                continue
            nb = adj[v] & alive & ~used
            if nb:
                used |= lsb | (nb & -nb)
                cnt += 1
        return cnt

    def f(alive, limit):
        # exact min cover of induced subgraph, but may return any value
        # >= limit when the true value is >= limit (pruned)
        if alive in cache:
            return cache[alive]
        orig = alive
        add = 0
        # reductions: isolated vertices drop out; a leaf forces its
        # neighbour into every minimum cover
        while True:
            m = alive
            changed = False
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                nb = adj[v] & alive
                if not nb:
                    alive ^= lsb
                    changed = True
                elif not nb & (nb - 1):
                    alive &= ~nb
                    add += 1
                    changed = True
                    break
            if not changed:
                break
        if not alive:
            cache[orig] = add
            return add
        if add + matching_lb(alive) >= limit:
            return limit
        # split into connected components when disconnected
        seed = alive & -alive
        comp = seed
        frontier = seed
        while frontier:
            nxt = 0
            m = frontier
            while m:
                lsb = m & -m
                nxt |= adj[lsb.bit_length() - 1]
                m ^= lsb
            frontier = nxt & alive & ~comp
            comp |= frontier
        if comp != alive:
            a = f(comp, limit - add)
            if add + a >= limit:
                return limit
            b = f(alive ^ comp, limit - add - a)
            res = add + a + b
            if res < limit:
                cache[orig] = res
            return res
        # branch on a maximum-degree vertex: take it, or take all
        # of its neighbours instead
        bv = -1
        bd = -1
        m = alive
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            d = (adj[v] & alive).bit_count()
            if d > bd:
                bd = d
                bv = v
        rest = alive ^ (1 << bv)
        best = 1 + f(rest, limit - add - 1)
        if add + best < limit:
            cand = bd + f(alive & ~(adj[bv] | (1 << bv)),
                          limit - add - bd)
            if cand < best:
                best = cand
        res = add + best
        if res < limit:
            cache[orig] = res
        return res

    return f(alive, 10 ** 9)


def max_clique(adj, n):
    # bitset Tomita branch and bound with greedy colouring bound;
    # adj is the complement graph, so a clique is an independent
    # set of the original graph. Vertices are relabelled by
    # descending degree first.
    order_v = sorted(range(n), key=lambda v: -adj[v].bit_count())
    pos = [0] * n
    for i, v in enumerate(order_v):
        pos[v] = i
    A = [0] * n
    for v in range(n):
        m = adj[v]
        nm = 0
        while m:
            lsb = m & -m
            nm |= 1 << pos[lsb.bit_length() - 1]
            m ^= lsb
        A[pos[v]] = nm
    # greedy clique as the initial lower bound
    P = (1 << n) - 1
    best = 0
    while P:
        v = (P & -P).bit_length() - 1
        best += 1
        P &= A[v]
    best = [best]

    def expand(depth, P):
        order = []
        colours = []
        rest = P
        colour = 0
        while rest:
            colour += 1
            Q = rest
            while Q:
                lsb = Q & -Q
                order.append(lsb.bit_length() - 1)
                colours.append(colour)
                rest ^= lsb
                Q &= ~A[order[-1]]
                Q &= ~lsb
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best[0]:
                return
            v = order[i]
            new_p = P & A[v]
            if new_p:
                expand(depth + 1, new_p)
            elif depth + 1 > best[0]:
                best[0] = depth + 1
            P ^= 1 << v

    expand(0, (1 << n) - 1)
    return best[0]


def solve_one(n, adj, edges):
    if edges == 0:
        return 0
    if edges * 4 >= n * 5:
        full = (1 << n) - 1
        cadj = [full ^ adj[v] ^ (1 << v) for v in range(n)]
        return n - max_clique(cadj, n)
    alive = 0
    for v in range(n):
        if adj[v]:
            alive |= 1 << v
    return cover_size(adj, alive)


def main():
    names = os.listdir('/input')
    name = names[0]
    with open('/input/' + name, 'rb') as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        edges = 0
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if not (adj[u] >> v) & 1:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
                edges += 1
        out.append(str(solve_one(n, adj, edges)))
    with open('/output/' + name[:-3] + '.out', 'w') as fh:
        fh.write('\n'.join(out) + '\n')


if __name__ == '__main__':
    main()
