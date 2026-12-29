from collections import defaultdict, deque
import heapq
import sys
import time


class MinCostFlow:
    __slots__ = ("n", "g")

    def __init__(self, n: int) -> None:
        self.n = n
        self.g: list[list[list[int]]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: int, cost: int) -> tuple[int, int]:
        iu = len(self.g[u])
        iv = len(self.g[v])
        self.g[u].append([v, cap, cost, iv])
        self.g[v].append([u, 0, -cost, iu])
        return u, iu

    def min_cost_flow(self, s: int, t: int, max_f: int) -> tuple[int, int]:
        n = self.n
        g = self.g
        pot = [0] * n
        flow = 0
        cost = 0
        inf = 10**18

        while flow < max_f:
            dist = [inf] * n
            prev_v = [-1] * n
            prev_e = [-1] * n
            dist[s] = 0
            pq: list[tuple[int, int]] = [(0, s)]

            while pq:
                d, v = heapq.heappop(pq)
                if d != dist[v]:
                    continue
                pv = pot[v]
                for ei, e in enumerate(g[v]):
                    if e[1] > 0:
                        to = e[0]
                        nd = d + e[2] + pv - pot[to]
                        if nd < dist[to]:
                            dist[to] = nd
                            prev_v[to] = v
                            prev_e[to] = ei
                            heapq.heappush(pq, (nd, to))

            if dist[t] == inf:
                break

            for i in range(n):
                if dist[i] < inf:
                    pot[i] += dist[i]

            d = max_f - flow
            v = t
            while v != s:
                pv = prev_v[v]
                pe = prev_e[v]
                c = g[pv][pe][1]
                if c < d:
                    d = c
                v = pv

            flow += d
            cost += d * pot[t]
            v = t
            while v != s:
                pv = prev_v[v]
                pe = prev_e[v]
                e = g[pv][pe]
                e[1] -= d
                g[v][e[3]][1] += d
                v = pv

        return flow, cost


def load_pieces(path: str) -> list[str]:
    pieces: list[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            s = raw.strip()
            if not s:
                continue
            if not s.isdigit() or len(s) < 2:
                raise ValueError(
                    f"Некоректний фрагмент у рядку {line_no}: {s!r} "
                    "(очікується щонайменше 2 цифри)."
                )
            pieces.append(s)
    return pieces


def build_sequence(pieces: list[str], edge_order: list[int]) -> str:
    if not edge_order:
        return ""
    parts = [pieces[edge_order[0]]]
    for idx in edge_order[1:]:
        parts.append(pieces[idx][2:])
    return "".join(parts)


def verify_solution(pieces: list[str], edge_order: list[int], sequence: str) -> None:
    if len(set(edge_order)) != len(edge_order):
        raise RuntimeError("Помилка валідації: фрагмент використано більше 1 разу.")
    for i in range(len(edge_order)):
        idx = edge_order[i]
        if idx < 0 or idx >= len(pieces):
            raise RuntimeError(f"Помилка валідації: некоректний індекс {idx}.")
        if i > 0:
            prev_idx = edge_order[i - 1]
            if pieces[prev_idx][-2:] != pieces[idx][:2]:
                raise RuntimeError(
                    f"Помилка валідації: несумісні фрагменти "
                    f"{pieces[prev_idx]} -> {pieces[idx]}."
                )
    if build_sequence(pieces, edge_order) != sequence:
        raise RuntimeError("Помилка валідації: склеєний рядок не збігається з індексами.")


def solve_puzzle(pieces: list[str]) -> tuple[list[int], str]:
    n = len(pieces)
    if n == 0:
        return [], ""

    sys.setrecursionlimit(max(10000, n * 2 + 500))

    # Відображення 2-цифрових префіксів/суфіксів у цілі індекси вершин
    node_to_id: dict[str, int] = {}

    def get_node_id(s: str) -> int:
        nid = node_to_id.get(s)
        if nid is None:
            nid = len(node_to_id)
            node_to_id[s] = nid
        return nid

    edge_from: list[int] = []
    edge_to: list[int] = []
    piece_w: list[int] = []
    for p in pieces:
        edge_from.append(get_node_id(p[:2]))
        edge_to.append(get_node_id(p[-2:]))
        piece_w.append(len(p) - 2)

    num_nodes = len(node_to_id)
    pair_edges: list[dict[int, list[tuple[int, int]]]] = [{} for _ in range(num_nodes)]
    loops: list[list[int]] = [[] for _ in range(num_nodes)]
    loop_w: list[int] = [0] * num_nodes
    non_loop_weights: set[int] = set()

    for i in range(n):
        u, v, w = edge_from[i], edge_to[i], piece_w[i]
        if u == v:
            loops[u].append(i)
            loop_w[u] += w
        else:
            lst = pair_edges[u].get(v)
            if lst is None:
                lst = []
                pair_edges[u][v] = lst
            lst.append((w, i))
            non_loop_weights.add(w)

    for u in range(num_nodes):
        for lst in pair_edges[u].values():
            lst.sort()

    if len(non_loop_weights) == 1:
        uniform_w: int | None = next(iter(non_loop_weights))
    elif len(non_loop_weights) == 0:
        uniform_w = 0
    else:
        uniform_w = None

    loop_used = [False] * num_nodes
    cur_edges: list[int] = []
    best_w = 0
    best_cnt = 0
    best_edges: list[int] = []
    memo_ub: dict[tuple, tuple[int, int]] = {}
    max_memo_size = 500_000

    def get_reachable(start_u: int) -> list[int]:
        visited = {start_u}
        q = deque([start_u])
        while q:
            x = q.popleft()
            for y, lst in pair_edges[x].items():
                if lst and y not in visited:
                    visited.add(y)
                    q.append(y)
        return list(visited)

    def make_state_key(u: int, reachable: list[int]) -> tuple:
        edge_state = []
        for x in sorted(reachable):
            pe = pair_edges[x]
            for y in sorted(pe):
                lst = pe[y]
                if lst:
                    if uniform_w is not None:
                        edge_state.append((x, y, len(lst)))
                    else:
                        edge_state.append((x, y, tuple(w for w, _ in lst)))
        loop_state = tuple(
            v for v in sorted(reachable) if not loop_used[v] and loops[v]
        )
        return (u, tuple(edge_state), loop_state)

    def mcf_bound_and_lower(
        start_u: int, reachable: list[int]
    ) -> tuple[int, int, list[int]]:

        ub_loop_w = 0
        ub_loop_cnt = 0
        for v in reachable:
            if not loop_used[v] and loops[v]:
                ub_loop_w += loop_w[v]
                ub_loop_cnt += len(loops[v])

        total_edges = 0
        for x in reachable:
            for lst in pair_edges[x].values():
                if lst:
                    total_edges += len(lst)

        if total_edges == 0:
            return ub_loop_w, ub_loop_cnt, []

        k = len(reachable)
        local_id = {v: i for i, v in enumerate(reachable)}
        any_t = k
        s_flow = k + 1
        t_flow = k + 2
        mcf = MinCostFlow(k + 3)
        excess = [0] * k
        total_w = 0
        scale = total_edges + 1
        edge_records: list[
            tuple[int, int, list[tuple[int, int]], int, int, int, int]
        ] = []

        for x in reachable:
            lx = local_id[x]
            for y, lst in pair_edges[x].items():
                if not lst:
                    continue
                ly = local_id[y]
                cnt = len(lst)
                excess[lx] -= cnt
                excess[ly] += cnt

                if uniform_w is not None:
                    rv, ri = mcf.add_edge(ly, lx, cnt, 1)
                    edge_records.append((x, y, lst, 0, cnt, rv, ri))
                    total_w += cnt * uniform_w
                else:
                    i = 0
                    while i < cnt:
                        w = lst[i][0]
                        j = i + 1
                        while j < cnt and lst[j][0] == w:
                            j += 1
                        gc = j - i
                        rv, ri = mcf.add_edge(ly, lx, gc, w * scale + 1)
                        edge_records.append((x, y, lst, i, gc, rv, ri))
                        total_w += w * gc
                        i = j

        for lv in range(k):
            mcf.add_edge(lv, any_t, 1, 0)
        mcf.add_edge(any_t, local_id[start_u], 1, 0)

        total_supply = 0
        for lv in range(k):
            ex = excess[lv]
            if ex > 0:
                mcf.add_edge(s_flow, lv, ex, 0)
                total_supply += ex
            elif ex < 0:
                mcf.add_edge(lv, t_flow, -ex, 0)

        if total_supply > 0:
            _, min_cost = mcf.min_cost_flow(s_flow, t_flow, total_supply)
        else:
            min_cost = 0

        if uniform_w is not None:
            ub_edge_cnt = total_edges - min_cost
            ub_edge_w = ub_edge_cnt * uniform_w
        else:
            ub_edge_w = total_w - (min_cost // scale)
            ub_edge_cnt = total_edges - (min_cost % scale)

        # Побудова валідного ланцюга зі збережених ребер (компонента start_u)
        kept_adj: dict[int, list[int]] = defaultdict(list)
        for x, _, lst, s_pos, gc, rv, ri in edge_records:
            kept = mcf.g[rv][ri][1]
            if kept > 0:
                if uniform_w is not None:
                    for pos in range(gc - kept, gc):
                        kept_adj[x].append(lst[pos][1])
                else:
                    for pos in range(s_pos, s_pos + kept):
                        kept_adj[x].append(lst[pos][1])

        stack: list[tuple[int, int | None]] = [(start_u, None)]
        edge_order: list[int] = []
        while stack:
            cur_node, inc_edge = stack[-1]
            out_list = kept_adj.get(cur_node)
            if out_list:
                e_idx = out_list.pop()
                stack.append((edge_to[e_idx], e_idx))
            else:
                stack.pop()
                if inc_edge is not None:
                    edge_order.append(inc_edge)
        edge_order.reverse()

        cand_suffix: list[int] = []
        seen_loops: set[int] = set()
        for e_idx in edge_order:
            cand_suffix.append(e_idx)
            nxt_node = edge_to[e_idx]
            if (
                not loop_used[nxt_node]
                and nxt_node not in seen_loops
                and loops[nxt_node]
            ):
                seen_loops.add(nxt_node)
                cand_suffix.extend(loops[nxt_node])

        return ub_edge_w + ub_loop_w, ub_edge_cnt + ub_loop_cnt, cand_suffix

    def out_deg(v: int) -> int:
        total = 0
        for lst in pair_edges[v].values():
            if lst:
                total += len(lst)
        return total

    def dfs(u: int, cur_w: int, cur_cnt: int, depth: int) -> None:
        nonlocal best_w, best_cnt, best_edges

        added_loops = 0
        if not loop_used[u] and loops[u]:
            loop_used[u] = True
            cur_edges.extend(loops[u])
            added_loops = len(loops[u])
            cur_w += loop_w[u]
            cur_cnt += added_loops

        try:
            if (cur_w, cur_cnt) > (best_w, best_cnt):
                best_w = cur_w
                best_cnt = cur_cnt
                best_edges = cur_edges.copy()

            candidates = [v for v, lst in pair_edges[u].items() if lst]
            if not candidates:
                return

            # Якщо хід єдиний — одразу йдемо далі без зайвих обчислень меж
            if len(candidates) == 1 and depth > 0:
                v = candidates[0]
                w, p_idx = pair_edges[u][v].pop()
                cur_edges.append(p_idx)
                try:
                    dfs(v, cur_w + w, cur_cnt + 1, depth + 1)
                finally:
                    cur_edges.pop()
                    pair_edges[u][v].append((w, p_idx))
                return

            reachable = get_reachable(u)
            key = make_state_key(u, reachable)
            prev_ub = memo_ub.get(key)
            if prev_ub is not None:
                if (cur_w + prev_ub[0], cur_cnt + prev_ub[1]) <= (best_w, best_cnt):
                    return

            ub_w, ub_cnt, cand_suffix = mcf_bound_and_lower(u, reachable)

            if cand_suffix:
                cand_w = cur_w + sum(piece_w[i] for i in cand_suffix)
                cand_cnt = cur_cnt + len(cand_suffix)
                if (cand_w, cand_cnt) > (best_w, best_cnt):
                    best_w = cand_w
                    best_cnt = cand_cnt
                    best_edges = cur_edges + cand_suffix

            eff_ub = (ub_w, ub_cnt)
            if prev_ub is not None and prev_ub < eff_ub:
                eff_ub = prev_ub
            if key in memo_ub or len(memo_ub) < max_memo_size:
                memo_ub[key] = eff_ub

            if (cur_w + eff_ub[0], cur_cnt + eff_ub[1]) <= (best_w, best_cnt):
                return

            preferred_v = edge_to[cand_suffix[0]] if cand_suffix else -1
            candidates.sort(
                key=lambda v: (
                    0 if v == preferred_v else 1,
                    1 if out_deg(v) == 0 else 0,
                    out_deg(v),
                )
            )

            for v in candidates:
                w, p_idx = pair_edges[u][v].pop()
                cur_edges.append(p_idx)
                try:
                    dfs(v, cur_w + w, cur_cnt + 1, depth + 1)
                finally:
                    cur_edges.pop()
                    pair_edges[u][v].append((w, p_idx))

                if (cur_w + eff_ub[0], cur_cnt + eff_ub[1]) <= (best_w, best_cnt):
                    break

            end_need = (best_w - cur_w, best_cnt - cur_cnt)
            if end_need < eff_ub:
                if key in memo_ub or len(memo_ub) < max_memo_size:
                    memo_ub[key] = end_need
        finally:
            if added_loops:
                del cur_edges[-added_loops:]
                loop_used[u] = False

    start_nodes = [u for u in range(num_nodes) if pair_edges[u] or loops[u]]
    scored_starts: list[tuple[int, int, int]] = []
    for u in start_nodes:
        lw = loop_w[u] if loops[u] else 0
        lc = len(loops[u]) if loops[u] else 0
        if loops[u]:
            loop_used[u] = True
        reachable = get_reachable(u)
        ub_w, ub_cnt, cand_suffix = mcf_bound_and_lower(u, reachable)
        if loops[u]:
            loop_used[u] = False

        cand_w = 2 + lw + sum(piece_w[i] for i in cand_suffix)
        cand_cnt = lc + len(cand_suffix)
        if (cand_w, cand_cnt) > (best_w, best_cnt):
            best_w = cand_w
            best_cnt = cand_cnt
            best_edges = loops[u] + cand_suffix

        scored_starts.append((2 + lw + ub_w, lc + ub_cnt, u))

    scored_starts.sort(key=lambda x: (x[0], x[1]), reverse=True)

    for total_ub_w, total_ub_cnt, u in scored_starts:
        if (total_ub_w, total_ub_cnt) <= (best_w, best_cnt):
            break
        dfs(u, 2, 0, 0)

    return best_edges, build_sequence(pieces, best_edges)


def main() -> None:
    input_path = sys.argv[1] if len(sys.argv) > 1 else "source.txt"
    t0 = time.monotonic()

    pieces = load_pieces(input_path)
    input_chars = sum(len(p) for p in pieces)

    edge_order, sequence = solve_puzzle(pieces)
    verify_solution(pieces, edge_order, sequence)

    with open("result.txt", "w", encoding="utf-8") as f:
        f.write(sequence + "\n")

    elapsed = time.monotonic() - t0
    print(f"Elapsed: {elapsed:.3f}s")
    print(f"Total pieces: {len(pieces)}")
    print(f"Input total chars: {input_chars}")
    print(f"Longest chain length (pieces): {len(edge_order)}")
    print(f"Result total chars: {len(sequence)}")
    print("Verification: OK")
    print("Saved to result.txt")


if __name__ == "__main__":
    main()