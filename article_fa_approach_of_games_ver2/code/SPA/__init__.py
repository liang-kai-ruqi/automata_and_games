"""
SPA 包：半线性自动机（semi-linear / Parikh automaton）。

把 WCA（单计数器、符号验收）升级为"半线性自动机"：语言是
    ∪_i { w : 正则条件 R_i 接受 w 且 counter(w) ∈ S_i }，
其中 S_i 是 Z 上的半线性集（有限个区间并，用 SemiLinear 表示），
counter 由共享的预算自动机累加（budget-race 的预算 Σ f）。

关键性质（比 WCA 强）：
    * next（前驱）封闭：next = ∪(shift(d·Δ) ∩ 含堆 h)；
    * 半线性集上的并/交/补/空性/包含都可判定（= Presburger）。
本包实现 1 维半线性集（Z 上区间并）及其运算，因为 budget-race 的
预算 Σ f 连续（gcd=1，无空洞）。

SPA 对象可以绑定一个共享的预算自动机 budget。绑定时，is_empty（以及
is_subset_of）会精确判定“是否存在一个词，其正则条件被满足且该词在预算自动机
上的计数属于给定半线性集”；未绑定时仍按“正则条件 × 自由预算坐标”的乘积语义
精确判定。
"""
from math import inf as _INF
from collections import defaultdict
from itertools import combinations

try:
    import z3
except ImportError:  # pragma: no cover - z3 is optional until an exact
    z3 = None        # weighted-emptiness query actually needs it

NEG, POS = -_INF, _INF


class SemiLinear:
    """Z 上的一维半线性集：有限个不相交闭区间 [lo, hi] 的并。

    lo、hi 为整数或 NEG/POS（±∞）。
    """

    __slots__ = ("intervals",)

    def __init__(self, intervals=None):
        self.intervals = []  # 有序、不相交的 [(lo, hi), ...]
        if intervals:
            for lo, hi in intervals:
                self.add(lo, hi)

    def add(self, lo, hi):
        lo = NEG if lo is None else lo
        hi = POS if hi is None else hi
        if lo > hi:
            return
        merged = []
        for (l, h) in self.intervals:
            if hi + 1 >= l and h + 1 >= lo:  # 相交或相邻
                lo = min(lo, l)
                hi = max(hi, h)
            else:
                merged.append((l, h))
        merged.append((lo, hi))
        merged.sort(key=lambda x: x[0])
        self.intervals = merged

    def copy(self):
        return SemiLinear(list(self.intervals))

    def shift(self, k):
        return SemiLinear([(lo + k, hi + k) for (lo, hi) in self.intervals])

    def union(self, other):
        m = self.copy()
        for (lo, hi) in other.intervals:
            m.add(lo, hi)
        return m

    def intersect(self, other):
        res = SemiLinear()
        for (l1, h1) in self.intervals:
            for (l2, h2) in other.intervals:
                lo = max(l1, l2)
                hi = min(h1, h2)
                if lo <= hi:
                    res.add(lo, hi)
        return res

    def complement(self):
        res = SemiLinear()
        cur = NEG
        for (lo, hi) in self.intervals:
            if cur < lo:
                res.add(cur, lo - 1)
            cur = hi + 1
        if cur < POS:
            res.add(cur, POS)
        return res

    def is_empty(self):
        return len(self.intervals) == 0

    def contains(self, x):
        return any(lo <= x <= hi for (lo, hi) in self.intervals)

    def is_subset_of(self, other):
        return self.intersect(other.complement()).is_empty()

    def __eq__(self, other):
        return self.is_subset_of(other) and other.is_subset_of(self)

    def __repr__(self):
        def fmt(v):
            return "-∞" if v == NEG else ("+∞" if v == POS else str(v))
        return "[" + " ∪ ".join(f"[{fmt(lo)}, {fmt(hi)}]" for (lo, hi) in self.intervals) + "]"


def all_ints():
    return SemiLinear([(NEG, POS)])


def pos():
    return SemiLinear([(1, POS)])


def nonneg():
    return SemiLinear([(0, POS)])


def neg():
    return SemiLinear([(NEG, -1)])


def nonpos():
    return SemiLinear([(NEG, 0)])


class SPA:
    """半线性自动机：有限个 (正则条件, SemiLinear) 的并。

    piece = (regular, sl)，regular 为 None（全词）或权重 0 的 wca（正则限制），
    sl 为 SemiLinear。语言 = ∪ {w : regular 接受 w 且 counter(w) ∈ sl}。
    """

    def __init__(self, pieces=None, budget=None):
        self.pieces = list(pieces) if pieces else []
        # budget: 可选的共享 WCA；若给出，piece 的计数器为该 WCA 的出最终计数。
        # None 表示保持“正则条件 × 自由预算坐标”的旧乘积语义。
        self.budget = budget

    def union(self, other):
        return SPA(self.pieces + other.pieces,
                   budget=_merge_budgets(self.budget, other.budget))

    def intersect(self, other):
        res = SPA()
        budget = _merge_budgets(self.budget, other.budget)
        for (r1, s1) in self.pieces:
            for (r2, s2) in other.pieces:
                if r1 is None:
                    r = r2
                elif r2 is None:
                    r = r1
                else:
                    r = _intersect_regular(r1, r2)
                res.pieces.append((r, s1.intersect(s2)))
        res.budget = budget
        return res

    def complement(self):
        """补集（De Morgan 展开；piece 数可能指数增长）。"""
        if not self.pieces:
            return SPA([(None, all_ints())], budget=self.budget)
        result = [(None, all_ints())]  # 全集（交的恒等元）
        for (r, s) in self.pieces:
            # ¬(r ∩ s) = ¬r ∪ ¬s（r=None 时 ¬r=∅ 舍去）
            piece_comp = []
            if r is not None:
                piece_comp.append((_complement_regular(r), all_ints()))
            piece_comp.append((None, s.complement()))
            new_result = []
            for (ar, as_) in result:
                for (br, bs) in piece_comp:
                    new_result.append((_combine_regular(ar, br), as_.intersect(bs)))
            result = new_result
        return SPA(result, budget=self.budget)

    def accepts(self, word, budget):
        """成员判定。budget 为外部给出的计数器值。

        若对象绑定了 budget WCA，也可以调用 accepts_word() 自动计算计数。
        regular 部分按“有限自动机的状态图”解释：权重与自身接受条件不参与
        正则判定（权重只属于共享预算计数器）。
        """
        for (r, s) in self.pieces:
            if (r is None or _regular_accepts(r, word)) and s.contains(budget):
                return True
        return False

    def accepts_word(self, word):
        """用绑定的预算 WCA 自动计算计数器并判定成员。"""
        if self.budget is None:
            raise ValueError("SPA 未绑定预算自动机；请使用 accepts(word, budget)")
        value = self.budget.weight(word)
        if value is None:
            return False
        return self.accepts(word, value)

    def is_empty(self):
        """精确空性判定。

        未绑定 budget 时，piece (r,s) 表示乘积集合 L(r) × S，存在性等价于
        L(r) 与 S 都非空（与旧语义一致）。

        绑定了 budget 时，判定的是：
            ∃ w: L(r) 接受 w 且 budget.weight(w) ∈ S
        对每个 piece 用“正则自动机 × 预算 WCA”的加权路径集合
        （Z 上的半线性集）与 S 求交；这是精确判定，不再忽略计数约束。
        """
        if self.budget is None:
            for (r, s) in self.pieces:
                if s.is_empty():
                    continue
                if r is None or not r.is_empty():
                    return False
            return True

        for (r, s) in self.pieces:
            if s.is_empty():
                continue
            if _piece_nonempty_with_budget(r, s, self.budget):
                return False
        return True

    def _budget_piece_nonempty(self, piece):
        """兼容旧接口：在绑定预算下判断单个 piece 是否可实现。"""
        if self.budget is None:
            r, s = piece
            return (not s.is_empty()) and (r is None or not r.is_empty())
        return _piece_nonempty_with_budget(piece[0], piece[1], self.budget)

    def is_empty_approx(self):
        """返回原来的乘积语义判定。

        这是“忽略预算计数与词之间关联”的保守判定，只保留作调试对照。
        """
        for (r, s) in self.pieces:
            if s.is_empty():
                continue
            if r is None or not r.is_empty():
                return False
        return True

    def is_subset_of(self, other):
        return self.intersect(other.complement()).is_empty()

    def __repr__(self):
        parts = []
        for (r, s) in self.pieces:
            rn = "all" if r is None else getattr(r, "name", "?")
            parts.append(f"({rn} ∩ {s})")
        return "SPA[" + " ∪ ".join(parts) + "]"


def _combine_regular(r1, r2):
    if r1 is None:
        return r2
    if r2 is None:
        return r1
    return _intersect_regular(r1, r2)


def _intersect_regular(r1, r2):
    """两个权重 0 的 wca 的正则交（积构造，权重相加=0）。"""
    from WCA import wca
    m = wca(charas=sorted(set(r1.charas) | set(r2.charas)),
            condition=frozenset({0, 1, -1}), name=f"({r1.name}&{r2.name})")
    states = [(a, b) for a in r1.states for b in r2.states]
    m.states = states
    m.init_states = {(a, b) for a in r1.init_states for b in r2.init_states}
    m.final_states = {(a, b) for a in r1.final_states for b in r2.final_states}
    for (st, sy), succs in r1.trans_map.items():
        for (n1, w1) in succs:
            for b in r2.states:
                for (n2, w2) in r2.trans_map.get((b, sy), ()):
                    m.add_trans((st, b), sy, w1 + w2, (n1, n2))
    return m


def _complement_regular(r):
    """权重 0 的确定性 wca 的正则补（终态取反）。"""
    if not r.is_deterministic():
        raise NotImplementedError("正则补需确定性 wca")
    from WCA import wca
    m = r.copy(name=f"~{r.name}")
    m.final_states = set(r.states) - set(r.final_states)
    return m


# ==================== 精确加权空性判定 ====================
#
# 一个绑定预算自动机的 SPA 判定的是
#     ∃ w : w ∈ L(R) 且 budget.weight(w) ∈ S.
# 把 R 与 budget 的乘积看成有限加权图，所有从初始到终态的路径权值构成 Z 上
# 的半线性集（有限个线性集之并）。下面的小 semiring 用
#     union, Minkowski sum, Kleene star
# 做状态消去，得到这个权值集；最后与 S 的各区间用 Presburger/整数线性算术求交。


def _merge_budgets(a, b):
    if a is None:
        return b
    if b is None:
        return a
    if a is not b:
        raise ValueError("SPA 运算要求各对象绑定同一个 budget WCA")
    return a


def _regular_accepts(r, word):
    """把 WCA 当作纯 NFA：只看状态图/终态，忽略权重和它自己的 condition。"""
    if r is None:
        return True
    return r.accepts(word, condition=frozenset({-1, 0, 1}))


def _lin(base, periods):
    ps = tuple(sorted({int(p) for p in periods if int(p) != 0}))
    return (int(base), ps)


def _semiring_union(a, b):
    return sorted(set(a) | set(b))


def _semiring_sum(a, b):
    out = set()
    for b1, p1 in a:
        s1 = set(p1)
        for b2, p2 in b:
            out.add((b1 + b2, tuple(sorted(s1 | set(p2)))))
    return sorted(out)


def _semiring_star(a):
    """半线性集的 Kleene 星，乘积为 Minkowski 和。"""
    items = sorted({x for x in a if x != (0, ())})
    if not items:
        return [(0, ())]
    # 星中的非零因子使用若干类型；设实际出现的类型集合为 T。
    # 每个 i∈T 至少贡献一次 base_i，额外的因子贡献 base_i 或 period。
    out = {(0, ())}
    for r in range(1, len(items) + 1):
        for idx in combinations(range(len(items)), r):
            bases = [items[i][0] for i in idx]
            periods = set()
            for i in idx:
                periods.update(items[i][1])
            periods.update(bases)
            out.add((sum(bases), tuple(sorted(periods))))
    return sorted(out)


def _add_edge(edges, u, v, w):
    edges.setdefault((u, v), set()).add(int(w))


def _filter_useful(states, init, final, edges):
    if not states or not init or not final:
        return set(), set(), set(), {}
    fwd = defaultdict(list)
    rev = defaultdict(list)
    for (u, v) in edges:
        fwd[u].append(v)
        rev[v].append(u)
    reach = set(init)
    stack = list(init)
    while stack:
        u = stack.pop()
        for v in fwd.get(u, ()):
            if v not in reach:
                reach.add(v)
                stack.append(v)
    coreach = set(final)
    stack = list(final)
    while stack:
        v = stack.pop()
        for u in rev.get(v, ()):
            if u not in coreach:
                coreach.add(u)
                stack.append(u)
    useful = reach & coreach
    if not useful:
        return set(), set(), set(), {}
    e2 = {key: ws for key, ws in edges.items()
          if key[0] in useful and key[1] in useful}
    return useful, init & useful, final & useful, e2


def _weighted_product(regular, budget):
    """正则条件 regular（忽略其权重/条件，仅看状态图）与预算 WCA 的乘积。

    返回 states, init, final, edges，其中 edges[(u,v)] 是整数权值集合。
    正则条件中的 epsilon 与预算中的 epsilon 异步地保留在乘积图中。
    """
    from WCA import EPS

    if regular is None:
        states = set(budget.states)
        init = set(budget.init_states)
        final = set(budget.final_states)
        edges = {}
        for (u, _sym), succs in budget.trans_map.items():
            for v, w in succs:
                _add_edge(edges, u, v, w)
        states |= init | final
        for u, v in edges:
            states.add(u)
            states.add(v)
        return _filter_useful(states, init, final, edges)

    states = {(ru, rb) for ru in regular.states for rb in budget.states}
    init = {(ru, rb) for ru in regular.init_states
            for rb in budget.init_states}
    final = {(ru, rb) for ru in regular.final_states
             for rb in budget.final_states}
    edges = {}

    # 同步读入符号（正则权重忽略，预算权重保留）。
    for (ru, sym), rsuccs in regular.trans_map.items():
        if sym == EPS:
            continue
        for rb in budget.states:
            for rb2, w in budget.trans_map.get((rb, sym), ()):
                for ru2, _rw in rsuccs:
                    _add_edge(edges, (ru, rb), (ru2, rb2), w)

    # 正则侧的 epsilon：预算状态不变。
    for (ru, sym), rsuccs in regular.trans_map.items():
        if sym != EPS:
            continue
        for ru2, _rw in rsuccs:
            for rb in budget.states:
                _add_edge(edges, (ru, rb), (ru2, rb), 0)

    # 预算侧的 epsilon：正则状态不变。
    for (rb, sym), bsuccs in budget.trans_map.items():
        if sym != EPS:
            continue
        for rb2, w in bsuccs:
            for ru in regular.states:
                _add_edge(edges, (ru, rb), (ru, rb2), w)

    states |= init | final
    for u, v in edges:
        states.add(u)
        states.add(v)
    return _filter_useful(states, init, final, edges)


def _path_weight_semilinear(states, init, final, edges):
    """有限加权图中初始到终态的所有路径权值（Z 上半线性集）。"""
    if not states or not init or not final:
        return []
    s0 = object()
    t0 = object()
    E = defaultdict(list)
    for (u, v), ws in edges.items():
        E[(u, v)] = _semiring_union(E[(u, v)],
                                    [(w, ()) for w in ws])
    for u in init:
        E[(s0, u)] = _semiring_union(E[(s0, u)], [(0, ())])
    for u in final:
        E[(u, t0)] = _semiring_union(E[(u, t0)], [(0, ())])

    active = set(states) | {s0, t0}
    order = sorted(states, key=str)
    for q in order:
        if q not in active:
            continue
        loop = _semiring_star(E.get((q, q), []))
        incoming = [(i, E[(i, q)]) for i in list(active)
                    if i != q and E.get((i, q))]
        outgoing = [(j, E[(q, j)]) for j in list(active)
                    if j != q and E.get((q, j))]
        for i, eiq in incoming:
            for j, eqj in outgoing:
                add = _semiring_sum(_semiring_sum(eiq, loop), eqj)
                E[(i, j)] = _semiring_union(E.get((i, j), []), add)
        for key in [key for key in E if q in key]:
            del E[key]
        active.remove(q)
    return E.get((s0, t0), [])


def _linear_hits_interval(base, periods, lo, hi):
    if not periods:
        return ((lo == NEG or base >= lo) and
                (hi == POS or base <= hi))
    if z3 is None:
        raise ImportError(
            "SPA 的精确加权空性判定需要安装 z3-solver（pip install z3-solver）")
    nvars = [z3.Int(f"s{n}") for n in range(len(periods))]
    expr = z3.IntVal(base)
    for nv, p in zip(nvars, periods):
        expr = expr + nv * p
    solver = z3.Solver()
    for nv in nvars:
        solver.add(nv >= 0)
    if lo != NEG:
        solver.add(expr >= lo)
    if hi != POS:
        solver.add(expr <= hi)
    return solver.check() == z3.sat


def _semilinear_hits_intervals(weight_set, semilinear):
    for base, periods in weight_set:
        for lo, hi in semilinear.intervals:
            if _linear_hits_interval(base, periods, lo, hi):
                return True
    return False


def _piece_nonempty_with_budget(regular, semilinear, budget):
    states, init, final, edges = _weighted_product(regular, budget)
    weight_set = _path_weight_semilinear(states, init, final, edges)
    if not weight_set:
        return False
    return _semilinear_hits_intervals(weight_set, semilinear)


# ==================== n 维半线性集（多计数器 / Parikh） ====================

class LinearSet:
    """ℤ^k 中的线性集：{ b + Σ n_i·p_i : n_i ∈ N }。

    base 为 k 维向量，periods 为若干 k 维向量。
    """

    __slots__ = ("dim", "base", "periods")

    def __init__(self, base, periods=()):
        self.dim = len(base)
        self.base = tuple(base)
        self.periods = [tuple(p) for p in periods]

    def contains(self, x):
        """判断 x ∈ {b + Σ n_i p_i}（半群成员判定）。"""
        x = tuple(x)
        if len(x) != self.dim:
            return False
        target = tuple(x[i] - self.base[i] for i in range(self.dim))
        if all(t == 0 for t in target):
            return True
        # BFS：从 target 反向减 periods 回到 0（L1 范数有界）
        seen = set()
        stack = [target]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            if all(c == 0 for c in cur):
                return True
            for p in self.periods:
                nxt = tuple(cur[i] - p[i] for i in range(self.dim))
                # 只减"朝 0 方向"的（L1 范数不增）
                if sum(abs(v) for v in nxt) <= sum(abs(v) for v in cur) and nxt not in seen:
                    stack.append(nxt)
        return False

    def shift(self, v):
        return LinearSet(tuple(self.base[i] + v[i] for i in range(self.dim)), self.periods)

    def __repr__(self):
        return f"LinearSet({self.base}; {self.periods})"


class MultiSemiLinear:
    """n 维半线性集：有限个 LinearSet 的并。"""

    def __init__(self, sets=None):
        self.sets = list(sets) if sets else []

    def union(self, other):
        return MultiSemiLinear(self.sets + other.sets)

    def contains(self, x):
        return any(s.contains(x) for s in self.sets)

    def is_empty(self):
        return len(self.sets) == 0

    def __repr__(self):
        return "MSL[" + " ∪ ".join(repr(s) for s in self.sets) + "]"
