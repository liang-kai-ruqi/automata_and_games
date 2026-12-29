"""
WCA 包：带权计数器自动机（weighted counter automaton）——即"盲单计数器自动机"。

模型
----
一个有限状态自动机外加一个取值于整数 Z 的**盲**计数器。每条转换在读符号的同时把
计数器加上一个整数**权重**（权重可依赖当前状态，故称"带权"）；运行过程中计数器
**不被测试**（盲），仅在读完整个词后按计数器的符号/是否为零判定接受。

转换形如  (状态, 符号) -> {(下一状态, 权重)}，权重 ∈ Z。
计数器初值 0；配置 (状态, 计数)；接受条件为计数符号集合
condition ⊆ {0, 1, -1}（0=零、1=正、-1=负）。

与 OCA 的区别
------------
- OCA：计数器取值 N，只能 ±1（单位步），运行中可**测零** → 顺序敏感；
- WCA：计数器取值 Z，任意整数权重（状态相关），**盲** → 交换/计数敏感。

二者不可比：OCA 认 {aⁿbⁿ}（顺序）但认不了 {2#a=#b}（权重）；WCA 反之。

识别能力：计数语言（Parikh 像为半线性集）。空性/包含/等价均可判定（归约 Presburger
算术），对并/交/补（及布尔组合）封闭——这些性质均优于 OCA。

budget-race 构造
----------------
budget-race 结局 = sign(Σ f(h)·n_h)，P 位置 = {Σ f(h)·n_h = 0}。预算 f(h) 是
"终极线性周期"函数：存在 h0 与整数 a,b,d 使 f(h) = ⌊(a·h+b)/d⌋ 对 h ≥ h0 成立。
此时在字母表 {o, x} 上（词形  x o^{h1} x o^{h2} x ... o^{hn} x ）可由本包构造：

    from_linear_floor(a, b, d, condition)  —— 纯线性周期 f(h)=⌊(a·h+b)/d⌋（h0=1）；
    from_budget(f, condition)               —— 从预算表 f 检测 (h0,a,b,d) 并构造。

构造原理：计数器累加分子  a·#o + Σ(b - r_i)，其中 r_i = (a·h_i + b) mod d。
该分子 = d·Σ f(h_i)，故符号/零与预算一致（d > 0）。

本包实现了一组与 FA 衔接的运算；判定问题（空性等）归约到整数可达性（半线性）。
"""
from collections import deque

EPS = None
"""ε-转换的符号"""

# ---- 计数器验收条件：计数符号集合（0=零 / 1=正 / -1=负） ----
COND_ZERO = frozenset({0})
COND_POS = frozenset({1})
COND_NEG = frozenset({-1})
COND_ANY = frozenset({0, 1, -1})
COND_NONZERO = frozenset({1, -1})
"""常用验收条件：=0 / >0 / <0 / 任意 / ≠0"""

ALL_SIGNS = frozenset({0, 1, -1})

COND_NAMES = {
    frozenset({0}): "=0",
    frozenset({1}): ">0",
    frozenset({-1}): "<0",
    frozenset({1, -1}): "≠0",
    frozenset({0, 1}): "≥0",
    frozenset({0, -1}): "≤0",
    frozenset({0, 1, -1}): "any",
}


def _sign(c):
    """整数 c 的符号：0/1/-1。"""
    return 0 if c == 0 else (1 if c > 0 else -1)


def cond_name(condition):
    return COND_NAMES.get(frozenset(condition), str(sorted(condition)))


class wca:
    """带权计数器自动机（盲单计数器自动机）。结构与 FA.nfa 相似，但转换带整数权重。"""

    charas: list
    states: list
    init_states: set
    final_states: set
    trans_map: dict
    condition: frozenset
    name: str

    def __init__(self, trans_map=None, charas=None, states=None,
                 init_states=None, final_states=None, condition=COND_ZERO,
                 name="B"):
        # trans_map: dict[(state, symb) -> set[(next_state, weight)]]
        self.trans_map = {}
        if trans_map:
            for key, succs in trans_map.items():
                self.trans_map[key] = set(succs)

        if charas is None:
            self.charas = sorted({k[1] for k in self.trans_map if k[1] is not EPS})
        else:
            self.charas = list(charas)

        if states is None:
            ss = set()
            for (st, _sy), succs in self.trans_map.items():
                ss.add(st)
                for (n, _w) in succs:
                    ss.add(n)
            self.states = sorted(ss, key=str)
        else:
            self.states = list(states)
        if not self.states:
            self.states = [0]

        self.init_states = set(init_states) if init_states is not None else {self.states[0]}
        self.final_states = set(final_states) if final_states is not None else {self.states[-1]}
        self.condition = frozenset(condition)
        self.name = name

    # ---------------- 结构 ----------------

    def add_trans(self, state, symb, weight, next_state):
        self.trans_map.setdefault((state, symb), set()).add((next_state, weight))
        if symb is not EPS and symb not in self.charas:
            self.charas.append(symb)
        if next_state not in self.states:
            self.states.append(next_state)
        if state not in self.states:
            self.states.append(state)

    def copy(self, name=None):
        return wca(trans_map={k: set(v) for k, v in self.trans_map.items()},
                   charas=self.charas.copy(),
                   states=self.states.copy(),
                   init_states=self.init_states.copy(),
                   final_states=self.final_states.copy(),
                   condition=self.condition,
                   name=self.name if name is None else name)

    def is_deterministic(self):
        """确定性：初始状态唯一，且每个 (状态,符号) 至多一条转换。"""
        if len(self.init_states) > 1:
            return False
        return all(len(succs) <= 1 for succs in self.trans_map.values())

    def describe(self):
        lines = [f"Weighted counter automaton {self.name} (blind, Z-counter):",
                 f"  states: {self.states}",
                 f"  charas: {self.charas}",
                 f"  init: {sorted(self.init_states, key=str)}  "
                 f"final: {sorted(self.final_states, key=str)}",
                 f"  condition: {cond_name(self.condition)}",
                 f"  transitions:"]
        for (st, sy), succs in sorted(self.trans_map.items(), key=str):
            s = "ε" if sy is EPS else str(sy)
            for (n, w) in sorted(succs, key=str):
                lines.append(f"    {st} -{s}/{w:+d}-> {n}")
        return "\n".join(lines)

    def __str__(self):
        return self.describe()

    # ---------------- 语义 ----------------

    def _cond_ok(self, c, condition=None):
        if condition is None:
            condition = self.condition
        return _sign(c) in condition

    def _eps_closure(self, conf):
        """对 ε-转换做不动点闭包。conf: {状态: set(计数)}。"""
        conf = {s: set(cs) for s, cs in conf.items()}
        changed = True
        while changed:
            changed = False
            for (st, sy), succs in self.trans_map.items():
                if sy is not EPS:
                    continue
                if st not in conf:
                    continue
                for (n, w) in succs:
                    new_vals = {c + w for c in conf[st]}
                    if n not in conf:
                        conf[n] = set()
                    before = len(conf[n])
                    conf[n] |= new_vals
                    if len(conf[n]) != before:
                        changed = True
        return conf

    def _init_conf(self):
        conf = {}
        for st in self.init_states:
            conf[st] = {0}
        return self._eps_closure(conf)

    def _apply_symbol(self, conf, symb):
        nxt = {}
        for (st, sy), succs in self.trans_map.items():
            if sy != symb:
                continue
            if st not in conf:
                continue
            for (n, w) in succs:
                vals = {c + w for c in conf[st]}
                if n not in nxt:
                    nxt[n] = set()
                nxt[n] |= vals
        return self._eps_closure(nxt)

    def _run(self, word):
        """读完 word 后的配置 {状态: set(计数)}。"""
        conf = self._init_conf()
        for ch in word:
            conf = self._apply_symbol(conf, ch)
            if not conf:
                return {}
        return conf

    def _final_values(self, word):
        """读完 word 后可达终态的计数集合。"""
        conf = self._run(word)
        vals = set()
        for st in self.final_states:
            vals |= conf.get(st, set())
        return vals

    def accepts(self, word, condition=None):
        """判断词是否被接受（condition 默认取 self.condition）。"""
        if condition is None:
            condition = self.condition
        vals = self._final_values(word)
        return any(self._cond_ok(c, condition) for c in vals)

    def weight(self, word):
        """确定性自动机读 word 后的唯一计数（非确定则返回 None）。"""
        vals = self._final_values(word)
        if len(vals) == 1:
            return next(iter(vals))
        return None

    def outcome(self, word):
        """确定性情形的结局：'P'(=0)/'L'(>0)/'R'(<0)；多种符号则 'N'；不可达 None。"""
        vals = self._final_values(word)
        if not vals:
            return None
        signs = {_sign(c) for c in vals}
        if signs == {0}:
            return "P"
        if signs == {1}:
            return "L"
        if signs == {-1}:
            return "R"
        return "N"

    # ---------------- 判定 ----------------

    def is_empty(self):
        """空性（状态图可达性近似）。

        返回 True 当且仅当状态图（忽略计数）中没有任何可达终态——这是空性的充分条件
        （无终态可达则必空）。注意：盲计数器的精确空性需半线性（Presburger）可达性，
        本近似在"可达终态但计数永不满足条件"时可能误报非空；对 budget-race 构造
        （空局面计数为 0）总是非空，本判定足够。
        """
        reach = set(self.init_states)
        stack = list(self.init_states)
        while stack:
            s = stack.pop()
            for (st, _sy), succs in self.trans_map.items():
                if st != s:
                    continue
                for (n, _w) in succs:
                    if n not in reach:
                        reach.add(n)
                        stack.append(n)
        return not (reach & self.final_states)

    def is_finite(self):
        """有限性（状态图近似）：不存在"可达且可达终态"的净权重为 0 的环。

        对 =0 条件，净权重 0 环 ⟹ 无限（可泵出无穷多个计数为 0 的词）。
        对其它条件这是充分条件。
        """
        edges = {}
        for (st, sy), succs in self.trans_map.items():
            for (n, w) in succs:
                edges.setdefault(st, []).append((n, w))

        reach = set(self.init_states)
        stack = list(self.init_states)
        while stack:
            s = stack.pop()
            for (n, _w) in edges.get(s, ()):
                if n not in reach:
                    reach.add(n)
                    stack.append(n)

        redges = {}
        for s, lst in edges.items():
            for (n, _w) in lst:
                redges.setdefault(n, []).append(s)
        coreach = set(self.final_states)
        stack = list(self.final_states)
        while stack:
            s = stack.pop()
            for p in redges.get(s, ()):
                if p not in coreach:
                    coreach.add(p)
                    stack.append(p)

        useful = reach & coreach

        def has_any_cycle():
            """useful 子图（忽略权重）中是否存在有向环。"""
            WHITE, GRAY, BLACK = 0, 1, 2
            color = {s: WHITE for s in useful}
            found = [False]

            def dfs(u):
                color[u] = GRAY
                for (n, _w) in edges.get(u, ()):
                    if n not in useful:
                        continue
                    if color[n] == GRAY:
                        found[0] = True
                        return
                    if color[n] == WHITE:
                        dfs(n)
                        if found[0]:
                            return
                color[u] = BLACK

            for s in useful:
                if color[s] == WHITE:
                    dfs(s)
                    if found[0]:
                        return True
            return False

        # 有环 ⟹ 无限（充分条件）；无环 ⟹ 有限。
        return not has_any_cycle()

    # ---------------- FA 衔接 ----------------

    @classmethod
    def from_fa(cls, fa, condition=COND_ZERO):
        """把有限自动机（正则语言）嵌入为 WCA（权重恒为 0）。"""
        m = cls(charas=list(fa.charas), states=list(fa.states),
                init_states=set(fa.init_states), final_states=set(fa.final_states),
                condition=condition, name=f"wca({fa.name})")
        for (st, ch), nxts in fa.trans_map.items():
            for n in nxts:
                m.add_trans(st, ch, 0, n)
        return m

    def intersect_fa(self, fa):
        """WCA ∩ FA（正则语言交），结果仍是 WCA。"""
        union = sorted(set(self.charas) | set(fa.charas))
        d = fa.copy()
        d.charas = union
        d = d.to_dfa(complete=True)
        new_states = [(ms, fs) for ms in self.states for fs in d.states]
        init = {(ms, fs) for ms in self.init_states for fs in d.init_states}
        final = {(ms, fs) for ms in self.final_states for fs in d.final_states}
        m = wca(charas=union, states=new_states, init_states=init, final_states=final,
                condition=self.condition, name=f"({self.name}&{fa.name})")
        for (st, sy), succs in self.trans_map.items():
            for (n, w) in succs:
                if sy is EPS:
                    for fs in d.states:
                        m.add_trans((st, fs), EPS, w, (n, fs))
                else:
                    for fs in d.states:
                        for nfs in d.trans_map.get((fs, sy), ()):
                            m.add_trans((st, fs), sy, w, (n, nfs))
        return m

    # ---------------- 正则运算（WCA 封闭） ----------------

    def _renamed(self, prefix, name=None):
        """状态改名（加前缀），用于并联/串联。"""
        def rn(s):
            return (prefix, s)
        m = wca(charas=self.charas.copy(), name=self.name if name is None else name,
                condition=self.condition)
        m.init_states = {rn(s) for s in self.init_states}
        m.final_states = {rn(s) for s in self.final_states}
        for (st, sy), succs in self.trans_map.items():
            for (n, w) in succs:
                m.add_trans(rn(st), sy, w, rn(n))
        return m

    def union(self, other):
        """并集（WCA ∪ WCA，封闭）。"""
        a = self._renamed("a", name=f"({self.name}|{other.name})")
        b = other._renamed("b")
        # 新初始状态，ε 到两边
        m = wca(charas=sorted(set(a.charas) | set(b.charas)),
                condition=self.condition, name=a.name)
        s0 = ("init",)
        m.add_trans(s0, EPS, 0, next(iter(a.init_states)))
        m.add_trans(s0, EPS, 0, next(iter(b.init_states)))
        m.init_states = {s0}
        m.final_states = a.final_states | b.final_states
        for (st, sy), succs in a.trans_map.items():
            for (n, w) in succs:
                m.add_trans(st, sy, w, n)
        for (st, sy), succs in b.trans_map.items():
            for (n, w) in succs:
                m.add_trans(st, sy, w, n)
        return m

    def concatenate(self, other):
        """拼接（WCA @ WCA，封闭）。"""
        a = self._renamed("a", name=f"({self.name}@{other.name})")
        b = other._renamed("b")
        m = wca(charas=sorted(set(a.charas) | set(b.charas)),
                condition=self.condition, name=a.name)
        m.init_states = a.init_states
        m.final_states = b.final_states
        for (st, sy), succs in a.trans_map.items():
            for (n, w) in succs:
                m.add_trans(st, sy, w, n)
        for (st, sy), succs in b.trans_map.items():
            for (n, w) in succs:
                m.add_trans(st, sy, w, n)
        # a 的终态 ε 连到 b 的初态（权重 0）
        for fa in a.final_states:
            for ib in b.init_states:
                m.add_trans(fa, EPS, 0, ib)
        return m

    def kleene_star(self):
        """Kleene 闭包（WCA*，封闭）。"""
        a = self._renamed("a", name=f"({self.name})*")
        m = wca(charas=a.charas.copy(), condition=self.condition, name=a.name)
        s0 = ("init",)
        m.add_trans(s0, EPS, 0, next(iter(a.init_states)))
        m.init_states = {s0}
        m.final_states = {s0}
        for (st, sy), succs in a.trans_map.items():
            for (n, w) in succs:
                m.add_trans(st, sy, w, n)
        for fa in a.final_states:
            m.add_trans(fa, EPS, 0, next(iter(a.init_states)))
        return m

    def complement(self):
        """补集：仅确定性 WCA 支持（非确定 WCA 的补不封闭）。"""
        if not self.is_deterministic():
            raise NotImplementedError("非确定 WCA 的补集不封闭（无法表示为 WCA）")
        m = self.copy(name=f"~{self.name}")
        m.condition = ALL_SIGNS - self.condition
        return m

    def shift_counter(self, k):
        """计数器整体平移 k：新自动机接受 w 当且仅当原自动机以 counter(w)+k 判定。

        用于表达"走法改变预算"：走法使预算变化 Δ（计数器变化 d·Δ），
        前驱 = shift_counter(d·Δ) ∩ 含该堆。
        """
        m = self.copy(name=f"shift({self.name},{k:+d})")
        s0 = ("shift",)
        m.add_trans(s0, EPS, k, next(iter(m.init_states)))
        m.init_states = {s0}
        return m

    def intersect(self, other):
        """交（仅限"同一预算"的两个 WCA，即计数器语义一致）。

        两个 WCA 对同一词算出同一计数器时，交 = 验收条件的交。
        """
        m = self.copy(name=f"({self.name}&{other.name})")
        m.condition = self.condition & other.condition
        return m

    def is_subset_of(self, other):
        """包含（仅限"同一预算"的两个 WCA）：条件包含即语言包含。"""
        return self.condition <= other.condition


# ==================== budget-race 构造 ====================

def from_linear_floor(a, b, d, condition=COND_ZERO, name="budget"):
    """构造识别 budget-race 结局的 WCA（字母表 {o, x}），其中 f(h) = ⌊(a·h + b)/d⌋。

    词形：x o^{h1} x o^{h2} x ... o^{hn} x。计数器累加分子 d·Σ f(h_i)，
    故 sign/zero 与预算一致。condition 选 COND_ZERO(=0, P) / COND_POS(>0, L) /
    COND_NEG(<0, R)。
    """
    if d <= 0:
        a, b, d = -a, -b, -d
    m = wca(charas=["o", "x"], condition=condition, name=name)
    S, X = "S", "X"
    m.init_states = {S}
    m.final_states = {X}
    m.add_trans(S, "x", 0, X)
    # 块内状态 O_r：r = (a·h + b) mod d
    O = [f"O{r}" for r in range(d)]
    r1 = (a + b) % d  # h=1 时的 r
    m.add_trans(X, "o", a, O[r1])
    for r in range(d):
        m.add_trans(O[r], "o", a, O[(r + a) % d])
        m.add_trans(O[r], "x", b - r, X)
    return m


def detect_linear_floor(f, h0=1, dmax=30, amax=30, bmax=120):
    """检测 f(h) = ⌊(a·h + b)/d⌋ 对 h >= h0 是否成立；返回 (a, b, d) 或 None。

    f: {h: f(h)} 或 list（1-based）。
    """
    if not isinstance(f, dict):
        f = {i + 1: v for i, v in enumerate(f)}
    hs = sorted(h for h in f if h >= h0)
    if not hs:
        return None
    for d in range(1, dmax + 1):
        for a in range(-amax, amax + 1):
            for b in range(-bmax, bmax + 1):
                if all(f[h] == (a * h + b) // d for h in hs):
                    return (a, b, d)
    return None


def detect_linear_floor_preperiod(f, dmax=30, amax=30, bmax=120):
    """检测 f(h) = ⌊(a·h + b)/d⌋ 对 h >= h0 成立的（字典序最小 h0）；返回 (h0, a, b, d) 或 None。"""
    if not isinstance(f, dict):
        f = {i + 1: v for i, v in enumerate(f)}
    H = max(f)
    for h0 in range(1, H + 2):
        t = detect_linear_floor(f, h0=h0, dmax=dmax, amax=amax, bmax=bmax)
        if t is not None:
            return (h0, t[0], t[1], t[2])
    return None


def from_budget(f, condition=COND_ZERO, name="budget", **detect_kw):
    """从预算表 f 构造 budget-race 结局 WCA。

    f: {h: f(h)} 或 list（1-based）。检测 (h0, a, b, d) 使 f(h)=⌊(a·h+b)/d⌋ (h>=h0)，
    再构造（预周期 h0 之前的堆按精确值处理）。
    """
    if not isinstance(f, dict):
        f = {i + 1: v for i, v in enumerate(f)}
    det = detect_linear_floor_preperiod(f, **detect_kw)
    if det is None:
        raise ValueError("无法把 f 表示为『终极线性周期』函数 floor((a*h+b)/d)（h>=h0）")
    h0, a, b, d = det

    m = wca(charas=["o", "x"], condition=condition, name=name)
    S, X = "S", "X"
    m.init_states = {S}
    m.final_states = {X}
    m.add_trans(S, "x", 0, X)

    # 预周期状态 L_h（h = 1..h0-1）与周期状态 R_r（r = (a·h+b) mod d）
    L = {h: f"L{h}" for h in range(1, h0)}
    R = [f"R{r}" for r in range(d)]

    # 块起始：X --o--> L_1（若 h0>1）或 R_{r1}（若 h0=1）
    if h0 > 1:
        m.add_trans(X, "o", a, L[1])
    else:
        m.add_trans(X, "o", a, R[(a + b) % d])

    # 预周期 'o'：L_h --o--> L_{h+1}（h+1 < h0），权重 a
    for h in range(1, h0 - 1):
        m.add_trans(L[h], "o", a, L[h + 1])
    # 预周期 -> 周期：L_{h0-1} --o--> R_{r(h0)}，权重 a
    if h0 > 1:
        m.add_trans(L[h0 - 1], "o", a, R[(a * h0 + b) % d])

    # 周期 'o'：R_r --o--> R_{(r+a)%d}，权重 a
    for r in range(d):
        m.add_trans(R[r], "o", a, R[(r + a) % d])

    # 预周期 'x'：L_h --x--> X，权重 d·f(h) - a·h（使计数器统一为 d·budget）
    for h in range(1, h0):
        m.add_trans(L[h], "x", d * f[h] - a * h, X)
    # 周期 'x'：R_r --x--> X，权重 b - r
    for r in range(d):
        m.add_trans(R[r], "x", b - r, X)

    return m


def contains_subword(subword, charas=("o", "x")):
    """权重为 0 的 WCA：接受含 subword 作为子串的词（用于"含某堆"的正则限制）。"""
    subword = list(subword)
    n = len(subword)
    m = wca(charas=list(charas), condition=COND_ANY,
            name=f"contains({'·'.join(subword)})")
    m.states = list(range(n + 1))
    m.init_states = {0}
    m.final_states = {n}
    for i in range(n + 1):
        for c in charas:
            if i < n and subword[i] == c:
                m.add_trans(i, c, 0, i + 1)
            else:
                j = 0
                for k in range(i, -1, -1):
                    if "".join(subword[:i]) + c == "".join(subword[:k]) or \
                       ("".join(subword[:i]) + c).endswith("".join(subword[:k])):
                        j = k
                        break
                m.add_trans(i, c, 0, j)
    for c in charas:
        m.add_trans(n, c, 0, n)
    return m
