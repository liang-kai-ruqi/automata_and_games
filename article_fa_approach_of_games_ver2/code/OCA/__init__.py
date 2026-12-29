"""
OCA 包：单计数器自动机（one-counter automaton，OCA）。

模型
----
OCA 是只有一个计数器（取值于自然数 N）的下推自动机，识别"单计数器语言"
（one-counter language，上下文无关语言的真子类，严格包含正则语言）。

转换（transition）形如  (状态, 符号, 零测试, 计数变化) -> 下一状态：
    符号   ：字符表中的字符，或 EPS(=None) 表示 ε-转换；
    零测试 ：ZERO(计数=0) / NONZERO(计数>0) / ANY(不限)；
    计数变化：-1(弹) / 0(不变) / +1(压)，且计数始终 >= 0。

配置 (状态, 计数)，初值计数为 0，接受方式为"到达终止状态"（终态计数任意）。

本包实现了一组与 FA 衔接的运算，并附带两份清单（见 OCA_README.md）：
    * 无法实现的运算（非封闭 / 不可判定）；
    * 已实现但指数复杂度的运算（正则性判定等）。
"""
from collections import deque

ZERO, NONZERO, ANY = 0, 1, 2
"""零测试：计数=0 / 计数>0 / 不限"""
EPS = None
"""ε-转换的符号"""


class CounterSet:
    """非负整数集合的"区域"表示：显式小值 small ⊆ [0,cap] 加上 large（表示 >= cap+1）。

    单计数器自动机的可达计数集总是"最终周期"的；对可达性判定而言，超过阈值 cap
    的计数只需记录"足够大"即可（cap 取状态数级别的安全界）。
    """

    __slots__ = ("cap", "small", "large")

    def __init__(self, cap, small=None, large=False):
        self.cap = cap
        self.small = set(small) if small is not None else set()
        self.large = large

    @classmethod
    def singleton(cls, cap, c):
        if c <= cap:
            return cls(cap, small={c}, large=False)
        return cls(cap, small=set(), large=True)

    def copy(self):
        return CounterSet(self.cap, self.small.copy(), self.large)

    def is_empty(self):
        return not self.small and not self.large

    def has_zero(self):
        return 0 in self.small

    def has_nonzero(self):
        return self.large or any(c > 0 for c in self.small)

    def restrict_zero(self):
        return CounterSet(self.cap, {0} if 0 in self.small else set(), False)

    def restrict_nonzero(self):
        return CounterSet(self.cap, {c for c in self.small if c > 0}, self.large)

    def restrict(self, test):
        if test == ZERO:
            return self.restrict_zero()
        if test == NONZERO:
            return self.restrict_nonzero()
        return self.copy()

    def shift(self, delta):
        """计数变化：+1 压栈，-1 弹栈，0 不变。返回新集合。"""
        if delta == 0:
            return self.copy()
        if delta == +1:
            small = set()
            large = self.large
            for c in self.small:
                if c < self.cap:
                    small.add(c + 1)
                else:  # c == cap
                    large = True
            return CounterSet(self.cap, small, large)
        # delta == -1
        small = set()
        large = False
        for c in self.small:
            if c >= 2:
                small.add(c - 1)
            # c == 1 -> 0
            elif c == 1:
                small.add(0)
            # c == 0 弹栈不可行，丢弃
        if self.large:
            small.add(self.cap)
            large = True
        return CounterSet(self.cap, small, large)

    def union_inplace(self, other):
        self.small |= other.small
        self.large = self.large or other.large
        return self

    def equal(self, other):
        return self.small == other.small and self.large == other.large

    def min_value(self):
        if self.small:
            return min(self.small)
        if self.large:
            return self.cap + 1
        return None

    def to_set(self):
        s = set(self.small)
        if self.large:
            s.add(self.cap + 1)  # 用 cap+1 代表"大"
        return s

    def __repr__(self):
        return f"CounterSet(small={sorted(self.small)}, large={self.large})"


def _safe_cap(num_states):
    """可达性判定中计数器的安全阈值（计数超过该值即可视为"足够大"）。"""
    return num_states + 1


class oca:
    """单计数器自动机。结构与 FA.nfa 相似，但转换带零测试与计数变化。"""

    charas: list
    states: list
    init_states: set
    final_states: set
    trans_map: dict
    name: str

    def __init__(self, trans_map=None, charas=None, states=None,
                 init_states=None, final_states=None, name="M"):
        # trans_map: dict[(state, symb, test, delta) -> set(next_state)]
        self.trans_map = {}
        if trans_map:
            for key, nxt in trans_map.items():
                self.trans_map[key] = set(nxt)

        if charas is None:
            self.charas = sorted({key[1] for key in self.trans_map if key[1] is not EPS})
        else:
            self.charas = list(charas)

        if states is None:
            ss = set()
            for (st, _s, _t, _d), nxts in self.trans_map.items():
                ss.add(st)
                ss |= nxts
            self.states = sorted(ss, key=str)
        else:
            self.states = list(states)
        if not self.states:
            self.states = [0]

        self.init_states = set(init_states) if init_states is not None else {self.states[0]}
        self.final_states = set(final_states) if final_states is not None else {self.states[-1]}
        self.name = name

    # ---------------- 结构 ----------------

    @property
    def cap(self):
        return _safe_cap(len(self.states))

    def add_trans(self, state, symb, test, delta, next_state):
        self.trans_map.setdefault((state, symb, test, delta), set()).add(next_state)
        if symb is not EPS and symb not in self.charas:
            self.charas.append(symb)
        if next_state not in self.states:
            self.states.append(next_state)

    def copy(self, name=None):
        return oca(trans_map={k: set(v) for k, v in self.trans_map.items()},
                   charas=self.charas.copy(),
                   states=self.states.copy(),
                   init_states=self.init_states.copy(),
                   final_states=self.final_states.copy(),
                   name=self.name if name is None else name)

    def is_deterministic(self):
        """确定性：初始状态唯一，且对每个 (状态,符号)，各转换的零测试条件互不相交。"""
        if len(self.init_states) > 1:
            return False
        for (st, symb, test, delta), nxts in self.trans_map.items():
            if len(nxts) > 1:
                return False
        # 对每个 (st, symb)，检查测试条件是否互斥
        by_key = {}
        for (st, symb, test, delta) in self.trans_map:
            by_key.setdefault((st, symb), set()).add((test, delta))
        for (st, symb), tds in by_key.items():
            has_any = any(t == ANY for t, d in tds)
            has_zero = any(t == ZERO for t, d in tds)
            has_nonzero = any(t == NONZERO for t, d in tds)
            if has_any and (has_zero or has_nonzero):
                return False
            if has_zero and has_nonzero:
                # 一个只对 0、一个只对 >0，可共存（确定性）
                pass
        return True

    def describe(self):
        lines = [f"One-counter automaton {self.name}:",
                 f"  states: {self.states}",
                 f"  charas: {self.charas}",
                 f"  init: {sorted(self.init_states, key=str)}  final: {sorted(self.final_states, key=str)}",
                 f"  transitions:"]
        for (st, symb, test, delta), nxts in sorted(self.trans_map.items(), key=str):
            tname = {ZERO: "=0", NONZERO: ">0", ANY: "any"}[test]
            s = "ε" if symb is EPS else str(symb)
            for n in sorted(nxts, key=str):
                lines.append(f"    {st} -{s},{tname},{delta:+d}-> {n}")
        return "\n".join(lines)

    def __str__(self):
        return self.describe()

    # ---------------- 可达性（区域抽象） ----------------

    def _eps_closure(self, conf):
        """对 ε-转换做不动点闭包。conf: {状态: CounterSet}"""
        conf = {s: cs.copy() for s, cs in conf.items()}
        changed = True
        while changed:
            changed = False
            for (st, symb, test, delta), nxts in self.trans_map.items():
                if symb is not EPS:
                    continue
                src = conf.get(st)
                if src is None or src.is_empty():
                    continue
                res = src.restrict(test).shift(delta)
                if res.is_empty():
                    continue
                for n in nxts:
                    if n not in conf:
                        conf[n] = res.copy()
                        changed = True
                    else:
                        old = conf[n].copy()
                        conf[n].union_inplace(res)
                        if not conf[n].equal(old):
                            changed = True
        return conf

    def _apply_symbol(self, conf, symb):
        nxt = {}
        for (st, sy, test, delta), nxts in self.trans_map.items():
            if sy != symb:
                continue
            src = conf.get(st)
            if src is None or src.is_empty():
                continue
            res = src.restrict(test).shift(delta)
            if res.is_empty():
                continue
            for n in nxts:
                if n not in nxt:
                    nxt[n] = res.copy()
                else:
                    nxt[n].union_inplace(res)
        return self._eps_closure(nxt)

    def _init_conf(self):
        conf = {}
        for st in self.init_states:
            cs = CounterSet.singleton(self.cap, 0)
            if st in conf:
                conf[st].union_inplace(cs)
            else:
                conf[st] = cs
        return self._eps_closure(conf)

    def reachable_all(self):
        """全体词可达的配置（对符号转换做不动点）。"""
        conf = self._init_conf()
        changed = True
        while changed:
            changed = False
            for symb in self.charas:
                nxt = self._apply_symbol(conf, symb)
                for st, cs in nxt.items():
                    if st not in conf:
                        conf[st] = cs.copy()
                        changed = True
                    else:
                        old = conf[st].copy()
                        conf[st].union_inplace(cs)
                        if not conf[st].equal(old):
                            changed = True
        return conf

    # ---------------- 判定 ----------------

    def accepts(self, word):
        """判断词是否被接受（词为字符序列）。"""
        conf = self._init_conf()
        for ch in word:
            conf = self._apply_symbol(conf, ch)
            if not conf:
                return False
        return any(st in self.final_states and not cs.is_empty()
                   for st, cs in conf.items())

    def is_empty(self):
        conf = self.reachable_all()
        return not any(st in self.final_states and not cs.is_empty()
                       for st, cs in conf.items())

    def is_finite(self):
        """有限性：不存在"可达且可达终态"的、净计数效果 >= 0 的环。"""
        # 邻接（忽略符号与计数，只保留净效果）
        edges = {}  # state -> [(next, net_delta)]
        for (st, symb, test, delta), nxts in self.trans_map.items():
            for n in nxts:
                edges.setdefault(st, []).append((n, delta))
        # 可达（忽略计数）与可达终态（忽略计数）
        reach = set(self.init_states)
        stack = list(self.init_states)
        while stack:
            s = stack.pop()
            for (n, d) in edges.get(s, ()):
                if n not in reach:
                    reach.add(n)
                    stack.append(n)
        coreach = set(self.final_states)
        # 反向可达
        redges = {}
        for s, lst in edges.items():
            for (n, d) in lst:
                redges.setdefault(n, []).append(s)
        stack = list(self.final_states)
        while stack:
            s = stack.pop()
            for p in redges.get(s, ()):
                if p not in coreach:
                    coreach.add(p)
                    stack.append(p)
        useful = reach & coreach
        # 检测 useful 内是否存在净效果 >= 0 的环（简单 DFS）
        def has_nonneg_cycle():
            for s0 in useful:
                # DFS 找回到 s0 的环，累计净效果
                def dfs(cur, acc, seen_path):
                    for (n, d) in edges.get(cur, ()):
                        if n not in useful:
                            continue
                        nacc = acc + d
                        if n == s0 and nacc >= 0:
                            return True
                        if n in seen_path:
                            continue
                        if dfs(n, nacc, seen_path | {n}):
                            return True
                    return False
                if dfs(s0, 0, {s0}):
                    return True
            return False
        return not has_nonneg_cycle()

    # ---------------- FA 衔接 ----------------

    @classmethod
    def from_fa(cls, fa):
        """把有限自动机（正则语言）嵌入为 OCA（计数器恒为 0）。"""
        m = cls(charas=list(fa.charas), states=list(fa.states),
                init_states=set(fa.init_states), final_states=set(fa.final_states),
                name=f"oca({fa.name})")
        for (st, ch), nxts in fa.trans_map.items():
            for n in nxts:
                m.add_trans(st, ch, ANY, 0, n)
        return m

    def intersect_fa(self, fa):
        """OCA ∩ FA（正则语言交），结果仍是 OCA。"""
        # 字母表取并集，并把 FA 补全为完全 DFA（覆盖并集字母表）
        union = sorted(set(self.charas) | set(fa.charas))
        d = fa.copy()
        d.charas = union
        d = d.to_dfa(complete=True)
        new_states = [(ms, fs) for ms in self.states for fs in d.states]
        init = {(ms, fs) for ms in self.init_states for fs in d.init_states}
        final = {(ms, fs) for ms in self.final_states for fs in d.final_states}
        m = oca(charas=union, states=new_states, init_states=init, final_states=final,
                name=f"({self.name}&{fa.name})")
        for (st, symb, test, delta), nxts in self.trans_map.items():
            for n in nxts:
                if symb is EPS:
                    for fs in d.states:
                        m.add_trans((st, fs), EPS, test, delta, (n, fs))
                else:
                    for fs in d.states:
                        for nfs in d.trans_map.get((fs, symb), ()):
                            m.add_trans((st, fs), symb, test, delta, (n, nfs))
        return m

    def is_subset_of_fa(self, fa):
        """OCA ⊆ FA（正则）。等价于 OCA ∩ FA^c = 空。"""
        import FA
        union = sorted(set(self.charas) | set(fa.charas))
        d = fa.copy()
        d.charas = union
        d = d.to_dfa(complete=True)
        comp = FA.nfa(trans_map={k: set(v) for k, v in d.trans_map.items()},
                      charas=union, states=d.states.copy(),
                      init_states=d.init_states.copy(),
                      final_states=set(d.states) - d.final_states,
                      name=f"~{d.name}")
        return self.intersect_fa(comp).is_empty()

    def fa_subset_oca(self, fa):
        """FA ⊆ OCA（可判定，指数复杂度）。

        用"全运行区域自动机"判定：跟踪 OCA 所有非确定运行的可达配置
        （每状态一个 CounterSet），与 FA 的完全 DFA 做乘积，检查是否存在
        "属于 FA 但被 OCA 拒绝"的词。
        """
        import FA
        union = sorted(set(self.charas) | set(fa.charas))
        d = fa.copy()
        d.charas = union
        d = d.to_dfa(complete=True)
        cap = self.cap

        def freeze(conf):
            return tuple((st, frozenset(cs.small), cs.large)
                         for st, cs in sorted(conf.items(), key=lambda kv: str(kv[0])))

        def unfreeze(fr):
            return {st: CounterSet(cap, set(small), large) for st, small, large in fr}

        d_init = next(iter(d.init_states))
        start = (d_init, freeze(self._init_conf()))
        visited = {start}
        queue = deque([start])
        while queue:
            dst, fr = queue.popleft()
            conf = unfreeze(fr)
            accepting = any(st in self.final_states and not cs.is_empty()
                            for st, cs in conf.items())
            if dst in d.final_states and not accepting:
                return False  # 存在 FA 接受但 OCA 拒绝的词
            for symb in union:
                nxts = d.trans_map.get((dst, symb), ())
                if not nxts:
                    continue
                nd = next(iter(nxts))
                nconf = self._apply_symbol(conf, symb)
                ns = (nd, freeze(nconf))
                if ns not in visited:
                    visited.add(ns)
                    queue.append(ns)
        return True

    def equals_fa(self, fa):
        """OCA == FA（可判定）：双向包含。"""
        return self.is_subset_of_fa(fa) and self.fa_subset_oca(fa)

    def _accept_needs_counter_gt(self, B):
        """是否存在接受运行在某处使计数 > B（即达到 B+1）。"""
        cap = B + 1  # 显式值 [0, B+1]，large = > B+1
        # 正向可达（用 cap=B+1 的区域抽象）
        def closure(conf):
            conf = {s: cs.copy() for s, cs in conf.items()}
            changed = True
            while changed:
                changed = False
                for (st, symb, test, delta), nxts in self.trans_map.items():
                    if symb is not EPS:
                        continue
                    src = conf.get(st)
                    if src is None or src.is_empty():
                        continue
                    res = src.restrict(test).shift(delta)
                    if res.is_empty():
                        continue
                    for n in nxts:
                        if n not in conf:
                            conf[n] = res.copy(); changed = True
                        else:
                            old = conf[n].copy(); conf[n].union_inplace(res)
                            if not conf[n].equal(old):
                                changed = True
            return conf

        conf = {}
        for st in self.init_states:
            conf[st] = CounterSet.singleton(cap, 0)
        conf = closure(conf)
        changed = True
        while changed:
            changed = False
            for symb in self.charas:
                nxt = {}
                for (st, sy, test, delta), nxts in self.trans_map.items():
                    if sy != symb:
                        continue
                    src = conf.get(st)
                    if src is None or src.is_empty():
                        continue
                    res = src.restrict(test).shift(delta)
                    if res.is_empty():
                        continue
                    for n in nxts:
                        nxt.setdefault(n, CounterSet(cap)).union_inplace(res)
                nxt = closure(nxt)
                for st, cs in nxt.items():
                    if st not in conf:
                        conf[st] = cs.copy(); changed = True
                    else:
                        old = conf[st].copy(); conf[st].union_inplace(cs)
                        if not conf[st].equal(old):
                            changed = True

        # 计数超过 B 的配置：c = B+1 或 large
        over = []
        for st, cs in conf.items():
            if (B + 1) in cs.small or cs.large:
                over.append(st)

        if not over:
            return False
        # 从这些状态能否到达终态（计数 >= 0，反向区域分析）
        return any(self._can_reach_final_from(st, B + 1) for st in over)

    def _can_reach_final_from(self, state, c):
        """从配置 (state, c)（c 可能"大"）出发能否到达终态（计数 >= 0）。"""
        # 反向计算"安全计数集" coreach[st] = 能到达终态的计数集合
        cap = _safe_cap(len(self.states))
        # 从终态出发：终态任何计数都可接受
        coreach = {}
        for st in self.final_states:
            coreach[st] = CounterSet(cap, large=True)  # 所有 >= 0
            coreach[st].small |= set(range(0, cap + 1))
        # 反向传播不动点
        changed = True
        while changed:
            changed = False
            for (st, symb, test, delta), nxts in self.trans_map.items():
                for n in nxts:
                    if n not in coreach:
                        continue
                    # 若 n 在计数 c' 安全，则 st 在计数 c 安全，其中
                    # test(c) 且 c + delta = c'（正向），即 c' = c + delta
                    # 反向：c' 已知，求 c。c = c' - delta，且 test(c) 成立。
                    target = coreach[n].shift(-delta)  # 反向：c' - delta
                    target = target.restrict(test)
                    if target.is_empty():
                        continue
                    if st not in coreach:
                        coreach[st] = target.copy(); changed = True
                    else:
                        old = coreach[st].copy(); coreach[st].union_inplace(target)
                        if not coreach[st].equal(old):
                            changed = True
        cs = coreach.get(state)
        if cs is None:
            return False
        if c <= cs.cap:
            return c in cs.small
        return cs.large

    def is_regular(self, max_B=None):
        """判定该 OCA 语言是否正则（可判定，指数复杂度）。

        依据：单计数器语言正则 ⟺ 存在界 B 使所有接受运行计数 <= B。
        对 B 从小到大检验"是否需要计数 > B"，超过安全界则非正则。
        """
        n = len(self.states)
        if max_B is None:
            max_B = (n + 1) * (n + 1) + 1
        for B in range(0, max_B + 1):
            if not self._accept_needs_counter_gt(B):
                return True
        return False

    def to_fa(self):
        """若语言正则，构造等价 FA（通过有界计数 + 子集构造），否则报错。"""
        n = len(self.states)
        max_B = (n + 1) * (n + 1) + 1
        B = None
        for b in range(0, max_B + 1):
            if not self._accept_needs_counter_gt(b):
                B = b
                break
        if B is None:
            raise ValueError("该 OCA 语言非正则，无法转成 FA")

        # 有界计数：状态 (state, c)，c ∈ [0, B]。计数超出 [0,B] 的转换被"阻断"
        # （有界语言 L_B = {w : 存在计数 <= B 的接受运行}）。
        import FA
        bounded = [(s, c) for s in self.states for c in range(B + 1)]

        def eps_close(sc):
            seen = set()
            stack = [sc]
            while stack:
                s0, c0 = stack.pop()
                if (s0, c0) in seen:
                    continue
                seen.add((s0, c0))
                for (st, symb, test, delta), nxts in self.trans_map.items():
                    if symb is not EPS or st != s0:
                        continue
                    if test == ZERO and c0 != 0:
                        continue
                    if test == NONZERO and c0 == 0:
                        continue
                    c2 = c0 + delta
                    if c2 < 0 or c2 > B:
                        continue
                    for n in nxts:
                        stack.append((n, c2))
            return seen

        def move(stateset, symb):
            res = set()
            for (s, c) in stateset:
                for (st, sy, test, delta), nxts in self.trans_map.items():
                    if sy != symb or st != s:
                        continue
                    if test == ZERO and c != 0:
                        continue
                    if test == NONZERO and c == 0:
                        continue
                    c2 = c + delta
                    if c2 < 0 or c2 > B:
                        continue
                    for n in nxts:
                        res.add((n, c2))
            out = set()
            for sc in res:
                out |= eps_close(sc)
            return out

        init = set()
        for s in self.init_states:
            init |= eps_close((s, 0))
        final = {(s, c) for s in self.final_states for c in range(B + 1)}
        trans = {}
        for (s, c) in bounded:
            for symb in self.charas:
                nxt = move(eps_close((s, c)), symb)
                if nxt:
                    trans[((s, c), symb)] = nxt
        nfa = FA.nfa(trans_map=trans, charas=self.charas.copy(),
                     states=bounded, init_states=init, final_states=final,
                     name=f"fa({self.name})")
        return nfa.determinize(to_type="dfa")

    # ---------------- 正则语言运算 ----------------

    def union(self, other):
        """并集（OCA ∪ OCA，封闭）。"""
        m = self.copy(name=f"({self.name}|{other.name})")
        offset = {}
        for s in other.states:
            ns = m.add_states()
            offset[s] = ns
        for (st, symb, test, delta), nxts in other.trans_map.items():
            for n in nxts:
                m.add_trans(offset[st], symb, test, delta, offset[n])
        for s in other.init_states:
            m.init_states.add(offset[s])
        for s in other.final_states:
            m.final_states.add(offset[s])
        return m

    def __or__(self, other):
        return self.union(other)

    def concatenate(self, other):
        """拼接（OCA @ OCA，封闭）。"""
        m = self.copy(name=f"({self.name}@{other.name})")
        offset = {}
        for s in other.states:
            ns = m.add_states()
            offset[s] = ns
        for (st, symb, test, delta), nxts in other.trans_map.items():
            for n in nxts:
                m.add_trans(offset[st], symb, test, delta, offset[n])
        # 本自动机终态 -> ε -> 对方初态
        for s in self.final_states:
            for t in other.init_states:
                m.add_trans(s, EPS, ANY, 0, offset[t])
        m.final_states = {offset[s] for s in other.final_states}
        return m

    def __matmul__(self, other):
        return self.concatenate(other)

    def kleene_star(self):
        """Kleene 闭包（封闭）。"""
        m = self.copy(name=f"({self.name})*")
        new_init = m.add_states()
        new_init2 = m.add_states()
        # ε 可达原初态
        m.init_states = {new_init}
        m.add_trans(new_init, EPS, ANY, 0, new_init2)
        for s in self.init_states:
            m.add_trans(new_init2, EPS, ANY, 0, s)
        # 终态回初态
        for s in self.final_states:
            for t in self.init_states:
                m.add_trans(s, EPS, ANY, 0, t)
        m.final_states.add(new_init2)
        return m

    def homomorphism(self, h):
        """同态：把每个字符 a 换成单个字符 h(a)。"""
        m = oca(charas=[], states=self.states.copy(),
                init_states=self.init_states.copy(),
                final_states=self.final_states.copy(), name=f"h({self.name})")
        for (st, symb, test, delta), nxts in self.trans_map.items():
            for n in nxts:
                if symb is EPS:
                    m.add_trans(st, EPS, test, delta, n)
                else:
                    m.add_trans(st, h[symb], test, delta, n)
        return m

    def inverse_homomorphism(self, h):
        """逆同态：把每个字符 a 替换成词 h(a)（封闭）。"""
        m = oca(charas=[], states=self.states.copy(),
                init_states=self.init_states.copy(),
                final_states=self.final_states.copy(), name=f"h^{-1}({self.name})")
        # 为每个 a 构造读 h(a) 的链条
        for (st, symb, test, delta), nxts in self.trans_map.items():
            for n in nxts:
                if symb is EPS:
                    m.add_trans(st, EPS, test, delta, n)
                    continue
                w = h[symb]
                if len(w) == 0:
                    m.add_trans(st, EPS, test, delta, n)
                    continue
                cur = st
                for i, ch in enumerate(w):
                    last = (i == len(w) - 1)
                    if last:
                        m.add_trans(cur, ch, test, delta, n)
                    else:
                        mid = m.add_states()
                        m.add_trans(cur, ch, ANY, 0, mid)
                        cur = mid
        return m

    def reversal(self):
        """翻转（封闭）：反向转换，交换初终态，push/pop 互换并正确变换零测试。"""
        m = oca(charas=self.charas.copy(), states=self.states.copy(),
                init_states=self.final_states.copy(),
                final_states=self.init_states.copy(), name=f"({self.name})^R")
        for (st, symb, test, delta), nxts in self.trans_map.items():
            for n in nxts:
                if delta == 0:
                    # 计数不变：零测试保持不变
                    m.add_trans(n, symb, test, 0, st)
                elif delta == -1:
                    # 原 pop -> 反 push：原"计数>0"翻转为恒真（push 后必 >0）
                    if test == ZERO:
                        continue  # pop 且计数=0 是死转换，丢弃
                    m.add_trans(n, symb, ANY, +1, st)
                else:  # delta == +1，原 push -> 反 pop
                    if test == ANY:
                        m.add_trans(n, symb, ANY, -1, st)
                    elif test == ZERO:
                        # "计数==1"（原在 0 处 push 到 1）：pop 后再测 0
                        mid = m.add_states()
                        m.add_trans(n, symb, NONZERO, -1, mid)
                        m.add_trans(mid, EPS, ZERO, 0, st)
                    else:  # NONZERO
                        # "计数>1"（原在 >0 处 push）：pop 后再测 >0
                        mid = m.add_states()
                        m.add_trans(n, symb, NONZERO, -1, mid)
                        m.add_trans(mid, EPS, NONZERO, 0, st)
        return m

    def complement(self):
        """补集：仅确定性 OCA 支持（非确定 OCA 的补不封闭）。"""
        if not self.is_deterministic():
            raise NotImplementedError("非确定 OCA 的补集不封闭（无法表示为 OCA）")
        m = self.copy(name=f"~{self.name}")
        dead = None

        def ensure_dead():
            nonlocal dead
            if dead is None:
                dead = m.add_states()
            return dead

        # 补全：对每个 (状态, 符号)，补上缺失的零测试条件
        for st in list(m.states):
            for symb in m.charas:
                tests = {k[2] for k in m.trans_map if k[0] == st and k[1] == symb}
                if ANY in tests:
                    continue  # ANY 已覆盖所有计数
                if ZERO not in tests:
                    m.add_trans(st, symb, ZERO, 0, ensure_dead())
                if NONZERO not in tests:
                    m.add_trans(st, symb, NONZERO, 0, ensure_dead())

        # 死状态是吸收态
        if dead is not None:
            for symb in m.charas:
                m.add_trans(dead, symb, ANY, 0, dead)

        m.final_states = set(m.states) - m.final_states
        return m

    def __neg__(self):
        return self.complement()

    def add_states(self, num=1):
        """添加新状态（整数状态），返回新状态（或列表）。"""
        cur = max([s for s in self.states if isinstance(s, int)], default=-1)
        if num == 1:
            cur += 1
            while cur in self.states:
                cur += 1
            self.states.append(cur)
            return cur
        out = []
        for _ in range(num):
            cur += 1
            while cur in self.states:
                cur += 1
            self.states.append(cur)
            out.append(cur)
        return out


# ---------------- 便捷构造 ----------------

def a_n_b_n(n_min=1):
    """经典非正则单计数器语言 {a^n b^n : n >= n_min}。"""
    m = oca(charas=["a", "b"], states=[0, 1, 2], init_states={0},
            final_states={2}, name="a^n b^n")
    m.add_trans(0, "a", ANY, +1, 0)
    if n_min == 0:
        m.add_trans(0, EPS, ZERO, 0, 2)
        m.add_trans(0, "b", NONZERO, -1, 1)
    else:
        m.add_trans(0, "b", NONZERO, -1, 1)
    m.add_trans(1, "b", NONZERO, -1, 1)
    m.add_trans(1, EPS, ZERO, 0, 2)
    return m
