"""
VPA 包：可见下推自动机（visibly pushdown automaton，VPA）。

模型
----
VPA 是"栈操作由输入符号类型决定"的下推自动机。输入字母表被划分为三类：
    call    （压栈）：读一个 call 符号，压入一个栈符号；
    return  （弹栈）：读一个 return 符号，弹出栈顶符号（栈空则无转移）；
    internal（不动栈）：读一个 internal 符号，不改变栈。

识别可见下推语言（VPL = 嵌套词上的正则语言），严格包含正则语言、严格含于
上下文无关语言，且对交、并、补、拼接、Kleene 星号都封闭。

本包仿照 OCA 的接口，提供与 FA 衔接的运算：
    from_fa         把 FA（正则语言）嵌入为 VPA（全部符号视为 internal）
    intersect_fa    VPA ∩ FA（与正则语言相交）
    is_subset_of_fa VPA ⊆ FA（正则包含判定）
    union / intersect  VPA 与 VPA 的并/交
    accepts          成员判定（栈模拟）
    is_empty         空性（summary 可达性）

（确定化 / 补集因涉及 summary 构造，作为后续扩展。）
"""
from collections import deque

from FA import nfa, dfa


class vpa:
    """可见下推自动机。栈符号为 hashable 元素；状态为 hashable 元素。"""

    call_charas: list
    ret_charas: list
    int_charas: list
    states: list
    init_states: set
    final_states: set
    stack_charas: list
    call_map: dict      # {(状态, call符号): {(下一状态, 压栈符号)}}
    ret_map: dict       # {(状态, return符号, 弹栈符号): {下一状态}}
    int_map: dict       # {(状态, internal符号): {下一状态}}
    name: str

    def __init__(self, call_map=None, ret_map=None, int_map=None,
                 call_charas=None, ret_charas=None, int_charas=None,
                 states=None, init_states=None, final_states=None,
                 stack_charas=None, init_stack=(), name="V"):
        self.call_map = {}
        if call_map:
            for k, v in call_map.items():
                self.call_map[k] = set(v)
        self.ret_map = {}
        if ret_map:
            for k, v in ret_map.items():
                self.ret_map[k] = set(v)
        self.int_map = {}
        if int_map:
            for k, v in int_map.items():
                self.int_map[k] = set(v)

        # 字符表分区
        self.call_charas = list(call_charas) if call_charas is not None else \
            sorted({k[1] for k in self.call_map})
        self.ret_charas = list(ret_charas) if ret_charas is not None else \
            sorted({k[1] for k in self.ret_map})
        self.int_charas = list(int_charas) if int_charas is not None else \
            sorted({k[1] for k in self.int_map})

        # 栈符号
        if stack_charas is not None:
            self.stack_charas = list(stack_charas)
        else:
            self.stack_charas = sorted({g for targets in self.call_map.values()
                                        for (_, g) in targets})

        # 状态
        if states is None:
            ss = set()
            for (st, _), nxts in self.call_map.items():
                ss.add(st)
                ss |= {n for (n, _) in nxts}
            for (st, _, _), nxts in self.ret_map.items():
                ss.add(st)
                ss |= nxts
            for (st, _), nxts in self.int_map.items():
                ss.add(st)
                ss |= nxts
            self.states = sorted(ss, key=str)
        else:
            self.states = list(states)
        if not self.states:
            self.states = [0]

        self.init_states = set(init_states) if init_states is not None else {self.states[0]}
        self.final_states = set(final_states) if final_states is not None else {self.states[-1]}
        self.init_stack = tuple(init_stack)
        self.name = name

    # ---------------- 结构 ----------------

    @property
    def charas(self):
        """全部输入符号（三类之并）。"""
        return list(self.call_charas) + list(self.ret_charas) + list(self.int_charas)

    def add_call(self, state, sym, next_state, push_sym):
        self.call_map.setdefault((state, sym), set()).add((next_state, push_sym))
        if sym not in self.call_charas:
            self.call_charas.append(sym)
        if push_sym not in self.stack_charas:
            self.stack_charas.append(push_sym)
        if next_state not in self.states:
            self.states.append(next_state)

    def add_return(self, state, sym, pop_sym, next_state):
        self.ret_map.setdefault((state, sym, pop_sym), set()).add(next_state)
        if sym not in self.ret_charas:
            self.ret_charas.append(sym)
        if pop_sym not in self.stack_charas:
            self.stack_charas.append(pop_sym)
        if next_state not in self.states:
            self.states.append(next_state)

    def add_internal(self, state, sym, next_state):
        self.int_map.setdefault((state, sym), set()).add(next_state)
        if sym not in self.int_charas:
            self.int_charas.append(sym)
        if next_state not in self.states:
            self.states.append(next_state)

    def add_states(self, num=1):
        cur = max([s for s in self.states if isinstance(s, int)], default=-1)
        out = []
        for _ in range(num):
            cur += 1
            while cur in self.states:
                cur += 1
            self.states.append(cur)
            out.append(cur)
        return out[0] if num == 1 else out

    def copy(self, name=None):
        return vpa(call_map={k: set(v) for k, v in self.call_map.items()},
                   ret_map={k: set(v) for k, v in self.ret_map.items()},
                   int_map={k: set(v) for k, v in self.int_map.items()},
                   call_charas=self.call_charas.copy(),
                   ret_charas=self.ret_charas.copy(),
                   int_charas=self.int_charas.copy(),
                   states=self.states.copy(),
                   init_states=self.init_states.copy(),
                   final_states=self.final_states.copy(),
                   stack_charas=self.stack_charas.copy(),
                   init_stack=self.init_stack,
                   name=self.name if name is None else name)

    def describe(self):
        lines = [f"Visibly pushdown automaton {self.name}:",
                 f"  states: {self.states}",
                 f"  call: {self.call_charas}  return: {self.ret_charas}  "
                 f"internal: {self.int_charas}",
                 f"  stack: {self.stack_charas}",
                 f"  init: {sorted(self.init_states, key=str)}  "
                 f"final: {sorted(self.final_states, key=str)}",
                 f"  transitions:"]
        for (st, c), nxts in sorted(self.call_map.items(), key=str):
            for (n, g) in sorted(nxts, key=str):
                lines.append(f"    {st} -{c}/push {g}-> {n}")
        for (st, r, g), nxts in sorted(self.ret_map.items(), key=str):
            for n in sorted(nxts, key=str):
                lines.append(f"    {st} -{r}/pop {g}-> {n}")
        for (st, a), nxts in sorted(self.int_map.items(), key=str):
            for n in sorted(nxts, key=str):
                lines.append(f"    {st} -{a}-> {n}")
        return "\n".join(lines)

    def __str__(self):
        return self.describe()

    # ---------------- 成员判定（栈模拟） ----------------

    def accepts(self, word):
        """判断词是否被接受（非确定 BFS，栈为元组）。"""
        configs = {(s, self.init_stack) for s in self.init_states}
        for ch in word:
            nxt = set()
            if ch in self.call_charas:
                for (s, stk) in configs:
                    for (s2, g) in self.call_map.get((s, ch), ()):
                        nxt.add((s2, stk + (g,)))
            elif ch in self.ret_charas:
                for (s, stk) in configs:
                    if not stk:
                        continue
                    g = stk[-1]
                    for s2 in self.ret_map.get((s, ch, g), ()):
                        nxt.add((s2, stk[:-1]))
            else:  # internal
                for (s, stk) in configs:
                    for s2 in self.int_map.get((s, ch), ()):
                        nxt.add((s2, stk))
            configs = nxt
            if not configs:
                return False
        return any(s in self.final_states for (s, _) in configs)

    __call__ = accepts

    # ---------------- 空性（summary 可达性） ----------------

    def _summary(self):
        """summary 关系：{(p, q)}，p 经某个良匹配词（净栈效应为 0）可达 q。

        空词 ε 也是良匹配词，故先播种恒等关系 (p, p)。
        """
        rel = {(p, p) for p in self.states}
        # 单个 internal 符号
        for (p, a), nxts in self.int_map.items():
            for q in nxts:
                rel.add((p, q))
        # 不动点：call-return 匹配 + 传递闭包
        changed = True
        while changed:
            changed = False
            new = set(rel)
            # call-return：(p,q) 若 p --call c/push γ--> p'，q' --ret r/pop γ--> q，(p',q') ∈ rel
            for (p, c), targets in self.call_map.items():
                for (p2, g) in targets:
                    for (q2, r, g2), nxts2 in self.ret_map.items():
                        if g2 != g or (p2, q2) not in rel:
                            continue
                        for q in nxts2:
                            if (p, q) not in new:
                                new.add((p, q)); changed = True
            # 传递闭包
            for (p, m) in list(rel):
                for (m2, q) in list(rel):
                    if m == m2 and (p, q) not in new:
                        new.add((p, q)); changed = True
            rel = new
        return rel

    def is_empty(self):
        """语言是否为空。"""
        rel = self._summary()
        # 空栈可达状态
        R0 = set(self.init_states)
        changed = True
        while changed:
            changed = False
            for (p, q) in rel:
                if p in R0 and q not in R0:
                    R0.add(q); changed = True
        # 任意栈可达状态：从空栈可达状态出发，call 后经 summary 可达
        sum_adj = {}
        for (p, q) in rel:
            sum_adj.setdefault(p, set()).add(q)
        reach = set(R0)
        changed = True
        while changed:
            changed = False
            for (p, c), targets in self.call_map.items():
                if p not in reach:
                    continue
                for (p2, g) in targets:
                    if p2 not in reach:
                        reach.add(p2); changed = True
                    for q in sum_adj.get(p2, ()):
                        if q not in reach:
                            reach.add(q); changed = True
        return not (reach & set(self.final_states))

    # ---------------- FA 衔接 ----------------

    @classmethod
    def from_fa(cls, fa):
        """把 FA（正则语言）嵌入为 VPA：全部符号视为 internal。"""
        m = cls(states=list(fa.states), init_states=set(fa.init_states),
                final_states=set(fa.final_states), name=f"vpa({fa.name})")
        m.int_charas = list(fa.charas)
        for (p, a), nxts in fa.trans_map.items():
            for q in nxts:
                m.add_internal(p, a, q)
        return m

    def _aligned_symbols(self, fa):
        """与 FA 对齐字母表：三类符号之并 ∪ FA 字符表。"""
        return sorted(set(self.charas) | set(fa.charas))

    def intersect_fa(self, fa):
        """VPA ∩ FA（正则语言交），结果仍是 VPA。"""
        union = self._aligned_symbols(fa)
        d = fa.copy()
        d.charas = union
        d = d.to_dfa(complete=True)

        new_states = [(ms, fs) for ms in self.states for fs in d.states]
        init = {(ms, fs) for ms in self.init_states for fs in d.init_states}
        final = {(ms, fs) for ms in self.final_states for fs in d.final_states}
        m = vpa(states=new_states, init_states=init, final_states=final,
                call_charas=list(self.call_charas),
                ret_charas=list(self.ret_charas),
                int_charas=list(self.int_charas),
                stack_charas=list(self.stack_charas),
                name=f"({self.name}&{fa.name})")

        for (p, c), targets in self.call_map.items():
            for (q, g) in targets:
                for fs in d.states:
                    for nfs in d.trans_map.get((fs, c), ()):
                        m.add_call((p, fs), c, (q, nfs), g)
        for (p, r, g), nxts in self.ret_map.items():
            for q in nxts:
                for fs in d.states:
                    for nfs in d.trans_map.get((fs, r), ()):
                        m.add_return((p, fs), r, g, (q, nfs))
        for (p, a), nxts in self.int_map.items():
            for q in nxts:
                for fs in d.states:
                    for nfs in d.trans_map.get((fs, a), ()):
                        m.add_internal((p, fs), a, (q, nfs))
        return m

    def is_subset_of_fa(self, fa):
        """VPA ⊆ FA。等价于 VPA ∩ FA^c = 空。"""
        union = self._aligned_symbols(fa)
        d = fa.copy()
        d.charas = union
        d = d.to_dfa(complete=True)
        comp = nfa(trans_map={k: set(v) for k, v in d.trans_map.items()},
                   charas=union, states=d.states.copy(),
                   init_states=d.init_states.copy(),
                   final_states=set(d.states) - d.final_states,
                   name=f"~{d.name}")
        return self.intersect_fa(comp).is_empty()

    # ---------------- VPA-VPA 运算 ----------------

    @staticmethod
    def _check_partition(a, b):
        """检查两个 VPA 对公共符号的 call/ret/internal 划分是否一致。"""
        for sym in set(a.call_charas) & (set(b.ret_charas) | set(b.int_charas)):
            raise ValueError(f"符号 {sym!r} 在两个 VPA 中的类型不一致")
        for sym in set(a.ret_charas) & (set(b.call_charas) | set(b.int_charas)):
            raise ValueError(f"符号 {sym!r} 在两个 VPA 中的类型不一致")
        for sym in set(a.int_charas) & (set(b.call_charas) | set(b.ret_charas)):
            raise ValueError(f"符号 {sym!r} 在两个 VPA 中的类型不一致")

    def union(self, other):
        """并集（VPA ∪ VPA，封闭）。"""
        self._check_partition(self, other)
        m = self.copy(name=f"({self.name}|{other.name})")
        off = {}
        for s in other.states:
            off[s] = m.add_states()
        for (p, c), targets in other.call_map.items():
            for (q, g) in targets:
                m.add_call(off[p], c, off[q], g)
        for (p, r, g), nxts in other.ret_map.items():
            for q in nxts:
                m.add_return(off[p], r, g, off[q])
        for (p, a), nxts in other.int_map.items():
            for q in nxts:
                m.add_internal(off[p], a, off[q])
        m.init_states |= {off[s] for s in other.init_states}
        m.final_states |= {off[s] for s in other.final_states}
        return m

    def __or__(self, other):
        return self.union(other)

    def intersect(self, other):
        """交集（VPA ∩ VPA，封闭）：对三类符号分别做乘积。"""
        self._check_partition(self, other)
        new_states = [(ps, qs) for ps in self.states for qs in other.states]
        init = {(ps, qs) for ps in self.init_states for qs in other.init_states}
        final = {(ps, qs) for ps in self.final_states for qs in other.final_states}
        m = vpa(states=new_states, init_states=init, final_states=final,
                call_charas=list(self.call_charas),
                ret_charas=list(self.ret_charas),
                int_charas=list(self.int_charas),
                stack_charas=[], name=f"({self.name}&{other.name})")

        for (p, c), t1 in self.call_map.items():
            for (p2, c2), t2 in other.call_map.items():
                if c != c2:
                    continue
                for (q1, g1) in t1:
                    for (q2, g2) in t2:
                        m.add_call((p, p2), c, (q1, q2), (g1, g2))
        for (p, r, g1), n1 in self.ret_map.items():
            for (p2, r2, g2), n2 in other.ret_map.items():
                if r != r2:
                    continue
                for q1 in n1:
                    for q2 in n2:
                        m.add_return((p, p2), r, (g1, g2), (q1, q2))
        for (p, a), n1 in self.int_map.items():
            for (p2, a2), n2 in other.int_map.items():
                if a != a2:
                    continue
                for q1 in n1:
                    for q2 in n2:
                        m.add_internal((p, p2), a, (q1, q2))
        return m

    def __and__(self, other):
        return self.intersect(other)

    # ---------------- 确定化与补集（summary 构造） ----------------

    def determinize(self):
        """summary 确定化，返回确定性 VPA。

        摘要（summary）为 (p, γ, q) 三元组集合：p --call/压 γ--> q。
        确定化 VPA 的状态为 (R, S_top)，R 为当前状态集，S_top 为栈顶摘要
        （或 BOT 表示空栈）；栈符号直接用 summary 或 BOT。
        """
        BOT = '__BOT__'

        def call_sum(c, R):
            return frozenset((p, g, q) for (p, cc), ts in self.call_map.items()
                             if cc == c and p in R for (q, g) in ts)

        def int_edges(a):
            return frozenset((p, q) for (p, aa), ts in self.int_map.items()
                             if aa == a for q in ts)

        def compose_int(S, a):
            E = int_edges(a)
            return frozenset((p, g, q) for (p, g, m) in S
                             for (m2, q) in E if m == m2)

        def net_effect(S, r):
            out = set()
            for (p, g, m) in S:
                for (m2, rr, g2), ts in self.ret_map.items():
                    if rr == r and g2 == g and m2 == m:
                        out |= {(p, q) for q in ts}
            return frozenset(out)

        def compose_rel(S, E):
            return frozenset((p, g, q) for (p, g, m) in S
                             for (m2, q) in E if m == m2)

        def d_int(R):
            return frozenset(q for p in R
                             for (pp, a), ts in self.int_map.items()
                             if pp == p for q in ts)

        def d_call(R, c):
            return frozenset(q for p in R
                             for (pp, cc), ts in self.call_map.items()
                             if pp == p and cc == c for (q, g) in ts)

        det = vpa(call_charas=list(self.call_charas), ret_charas=list(self.ret_charas),
                  int_charas=list(self.int_charas), name=f"det({self.name})")
        start = (frozenset(self.init_states), BOT)
        state_id = {start: det.add_states()}
        det.init_states = {state_id[start]}
        det.init_stack = (BOT,)
        all_syms = {BOT}
        det.stack_charas.append(BOT)

        def reg_state(nxt):
            if nxt not in state_id:
                state_id[nxt] = det.add_states()
                return True
            return False

        changed = True
        while changed:
            changed = False
            states_snapshot = list(state_id.keys())
            syms_snapshot = list(all_syms)
            for (R, S_top) in states_snapshot:
                sid = state_id[(R, S_top)]
                if R & set(self.final_states):
                    det.final_states.add(sid)
                # internal
                for a in self.int_charas:
                    Rn = d_int(R)
                    Sn = BOT if S_top == BOT else compose_int(S_top, a)
                    changed |= reg_state((Rn, Sn))
                    det.add_internal(sid, a, state_id[(Rn, Sn)])
                # call
                for c in self.call_charas:
                    Rn = d_call(R, c)
                    Sn = call_sum(c, R)
                    changed |= reg_state((Rn, Sn))
                    if S_top not in all_syms:
                        all_syms.add(S_top); changed = True
                    det.add_call(sid, c, state_id[(Rn, Sn)], S_top)
                # return
                for r in self.ret_charas:
                    if S_top == BOT:
                        continue
                    E = net_effect(S_top, r)
                    if not E:
                        continue
                    Rn = frozenset(q for (p, q) in E)
                    for X in syms_snapshot:
                        Sn = BOT if X == BOT else compose_rel(X, E)
                        changed |= reg_state((Rn, Sn))
                        if Sn not in all_syms:
                            all_syms.add(Sn); changed = True
                        det.add_return(sid, r, X, state_id[(Rn, Sn)])
        return det

    def complement(self):
        """补集：确定化后补全，再取反终态。"""
        det = self.determinize()
        # 补全：对每个 (状态, 符号) 缺的转移补到死状态
        dead = det.add_states()
        det.final_states.discard(dead)
        for st in list(det.states):
            for a in det.int_charas:
                if (st, a) not in det.int_map:
                    det.add_internal(st, a, dead)
        for st in list(det.states):
            for c in det.call_charas:
                if (st, c) not in det.call_map:
                    # 压一个"废"栈符号
                    det.add_call(st, c, dead, det.stack_charas[0])
        for st in list(det.states):
            for r in det.ret_charas:
                for g in det.stack_charas:
                    if (st, r, g) not in det.ret_map:
                        det.add_return(st, r, g, dead)
        # 死状态吸收态
        for a in det.int_charas:
            det.add_internal(dead, a, dead)
        for c in det.call_charas:
            det.add_call(dead, c, dead, det.stack_charas[0])
        for r in det.ret_charas:
            for g in det.stack_charas:
                det.add_return(dead, r, g, dead)
        det.name = f"~{self.name}"
        det.final_states = set(det.states) - set(det.final_states)
        return det

    def __neg__(self):
        return self.complement()

    def __le__(self, other):
        return self.is_subset_of(other)

    def _extend_to(self, call_charas, ret_charas, int_charas):
        """把 VPA 扩展到给定字符表分区（缺失符号补到死状态）。"""
        m = self.copy()
        dead = m.add_states()
        if not m.stack_charas:
            m.stack_charas.append('#')
        new_calls = [c for c in call_charas if c not in m.call_charas]
        new_rets = [r for r in ret_charas if r not in m.ret_charas]
        new_ints = [a for a in int_charas if a not in m.int_charas]
        for st in list(m.states):
            for c in new_calls:
                m.add_call(st, c, dead, m.stack_charas[0])
            for r in new_rets:
                for g in list(m.stack_charas):
                    m.add_return(st, r, g, dead)
            for a in new_ints:
                m.add_internal(st, a, dead)
        for c in call_charas:
            m.add_call(dead, c, dead, m.stack_charas[0])
        for r in ret_charas:
            for g in list(m.stack_charas):
                m.add_return(dead, r, g, dead)
        for a in int_charas:
            m.add_internal(dead, a, dead)
        m.call_charas = list(call_charas)
        m.ret_charas = list(ret_charas)
        m.int_charas = list(int_charas)
        return m

    def is_subset_of(self, other):
        """VPA ⊆ VPA（可判定）：对齐到并集字符表后 self ∩ ~other = 空。"""
        self._check_partition(self, other)
        uc = sorted(set(self.call_charas) | set(other.call_charas))
        ur = sorted(set(self.ret_charas) | set(other.ret_charas))
        ui = sorted(set(self.int_charas) | set(other.int_charas))
        a = self._extend_to(uc, ur, ui)
        b = other._extend_to(uc, ur, ui)
        return (a & b.complement()).is_empty()

    def equals(self, other):
        """VPA == VPA（可判定）。"""
        return self.is_subset_of(other) and other.is_subset_of(self)

    def __eq__(self, other):
        if not isinstance(other, vpa):
            return NotImplemented
        return self.equals(other)


# ---------------- 便捷构造 ----------------

def a_n_b_n(n_min=0):
    """经典非正则 VPL {a^n b^n : n >= n_min}。a=call，b=return。

    第一个 a 压 $（栈底标记），后续 a 压 #；b 弹 #，最后一个 b（弹 $）进入终态。
    这样"读到至少一个 a 但还没匹配完"时不在终态，避免误接受 'a'、'aab' 等。
    """
    m = vpa(call_charas=["a"], ret_charas=["b"], int_charas=[],
            states=[0, 1, 2], init_states={0}, final_states={0, 2},
            stack_charas=["#", "$"], name="a^n b^n")
    m.add_call(0, "a", 1, "$")     # 第一个 a 压栈底标记 $
    m.add_call(1, "a", 1, "#")     # 后续 a 压 #
    m.add_return(1, "b", "#", 1)   # b 弹 #
    m.add_return(1, "b", "$", 2)   # 最后一个 b 弹 $，进入终态
    if n_min == 0:
        m.final_states = {0, 2}    # 空串在状态 0
    else:
        m.final_states = {2}
    return m
