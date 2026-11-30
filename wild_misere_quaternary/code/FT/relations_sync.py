"""
FT/relations_sync.py —— 对逐字母（同步/letter-to-letter）转换器确定的关系的可判定性质。

背景：逐字母转换器（每转移读 1 个符号、写 1 个符号，无 ε-转移，终止输出为空，
且输入/输出字符表相同）确定的是【同步关系（自动关系）】，它对补、交封闭，
因此 relations.py 中对一般 FST 不可判定的那些代数结构性质，这里都【可判定】。

语义（填充）：
    关系 R ⊆ Σ* × Σ*（Σ = 输入/输出字符表）。逐字母转换器在等长配对下读/写；
    长度不等时用填充符 pad 对齐。约定 pad 为字符表中的符号（默认：字符表含 '#'
    则取 '#'，否则取字符表首个符号）。关系定义为：去掉两侧末尾 pad 后的配对。

函数签名：is_xxx_sync(ft, domain=None, pad=None)
    ft       ：nft/dft（必须满足"逐字母"条件，否则抛 ValueError）
    domain   ：nfa/dfa（关系的地集），None 表示全语言 Σ*
    pad      ：填充符，None 时按上述默认规则取
"""
from collections import deque

from FA import nfa, dfa
from FT import nft, dft


# ==================== 校验与转换 ====================

def _resolve_pad(ft, pad):
    """确定填充符：默认 字符表含 '#' 则取 '#'，否则取字符表首个符号。"""
    if pad is not None:
        return pad
    Sigma = ft.in_charas
    return '#' if '#' in Sigma else Sigma[0]


def _check_letter_to_letter(ft):
    """检查 ft 是否为逐字母转换器；不满足则抛 ValueError。"""
    if not isinstance(ft, nft):
        raise TypeError(f"ft 必须是 nft/dft，得到 {type(ft).__name__}")
    if ft.has_eps():
        raise ValueError("逐字母转换器不允许 ε-转移（空转变）")
    for (state, a), targets in ft.trans_map.items():
        if len(a) == 0:
            raise ValueError("逐字母转换器不允许输入 ε")
        for (nxt, out) in targets:
            if len(out) != 1:
                raise ValueError(f"逐字母转换器每个转移应恰好写 1 个符号，得到输出 {out!r}")
    for state, words in ft.final_outputs.items():
        for w in words:
            if len(w) != 0:
                raise ValueError(f"逐字母转换器终止输出应为空，得到 {w!r}")
    if set(ft.in_charas) != set(ft.out_charas):
        raise ValueError("逐字母转换器要求输入/输出字符表相同（同一集合上的二元关系）")


def _paired_fa(ft):
    """逐字母 nft → 配对字符表 (Σ×Σ) 上的 FA（等长配对读/写）。"""
    trans_map = {}
    for (state, a), targets in ft.trans_map.items():
        for (nxt, out) in targets:
            b = out if ft.out_word_type is str else out[0]
            trans_map.setdefault((state, (a, b)), set()).add(nxt)
    charas = sorted({pair for (state, pair) in trans_map}, key=str)
    return nfa(trans_map=trans_map, charas=charas, states=list(ft.states),
               init_states=set(ft.init_states),
               final_states=set(ft.final_outputs), name=f"pair({ft.name})")


def _swap_pairs(fa):
    """交换配对字符 (a,b) → (b,a)，得到逆关系 R^{-1}。"""
    trans_map = {}
    for (state, pair), targets in fa.trans_map.items():
        trans_map[(state, (pair[1], pair[0]))] = set(targets)
    charas = sorted({(pair[1], pair[0]) for pair in fa.charas}, key=str)
    return nfa(trans_map=trans_map, charas=charas, states=list(fa.states),
               init_states=set(fa.init_states), final_states=set(fa.final_states),
               name=f"inv({fa.name})")


def _pad_star_fa(pad):
    """接受 pad* 的 FA。"""
    return nfa(trans_map={(0, pad): {0}}, charas=[pad], states=[0],
               init_states={0}, final_states={0}, name="pad*")


def _pad_extend(D_fa, pad):
    """把 Σ 上的 FA 扩展到 D·pad*（在终止状态加 pad 自环）。"""
    new = D_fa.copy()
    if pad not in new.charas:
        new.charas.append(pad)
    for st in new.final_states:
        new.add_trans((st, pad), st)
    new.name = f"({D_fa.name})pad*"
    return new


def _diagonal_fa(D_fa):
    """把 Σ 上的 FA 对角化到配对字符表 (Σ×Σ)：a → (a,a)。"""
    trans_map = {}
    for (state, a), targets in D_fa.trans_map.items():
        trans_map[(state, (a, a))] = set(targets)
    charas = sorted({(a, a) for a in D_fa.charas}, key=str)
    return nfa(trans_map=trans_map, charas=charas, states=list(D_fa.states),
               init_states=set(D_fa.init_states), final_states=set(D_fa.final_states),
               name=f"diag({D_fa.name})")


def _identity_paired(D_fa, pad):
    """Id_D = {(u,u) : u∈D} 的配对 FA（含对称填充：u·pad^k ↔ u·pad^k）。"""
    return _diagonal_fa(_pad_extend(D_fa, pad))


def _universal_paired(D_fa, pad):
    """D×D = {(u,v) : u,v∈D} 的配对 FA（含填充）。"""
    D_pad = _pad_extend(D_fa, pad)
    return D_pad * D_pad  # 笛卡尔积：等长配对，两侧都 ∈ D·pad*


def _compose_paired(R, S):
    """R∘S 的配对 FA（三轨乘积：中间词一致对齐填充）。"""
    Sigma = sorted({c for pair in R.charas + S.charas for c in pair}, key=str)

    R_by_second = {}
    for (st, (a, b)), targets in R.trans_map.items():
        for nxt in targets:
            R_by_second.setdefault((st, b), set()).add((a, nxt))
    S_by_first = {}
    for (st, (b, c)), targets in S.trans_map.items():
        for nxt in targets:
            S_by_first.setdefault((st, b), set()).add((c, nxt))

    init = {(r, s) for r in R.init_states for s in S.init_states}
    trans_map = {}
    final = set()
    visited = set()
    queue = deque(sorted(init, key=str))
    while queue:
        rs = queue.popleft()
        if rs in visited:
            continue
        visited.add(rs)
        r, s = rs
        if r in R.final_states and s in S.final_states:
            final.add(rs)
        for b in Sigma:
            for (a, r2) in R_by_second.get((r, b), ()):
                for (c, s2) in S_by_first.get((s, b), ()):
                    nxt = (r2, s2)
                    trans_map.setdefault((rs, (a, c)), set()).add(nxt)
                    if nxt not in visited:
                        queue.append(nxt)

    charas = sorted({(a, c) for (rs, (a, c)) in trans_map}, key=str)
    return nfa(trans_map=trans_map, charas=charas, states=list(visited),
               init_states=set(init), final_states=final,
               name=f"({R.name}o{S.name})")


def _normalize_domain(ft, domain):
    """domain：nfa/dfa 或 None（全语言 Σ*）。返回 FA。"""
    if domain is None:
        return nfa(trans_map={(0, c): {0} for c in ft.in_charas}, charas=list(ft.in_charas),
                   states=[0], init_states={0}, final_states={0}, name="Sigma*")
    if not isinstance(domain, nfa):
        raise TypeError(f"domain 必须是 nfa/dfa，得到 {type(domain).__name__}")
    return domain


def _prep(ft, domain, pad):
    """校验 + 解析参数，返回 (paired_fa R, domain_fa D, pad)。"""
    _check_letter_to_letter(ft)
    pad = _resolve_pad(ft, pad)
    R = _paired_fa(ft)
    D = _normalize_domain(ft, domain)
    return R, D, pad


# ==================== 可判定性质（同步关系） ====================

def is_reflexive_sync(ft, domain=None, pad=None):
    """自反性：∀x∈domain (x,x)∈R。可判定。"""
    R, D, pad = _prep(ft, domain, pad)
    return _identity_paired(D, pad) <= R


def is_irreflexive_sync(ft, domain=None, pad=None):
    """反自反性：∀x∈domain (x,x)∉R。可判定。"""
    R, D, pad = _prep(ft, domain, pad)
    return (_identity_paired(D, pad) & R).is_empty()


def is_symmetric_sync(ft, domain=None, pad=None):
    """对称性：R ⊆ R⁻¹。可判定。"""
    R, D, pad = _prep(ft, domain, pad)
    return R <= _swap_pairs(R)


def is_antisymmetric_sync(ft, domain=None, pad=None):
    """反对称性：R ∩ R⁻¹ ⊆ Id_D。可判定。"""
    R, D, pad = _prep(ft, domain, pad)
    return (R & _swap_pairs(R)) <= _identity_paired(D, pad)


def is_transitive_sync(ft, domain=None, pad=None):
    """传递性：R∘R ⊆ R。可判定。"""
    R, D, pad = _prep(ft, domain, pad)
    return _compose_paired(R, R) <= R


def is_complete_sync(ft, domain=None, pad=None):
    """可比性/完备性：R ∪ R⁻¹ = D×D。可判定。"""
    R, D, pad = _prep(ft, domain, pad)
    uni = R | _swap_pairs(R)
    return (uni <= _universal_paired(D, pad)) and (_universal_paired(D, pad) <= uni)


def is_preorder_sync(ft, domain=None, pad=None):
    """预序：自反 + 传递。"""
    R, D, pad = _prep(ft, domain, pad)
    return (_identity_paired(D, pad) <= R) and (_compose_paired(R, R) <= R)


def is_partial_order_sync(ft, domain=None, pad=None):
    """偏序：自反 + 反对称 + 传递。"""
    R, D, pad = _prep(ft, domain, pad)
    Id = _identity_paired(D, pad)
    return (Id <= R) and ((R & _swap_pairs(R)) <= Id) and (_compose_paired(R, R) <= R)


def is_strict_order_sync(ft, domain=None, pad=None):
    """严格偏序：反自反 + 传递。"""
    R, D, pad = _prep(ft, domain, pad)
    return ((_identity_paired(D, pad) & R).is_empty()) and (_compose_paired(R, R) <= R)


def is_equivalence_sync(ft, domain=None, pad=None):
    """等价关系：自反 + 对称 + 传递。"""
    R, D, pad = _prep(ft, domain, pad)
    Id = _identity_paired(D, pad)
    return (Id <= R) and (R <= _swap_pairs(R)) and (_compose_paired(R, R) <= R)


def is_total_order_sync(ft, domain=None, pad=None):
    """全序：偏序 + 可比。"""
    R, D, pad = _prep(ft, domain, pad)
    Id = _identity_paired(D, pad)
    if not (Id <= R) or not ((R & _swap_pairs(R)) <= Id) or not (_compose_paired(R, R) <= R):
        return False
    uni = R | _swap_pairs(R)
    return (uni <= _universal_paired(D, pad)) and (_universal_paired(D, pad) <= uni)


__all__ = [
    "is_reflexive_sync", "is_irreflexive_sync", "is_symmetric_sync",
    "is_antisymmetric_sync", "is_transitive_sync", "is_complete_sync",
    "is_preorder_sync", "is_partial_order_sync", "is_strict_order_sync",
    "is_equivalence_sync", "is_total_order_sync",
]
