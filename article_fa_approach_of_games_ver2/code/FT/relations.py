"""
FT/relations.py —— 对 FT（有限状态转换器）所确定的二元关系的性质判定。

背景与判定边界（重要）：
    FT 的 nft/dft 定义的是【有理关系】(rational relation)。有理关系类对补集、
    交集【不封闭】，这决定了下列判定能否实现：

    · 可判定（能用正则语言运算实现）：
        空性、成员、定义域/值域（是正则语言）、定义域/值域的包含
        （封闭性、左全/全定义、满射）、函数性（右唯一）、单射性（左唯一）。
    · 不可判定（对一般有理关系）：
        自反、反自反、对称、反对称、传递，以及由它们组合出的
        预序、偏序、严格偏序、等价、全序、可比性。

    （注：若 FT 是【同步关系/自动关系】（逐字母转换器），上述性质都变得可判定；
    本包的 nft 是一般 FST，故它们不可判定。）

定义域（domain）参数：
    每个判定函数都有一个可选参数 domain（nfa/dfa，默认 None 表示全语言 Σ*）。
    关系仅在 domain 内定义：先检查关系在 domain 内是否封闭（定义域⊆domain 且
    值域⊆domain），不封闭则抛出 ValueError；封闭后所有判断都相对于 domain。
    约定：作二元关系分析时，通常要求 in_charas == out_charas（关系是"方"的）。
"""
from FA import nfa, dfa
from FT import nft, dft


class UndecidableError(NotImplementedError):
    """该性质对一般有理关系（FST）不可判定。"""


# ==================== 定义域处理 ====================

def _full_fa(charas, name="Sigma*"):
    """接受全语言 charas* 的 FA（单状态自环）。"""
    trans_map = {(0, chara): {0} for chara in charas}
    return nfa(trans_map=trans_map, charas=list(charas), states=[0],
               init_states={0}, final_states={0}, name=name)


def _normalize_domain(domain):
    """domain：nfa/dfa 或 None（全语言）。返回 (domain_fa_or_None)。"""
    if domain is None:
        return None
    if not isinstance(domain, nfa):
        raise TypeError(f"domain 必须是 nfa/dfa，得到 {type(domain).__name__}")
    return domain


def _check_closed(ft, domain):
    """检查关系在 domain 内封闭。返回 (dom_fa, im_fa)；不封闭抛 ValueError。"""
    dom = ft.domain()
    im = ft.image()
    if domain is None:
        return dom, im
    if not (dom <= domain):
        raise ValueError(
            f"关系在定义域内不封闭：定义域 L(dom({ft.name})) 不包含于 L({domain.name})")
    if not (im <= domain):
        raise ValueError(
            f"关系在定义域内不封闭：值域 L(im({ft.name})) 不包含于 L({domain.name})")
    return dom, im


def is_closed(ft, domain):
    """关系是否在 domain 内封闭（定义域⊆domain 且 值域⊆domain）。"""
    try:
        _check_closed(ft, _normalize_domain(domain))
        return True
    except ValueError:
        return False


# ==================== 可判定性质 ====================

def is_empty(ft):
    """关系是否为空（没有任何 (输入, 输出) 对）。可判定。"""
    return ft.is_empty()


def contains(ft, x, y):
    """(x, y) 是否在关系中。可判定。"""
    return ft.is_legal_pair(x, y)


def domain(ft):
    """定义域（输入语言）的 FA。可判定（返回正则语言）。"""
    return ft.domain()


def image(ft):
    """值域（输出语言）的 FA。可判定（返回正则语言）。"""
    return ft.image()


def is_left_total(ft, domain=None):
    """左全（处处有定义）：∀x∈domain ∃y (x,y)∈R。可判定：domain ⊆ dom(R)。"""
    d = _normalize_domain(domain)
    dom, _ = _check_closed(ft, d)
    if d is None:
        d = _full_fa(ft.in_charas, name="Sigma_in*")
    return d <= dom


def is_surjective(ft, domain=None):
    """满射（映到 domain）：∀y∈domain ∃x (x,y)∈R。可判定：domain ⊆ im(R)。"""
    d = _normalize_domain(domain)
    _, im = _check_closed(ft, d)
    if d is None:
        d = _full_fa(ft.out_charas, name="Sigma_out*")
    return d <= im


# ==================== 函数性与单射性（可判定，延迟算法） ====================

def _prefix(a, b):
    """a 是否为 b 的前缀（兼容 str 与 tuple 词）。"""
    return b[:len(a)] == a


def _combine(x, y, max_delay):
    """比较两个已产出输出 x、y（x=run1，y=run2），返回新的延迟状态。

    返回：('=',) 相等；('+', w) run2 领先 w；('-', w) run1 领先 w；('div',) 已分歧。
    """
    if x == y:
        return ('=',)
    if len(x) < len(y):
        if _prefix(x, y):
            w = y[len(x):]
            if len(w) > max_delay:
                raise OverflowError("延迟过长：函数性判定需要更大的 max_delay（理论上有界，"
                                    "此处为安全上限）")
            return ('+', w)
        return ('div',)
    else:
        if _prefix(y, x):
            w = x[len(y):]
            if len(w) > max_delay:
                raise OverflowError("延迟过长：函数性判定需要更大的 max_delay（理论上有界，"
                                    "此处为安全上限）")
            return ('-', w)
        return ('div',)


def _delay_update(delay, u, v, max_delay):
    """一次转移（run1 追加输出 u，run2 追加输出 v）后的新延迟。"""
    kind = delay[0]
    if kind == 'div':
        return delay
    if kind == '=':
        return _combine(u, v, max_delay)
    if kind == '+':
        # run1 累积输出 OUT1，run2 累积输出 OUT1·w；新增后比较 u 与 w·v
        w = delay[1]
        return _combine(u, w + v, max_delay)
    # kind == '-'
    # run1 累积输出 OUT2·w，run2 累积输出 OUT2；新增后比较 w·u 与 v
    w = delay[1]
    return _combine(w + u, v, max_delay)


def _final_diverges(ft, p, q, delay):
    """在终止状态对 (p,q) 处，是否存在两个不同的最终输出（即函数性被破坏）。"""
    Fp = ft.final_outputs.get(p, set())
    Fq = ft.final_outputs.get(q, set())
    kind = delay[0]
    if kind == 'div':
        return True
    if kind == '=':
        return any(f1 != f2 for f1 in Fp for f2 in Fq)
    if kind == '+':
        w = delay[1]
        return any(f1 != w + f2 for f1 in Fp for f2 in Fq)
    # kind == '-'
    w = delay[1]
    return any(w + f1 != f2 for f1 in Fp for f2 in Fq)


def is_functional(ft, max_delay=None):
    """函数性（右唯一）：∀x 至多一个 y 使 (x,y)∈R。可判定（延迟算法）。

    max_delay 为延迟词长度的安全上限；None 时按最大输出长度自动取 4·L+8（L≤ 时取 16）。
    """
    try:
        std = ft.to_standard()
    except OverflowError:
        # 存在输出不为空的 ε-环 ⟹ 某个输入有无穷多个象 ⟹ 非函数
        return False

    L = max([len(u) for targets in std.trans_map.values() for (_, u) in targets]
            + [len(w) for ws in std.final_outputs.values() for w in ws] + [0])
    if max_delay is None:
        max_delay = max(16, 4 * L + 8)

    init = list(std.init_states)
    frontier = [(p, q, ('=',)) for p in init for q in init]
    visited = set()

    while frontier:
        cfg = frontier.pop()
        if cfg in visited:
            continue
        visited.add(cfg)
        p, q, delay = cfg

        if p in std.final_outputs and q in std.final_outputs:
            if _final_diverges(std, p, q, delay):
                return False

        for a in std.in_charas:
            for (p2, u) in std.trans_map.get((p, a), ()):
                for (q2, v) in std.trans_map.get((q, a), ()):
                    new_delay = _delay_update(delay, u, v, max_delay)
                    frontier.append((p2, q2, new_delay))

    return True


def is_injective(ft, max_delay=None):
    """单射性（左唯一）：∀y 至多一个 x 使 (x,y)∈R。可判定（= 逆的函数性）。"""
    return is_functional(ft.inverse(), max_delay=max_delay)


def is_bijective(ft, max_delay=None):
    """双射性（偏函数且左唯一）：既是函数又是单射。可判定。"""
    return is_functional(ft, max_delay=max_delay) and is_injective(ft, max_delay=max_delay)


# ==================== 不可判定性质（对一般有理关系） ====================

def _undecidable(name):
    raise UndecidableError(
        f"性质「{name}」对一般有理关系（FST）不可判定：它需要对有理关系取补/交/包含，"
        f"而有理关系类对这些运算不封闭。若转换器是同步关系（逐字母转换器），则可判定。")


def is_reflexive(ft, domain=None):
    """自反性：∀x∈domain (x,x)∈R。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("自反性")


def is_irreflexive(ft, domain=None):
    """反自反性：∀x∈domain (x,x)∉R。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("反自反性")


def is_symmetric(ft, domain=None):
    """对称性：R ⊆ R⁻¹。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("对称性")


def is_antisymmetric(ft, domain=None):
    """反对称性：R ∩ R⁻¹ ⊆ Id。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("反对称性")


def is_transitive(ft, domain=None):
    """传递性：R∘R ⊆ R。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("传递性")


def is_preorder(ft, domain=None):
    """预序：自反 + 传递。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("预序")


def is_partial_order(ft, domain=None):
    """偏序：自反 + 反对称 + 传递。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("偏序")


def is_strict_order(ft, domain=None):
    """严格偏序：反自反 + 传递。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("严格偏序")


def is_equivalence(ft, domain=None):
    """等价关系：自反 + 对称 + 传递。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("等价关系")


def is_total_order(ft, domain=None):
    """全序：偏序 + 可比（R ∪ R⁻¹ = domain×domain）。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("全序")


def is_complete(ft, domain=None):
    """可比性/完备性：∀x,y∈domain (x,y)∈R ∨ (y,x)∈R。不可判定。"""
    _check_closed(ft, _normalize_domain(domain))
    _undecidable("可比性(完备性)")


# ==================== 判定表 ====================

PROPERTY_TABLE = [
    # (性质, 函数, 可判定?, 判据/原因)  —— 原因用 ASCII 符号，避免控制台编码问题
    ("空性", "is_empty", True, "R 为空"),
    ("成员", "contains", True, "(x,y) in R"),
    ("定义域", "domain", True, "dom(R) 是正则语言"),
    ("值域", "image", True, "im(R) 是正则语言"),
    ("封闭性", "is_closed", True, "dom(R)<=D 且 im(R)<=D（正则包含）"),
    ("左全(全定义)", "is_left_total", True, "D <= dom(R)（正则包含）"),
    ("满射", "is_surjective", True, "D <= im(R)（正则包含）"),
    ("函数性(右唯一)", "is_functional", True, "延迟算法（可判定）"),
    ("单射性(左唯一)", "is_injective", True, "逆的函数性（可判定）"),
    ("双射性", "is_bijective", True, "函数性 and 单射性"),
    ("自反性", "is_reflexive", False, "Id_D <= R（需补/交，不可判定）"),
    ("反自反性", "is_irreflexive", False, "Id_D 与 R 不交（不可判定）"),
    ("对称性", "is_symmetric", False, "R <= R^-1（有理关系包含不可判定）"),
    ("反对称性", "is_antisymmetric", False, "R 交 R^-1 <= Id（不可判定）"),
    ("传递性", "is_transitive", False, "R o R <= R（不可判定）"),
    ("预序", "is_preorder", False, "自反+传递"),
    ("偏序", "is_partial_order", False, "自反+反对称+传递"),
    ("严格偏序", "is_strict_order", False, "反自反+传递"),
    ("等价关系", "is_equivalence", False, "自反+对称+传递"),
    ("全序", "is_total_order", False, "偏序+可比"),
    ("可比性(完备)", "is_complete", False, "R 并 R^-1 = D x D"),
]


def print_property_table():
    """打印可判定/不可判定的性质表。"""
    print("FST 二元关系性质判定表（nft/dft = 一般有理关系）：\n")
    print(f"  {'性质':<16}{'函数':<18}{'可判定':<6} 判据/原因")
    print("  " + "-" * 70)
    for name, fn, decidable, reason in PROPERTY_TABLE:
        mark = "是" if decidable else "否"
        print(f"  {name:<16}{fn:<18}{mark:<6} {reason}")
    print("\n  说明：'否' = 对一般有理关系不可判定（对同步/自动关系则都可判定）。")


__all__ = [
    "UndecidableError", "is_empty", "contains", "domain", "image", "is_closed",
    "is_left_total", "is_surjective", "is_functional", "is_injective", "is_bijective",
    "is_reflexive", "is_irreflexive", "is_symmetric", "is_antisymmetric", "is_transitive",
    "is_preorder", "is_partial_order", "is_strict_order", "is_equivalence",
    "is_total_order", "is_complete", "print_property_table", "PROPERTY_TABLE",
]
