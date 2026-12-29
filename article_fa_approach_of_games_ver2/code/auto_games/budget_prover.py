#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
budget_prover.py — 对有偏 octal 游戏自动证明三类性质：

  * complete 完全预算：无 switch（预算 f 处处有定义）且混合符号；
  * almost   几乎预算：开关集有限且冷预算混合符号；
  * partial  部分预算：在 {a,b} 上有局部预算（f(a)f(b)<0）。

证明方法（每类都拆成有限个环节，每环是有限计算）：

  完全预算 ：(1) 最简整数递推算 f 到界 H；(2) 验证无 switch 并做"最终周期"确认
             （switch 结构最终周期 ⟹ 无 switch 到界外也成立）；(3) 验证混合符号。
  几乎预算 ：(1) 找 switch 堆；(2) 确认开关集有限（最终周期确认尾部全冷）；
             (3) 算每个 switch 的值（星/开关/复杂）并给出"和规则"；(4) 冷预算；
             (5) 验证混合符号。
  部分预算 ：(1) 搜 (a,b) 与预算 f(a),f(b)（有限搜索）；(2) 用 pycgt 算游戏值
             G(a),G(b)；(3) 验证零游戏对消 |f(b)|·G(a)+|f(a)|·G(b)=0；(4) 验证符号。

CGT 基础设施用 pycgt（规范形、比较、热值、stop、温度）。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from fractions import Fraction
from math import gcd

import pycgt
from pycgt import (DOWN, STAR, UP, ZERO, Outcome, Relation, as_number, compare,
                   equals, is_hot, is_infinitesimal, is_number, left_stop,
                   right_stop, game as mk, outcome as cgt_outcome, render,
                   switch as mk_switch, temperature)

import auto_games
from auto_games.octal_games import partizan_octal_game, enum_multiheap

auto_games.OUTCOME = True

INF = 10 ** 9


# ==================== 证明结果 ====================

@dataclass
class Step:
    name: str
    value: object = None
    detail: str = ""


@dataclass
class Proof:
    code: str
    kind: str                      # "complete" / "almost" / "partial" / "trivial"
    holds: bool
    steps: list = field(default_factory=list)
    conclusion: str = ""

    def __repr__(self):
        return f"Proof({self.code}, {self.kind}, holds={self.holds}, {len(self.steps)} steps)"


def _step(steps, name, value, detail=""):
    steps.append(Step(name, value, detail))
    return value


# ==================== 游戏值（pycgt） ====================

def heap_value(game, h, memo=None):
    """把 partizan octal 的堆 h 转成 pycgt 规范形 Game。"""
    if memo is None:
        memo = {}
    if h in memo:
        return memo[h]
    L = []
    R = []
    for (_, nb) in game.get_next_words(("L", (h,))):
        s = ZERO
        for x in nb:
            s = s + heap_value(game, x, memo)
        L.append(s)
    for (_, nb) in game.get_next_words(("R", (h,))):
        s = ZERO
        for x in nb:
            s = s + heap_value(game, x, memo)
        R.append(s)
    v = mk(L, R)
    memo[h] = v
    return v


def is_positive(G):
    return compare(G, ZERO) is Relation.GREATER


def is_negative(G):
    return compare(G, ZERO) is Relation.LESS


# ==================== 通用小工具 ====================

def is_trivial(game):
    return any(not any(game.legal_tooks[t]) for t in game.tags)


def _outcome(game, M):
    sL = game.get_sg(("L", M))
    sR = game.get_sg(("R", M))
    if sL == 1 and sR == 1:
        return "N"
    if sL == 1:
        return "L"
    if sR == 1:
        return "R"
    return "P"


def _mixed(f):
    vals = [v for v in f.values() if v is not None]
    return any(v > 0 for v in vals) and any(v < 0 for v in vals)


# ==================== 环节：switch 结构与最终周期（块 1） ====================

def _switch_flags(game, H):
    """堆 1..H 的 switch 标志序列（1 = L>R 热，0 = 冷）。

    用"skip"递推：switch 堆的 f 记 None，走法产生 switch 堆则跳过。
    对无 switch 的前缀与 compute_f 一致。
    """
    f = {}
    hot = []
    flags = []
    for h in range(1, H + 1):
        L = -INF
        for (_, nb) in game.get_next_words(("L", (h,))):
            if any(x in hot for x in nb):
                continue
            L = max(L, 1 + sum(f.get(x, 0) for x in nb))
        R = INF
        for (_, nb) in game.get_next_words(("R", (h,))):
            if any(x in hot for x in nb):
                continue
            R = min(R, -1 + sum(f.get(x, 0) for x in nb))
        if L > R:
            flags.append(1)
            hot.append(h)
            f[h] = None
        else:
            flags.append(0)
            f[h] = 0 if (L <= 0 <= R) else (L if L > 0 else R)
    return flags


def _ultimate_period(seq, min_confirm=2):
    """找最小 (preperiod, period)，使 seq[h]==seq[h-period] 对 h>=preperiod。"""
    n = len(seq)
    for p in range(n):
        for t in range(1, n - p):
            if p + min_confirm * t > n:
                continue
            if all(seq[h] == seq[h - t] for h in range(p + t, n)):
                return (p, t)
    return None


def _confirm_switch_tail(game, allowed_switches, H=256, min_confirm=2):
    """确认：switch 只出现在 allowed_switches 中，且尾部（最终周期内）全冷。

    返回 (ok, preperiod, period)。依据：switch 结构最终周期（octal 游戏）。
    """
    flags = _switch_flags(game, H)
    pp = _ultimate_period(flags, min_confirm)
    if pp is None:
        return (False, None, None)
    p, t = pp
    tail_cold = not any(flags[p:])            # 尾部（h>=p+1）全冷
    pre_ok = all(flags[i] == 0 or (i + 1) in allowed_switches for i in range(p))
    return (tail_cold and pre_ok, p, t)


# ==================== 环节：switch 分类与"和规则"（块 2） ====================

def _classify_switch(game, h, memo=None):
    """分类"预算 switch"堆 h 的**游戏值**。返回 (kind, game, stops)。

    kind ∈ {'star', 'number', 'switch', 'infinitesimal'}：
      * star          游戏值是星 *（{0|0}），和规则 = 奇偶；
      * number        游戏值是数（如 -1/2），其实"游戏意义"上冷，按数贡献；
      * switch        热开关 {a|b}（a>b），和规则 = 温度（stops）；
      * infinitesimal 上/下无穷小（↑/↓ 等），和规则 = up-倍数（原子重量）。

    注意：预算递推的"switch"（最简整数 L>R）与游戏值的"switch"（热局）**不同**；
    这里用游戏值（pycgt），因为只有它决定 disjunctive sum 的结局。
    """
    gv = heap_value(game, h, memo)
    if equals(gv, STAR):
        return ("star", gv, (Fraction(0), Fraction(0)))
    if is_number(gv):
        val = as_number(gv)
        return ("number", gv, (val, val))
    a = left_stop(gv)
    b = right_stop(gv)
    if is_hot(gv) and a > b:
        return ("switch", gv, (a, b))
    return ("infinitesimal", gv, (a, b))


def switch_sum_rule(kind, stops, m, n):
    """m 份 switch + 冷预算 n 的结局（"和规则"）。

    star          ：m 偶 → sign(n)；m 奇 → n>0 L / n<0 R / n=0 N。
    number        ：m 份数 g → 冷值 + m·g，按 sign 判（g 用 Fraction）。
    switch        ：{a|b}（a>b）→ n > -m·b L；n < -m·a R；否则 N。
    infinitesimal ：需要原子重量（up-倍数），此处返回 None 表示需精确值。
    """
    if kind == "star":
        if m % 2 == 0:
            return "L" if n > 0 else ("R" if n < 0 else "P")
        return "L" if n > 0 else ("R" if n < 0 else "N")
    if kind == "number":
        g = stops[0]            # Fraction
        v = n + m * g
        return "L" if v > 0 else ("R" if v < 0 else "P")
    if kind == "switch":
        a, b = stops
        if n > -m * b:
            return "L"
        if n < -m * a:
            return "R"
        return "N"
    return None  # infinitesimal：需 up-倍数


# ==================== ① 完全预算 ====================

def prove_complete_budgetary(game, H=64, tail_H=256):
    steps = []
    f = game.compute_f(H)
    _step(steps, "compute_f(H)", "非 None" if f is not None else "None（有 switch）")
    if f is None:
        return Proof(game.code, "complete", False, steps, "存在 switch，非完全预算")

    # 最终周期确认（块 1）
    ok, p, t = _confirm_switch_tail(game, set(), H=tail_H)
    _step(steps, f"switch 结构最终周期确认（H={tail_H}）", ok,
          f"preperiod={p}, period={t}, 尾部全冷={ok}")

    mixed = _mixed(f)
    _step(steps, "混合符号", mixed)

    return Proof(game.code, "complete", mixed and ok, steps,
                 "完全预算：无 switch（周期确认）且 f 混合，结局 = sign(Σ f(h))")


# ==================== ② 几乎预算 ====================

def prove_almost_budgetary(game, H=64, tail_H=256):
    steps = []

    f, hot = game._find_switch_heaps(H, misere=False)
    _step(steps, "switch 堆", sorted(hot) if hot else "无")

    if not hot:
        return Proof(game.code, "almost", False, steps, "无 switch，是（完全）预算而非几乎")

    # 开关集有限：只允许已在 hot 中出现的 switch，且最终周期内全冷（块 1）
    ok_tail, p, t = _confirm_switch_tail(game, set(hot), H=tail_H)
    _step(steps, f"switch 集有限（最终周期确认，H={tail_H}）", ok_tail,
          f"preperiod={p}, period={t}")

    # 每个 switch 的分类与和规则（块 2）
    memo = {}
    rules = []
    for h in sorted(hot):
        kind, gv, stops = _classify_switch(game, h, memo)
        rules.append((h, kind, stops, render(gv)))
        _step(steps, f"switch 值 G({h})", f"{render(gv)} [{kind}]",
              f"stops={stops}")

    mixed = _mixed(f)
    _step(steps, "冷预算混合符号", mixed)

    holds = ok_tail and mixed
    return Proof(game.code, "almost", holds, steps,
                 "几乎预算：开关集有限（周期确认）且冷预算混合；"
                 "和规则见 switch 值（星按奇偶，开关按 stops）")


# ==================== ③ 部分预算 ====================

def _check_local_budget(game, a, b, N):
    cells = []
    for m in range(N + 1):
        for n in range(N + 1):
            cells.append(((m, n), _outcome(game, (a,) * m + (b,) * n)))
    for p in range(1, N + 1):
        for q in range(1, N + 1):
            if gcd(p, q) != 1:
                continue
            for (pa, qb) in ((p, -q), (-p, q)):
                ok = True
                for (m, n), o in cells:
                    v = m * pa + n * qb
                    pred = "L" if v > 0 else ("R" if v < 0 else "P")
                    if pred != o:
                        ok = False
                        break
                if ok:
                    return (pa, qb)
    return None


def prove_partial_budgetary(game, max_heap=7, N=6):
    steps = []

    found = None
    for a in range(2, max_heap + 1):
        for b in range(1, a):
            f = _check_local_budget(game, a, b, N)
            if f is not None:
                found = (a, b, f[0], f[1])
                break
        if found:
            break
    _step(steps, "搜索 (a,b) 与预算 f(a),f(b)", found if found else "未找到")

    if not found:
        return Proof(game.code, "partial", False, steps, "在范围内未找到局部预算")

    a, b, fa, fb = found
    _step(steps, "预算", (fa, fb), f"a={a} b={b} f(a)={fa} f(b)={fb} 异号={fa*fb<0}")

    memo = {}
    Ga = heap_value(game, a, memo)
    Gb = heap_value(game, b, memo)
    _step(steps, f"游戏值 G({a})", render(Ga))
    _step(steps, f"游戏值 G({b})", render(Gb))

    ca, cb = abs(fb), abs(fa)
    s = ZERO
    for _ in range(ca):
        s = s + Ga
    for _ in range(cb):
        s = s + Gb
    is_zero = equals(s, ZERO)
    _step(steps, f"零游戏对消 {ca}·G({a}) + {cb}·G({b})", render(s),
          "= 0 ✓" if is_zero else "≠ 0 ✗")

    pos_a = is_positive(Ga)
    neg_b = is_negative(Gb)
    _step(steps, "符号", (pos_a, neg_b), f"G({a})>0={pos_a}, G({b})<0={neg_b}")

    holds = is_zero and pos_a and neg_b and (fa * fb < 0)

    return Proof(game.code, "partial", holds, steps,
                 f"部分预算：outcome({a}^m {b}^n) = sign(m·{fa} + n·{fb})"
                 if holds else "部分预算验证失败")


# ==================== 调度 ====================

def prove(game, max_heap=7, N=6, H=64, tail_H=256):
    """依次尝试三类性质，返回命中的（首个成立的）证明。"""
    if is_trivial(game):
        return Proof(game.code, "trivial", True, [Step("trivial", True)],
                     "有一方无合法走法，平凡")
    p = prove_complete_budgetary(game, H, tail_H)
    if p.holds:
        return p
    p = prove_almost_budgetary(game, H, tail_H)
    if p.holds:
        return p
    return prove_partial_budgetary(game, max_heap, N)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    for code in ["0.1:0.01", "0.11:0.03", "0.14:0.12", "0.72:0.31", "0.13:0.02"]:
        g = partizan_octal_game(code, terminal_sg=0)
        p = prove(g)
        print(f"{code}: {p.kind}, holds={p.holds}")
        for s in p.steps:
            print(f"    [{s.name}] {s.value}  {s.detail}")
        print(f"    结论: {p.conclusion}")
        print()
