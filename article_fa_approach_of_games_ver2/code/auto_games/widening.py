"""
auto_games/widening.py：用不动点迭代（逆向归纳）+ 外推/加宽求结局自动机。

这是 get_sg_fa（后缀/同余测试）之外的"另一条途径"：
  1. 逆向归纳不动点迭代（半算法）：按"秩（remoteness，到终局的步数）"逐层确定局面。
     FA 层的朴素迭代对秩无界的游戏通常不收敛，且相等检查（补+交）易状态爆炸，
     故此处只做有界迭代、不检查精确收敛。
  2. 外推/加宽：对词级（单堆）结局序列做"最终周期"检测，外推出候选自动机。
  3. verify_fa：验证候选（可判定），验证通过即证明找到了正确的结局自动机。
"""
from FA import nfa, dfa


def _empty_fa(charas):
    """空语言 FA。"""
    return nfa(trans_map={}, charas=list(charas), states=[0],
               init_states={0}, final_states=set(), name="empty")


# ==================== 1. 不动点迭代（逆向归纳，有界） ====================

def get_sg_fa_fixpoint(game, max_steps=20, print_progress=False):
    """逆向归纳不动点迭代（有界，不检查精确收敛，可能状态爆炸）。

    迭代：
        N_{k+1} = N_k ∪ Pre(P_k)
        P_{k+1} = P_k ∪ (movables \\ Pre(V \\ N_k))
    用"状态数不再增长"作为收敛启发式；返回 (P_fa, N_fa) 或 None（未收敛/溢出）。
    """
    try:
        V = game.get_positions_fa()
        T = game.get_terminals_fa()
        movables = V - T
        empty = _empty_fa(game.charas)

        if game.terminal_sg == 0:
            P, N = T.copy(name="P"), empty.copy(name="N")
        else:
            P, N = empty.copy(name="P"), T.copy(name="N")

        for step in range(max_steps):
            N_new = N | game.prev_fa(P)
            P_new = P | (movables - game.prev_fa(V - N))
            if len(N_new.states) == len(N.states) and len(P_new.states) == len(P.states):
                if print_progress:
                    print(f"  迭代于第 {step} 步稳定（状态数不变）")
                return P_new, N_new
            P, N = P_new, N_new
            if print_progress:
                print(f"  step {step}: |P|={len(P.states)}, |N|={len(N.states)}")

        if print_progress:
            print(f"  未收敛（{max_steps} 步后 |P|={len(P.states)}, |N|={len(N.states)}）")
        return None
    except OverflowError:
        if print_progress:
            print("  FA 状态爆炸（OverflowError）——朴素 FA 层迭代不可行")
        return None


# ==================== 2. 外推/加宽（词级周期检测） ====================

def _detect_period(seq, max_period=200):
    """检测序列 seq 的最终周期：返回 (前周期 q, 周期 p)，找不到返回 None。

    要求至少验证一个完整周期（p <= (L-q)//2），避免大周期时空真。
    """
    L = len(seq)
    for q in range(L):
        for p in range(1, min(max_period, (L - q) // 2) + 1):
            if all(seq[n] == seq[n + p] for n in range(q, L - p)):
                return q, p
    return None


def _outcome_at(outcome, q, p, n):
    """按周期给出堆 n 的结局（0=P,1=N），支持 n 超出已算范围。"""
    if n < len(outcome):
        return outcome[n]
    return outcome[q + (n - q) % p]


def _build_single_heap_dfa(outcome, q, p, name="P_widen"):
    """由单堆结局序列与周期 (q,p) 构造 P 局面 DFA（ox-词）。

    接受 "x"（空局面，堆 0）及 "x o^n x"（单堆 n），当且仅当结局为 P。
    计数 o 的个数，超过 q+p 后按周期回卷到 q。
    """
    M = q + p                      # 显式计数的 o 个数上限
    dead = -1
    base = 10_000_000              # 终态编号偏移（避开计数状态 0..M）

    trans_map = {}
    # 起始：读 x 进"计数 0"，读 o 进死状态
    trans_map[(0, "x")] = {1}
    trans_map[(0, "o")] = {dead}

    for c in range(M + 1):         # 计数状态 1..M+1 表示"已读 x 及 c 个 o"
        st = 1 + c
        nxt = 1 + (c + 1) if c < M else 2 + q     # c=M 时 c+1=q+p+1 ≡ q+1 (mod p)，回卷到 q+1
        trans_map[(st, "o")] = {nxt}
        trans_map[(st, "x")] = {base + c} if _outcome_at(outcome, q, p, c) == 0 else {dead}

    trans_map[(dead, "x")] = {dead}
    trans_map[(dead, "o")] = {dead}

    final_states = {base + c for c in range(M + 1) if _outcome_at(outcome, q, p, c) == 0}
    # 空局面是单个 "x"（不是 "xx"）：读到开头 x 后（count 0，状态 1）也应是终态
    if _outcome_at(outcome, q, p, 0) == 0:
        final_states.add(1)
    states = [0, dead] + [1 + c for c in range(M + 1)] + sorted(final_states)

    return dfa(trans_map=trans_map, charas=["x", "o"], states=states,
               init_states={0}, final_states=final_states, name=name)


def get_sg_fa_widen(game, max_heap=200, max_period=200, try_fixpoint=False,
                    print_progress=False):
    """外推/加宽求结局。

    可选地先做有界逆向归纳（try_fixpoint=True，通常对无界秩游戏不收敛/状态爆炸）；
    然后对单堆结局序列做最终周期检测，外推出候选 DFA，再用 verify_fa 验证。
    返回 (P_fa, N_fa)，失败返回 None。
    """
    # 1.（可选）有界不动点迭代
    if try_fixpoint:
        res = get_sg_fa_fixpoint(game, max_steps=20, print_progress=print_progress)
        if res is not None:
            P, N = res
            if game.verify_fa([P, N], print_progress=print_progress):
                return P, N
            if print_progress:
                print("  迭代稳定但 verify_fa 失败")
            return None

    # 2. 外推/加宽：单堆结局序列的最终周期
    outcome = [0 if game.get_sg(()) == 0 else 1]      # 空局面（堆 0）
    for n in range(1, max_heap + 1):
        outcome.append(0 if game.get_sg((n,)) == 0 else 1)

    qp = _detect_period(outcome, max_period=max_period)
    if qp is None:
        if print_progress:
            print(f"  未检测到单堆结局的最终周期（max_heap={max_heap}）")
        return None
    q, p = qp
    if print_progress:
        print(f"  检测到单堆结局周期：前周期 q={q}，周期 p={p}")

    P_fa = _build_single_heap_dfa(outcome, q, p)
    N_fa = game.get_positions_fa() - P_fa

    if game.verify_fa([P_fa, N_fa], print_progress=print_progress):
        return P_fa, N_fa
    if print_progress:
        print("  外推候选 verify_fa 失败（单堆周期不足以刻画多堆结局）")
    return None


__all__ = ["get_sg_fa_fixpoint", "get_sg_fa_widen"]
