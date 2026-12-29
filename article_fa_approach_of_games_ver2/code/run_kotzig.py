#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_kotzig.py — 复现 Kotzig's nim 的结局/SG 值 DFA 计算（references/game_dfa 论文）。

用法：直接运行，一次跑完 8 种组合（normal/misere × 结局/SG × 全部/拟可达局面），
每个组合写一个 txt：
    python run_kotzig.py

输出：results/kotzig/dfa/<描述性文件名>.txt

覆盖维度：
  * normal / misère（TERMINAL_SG ∈ {0, 1}）
  * 无偏 + 有偏（全部计算）
  * 全部局面 / 拟可达局面（UNIVERSE；前者 max(S)<=LEGAL_S_MAX，后者 max(S)<=QUASI_S_MAX）
  * 结局 / SG 值（OUTCOME_MODE）

注意：测试脚本建议用 max(S)<=3, |S|<=2 的简单情形，否则时间可能很长。
"""
import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(_SCRIPT_DIR)
import sys
import time

sys.setrecursionlimit(1000000)
try:
    sys.stdout.reconfigure(encoding="utf-8")  # 让标准输出与 txt 一致，避免中文乱码
except Exception:
    pass

import FA
import auto_games
from auto_games import kotzig_nim, partizan_kotzig_nim

# ==================== 可调参数（固定部分）====================
MIN_SIZE = 2              # 各方至少 MIN_SIZE 种行动
MAX_SIZE = None           # |S| 的上限（None 表示不设上限）
LEGAL_S_MAX = 3           # legal 论域的 max(S)
QUASI_S_MAX = 4           # quasi_reachable 论域的 max(S)
LONG_ONLY = True          # True：仅对充分长局面（len > s_max）归约/标终态
TEST_LEN = 12             # 测试后缀长度
MAX_STATE_NUM = 5000      # 结局/SG 值 DFA 的搜索状态上限
MAX_RECORDED = 20000000   # SG 值记录数上限
OUT_DIR = "results/kotzig/dfa"

# 运行时全局（main 中循环设置）
TERMINAL_SG = 0
OUTCOME_MODE = True
UNIVERSE = "legal"
S_MAX = LEGAL_S_MAX

# 证明过程中构造的 DFA 不设状态上限（取消限制）
FA.MAX_STATE_NUM = None


def set_mode():
    """根据 OUTCOME_MODE 设置全局 OUTCOME 标志。"""
    auto_games.OUTCOME = OUTCOME_MODE


def _S_from(i):
    """S(i) = {s : i 的二进制第 s 位（s 从 1 起）为 1}。"""
    return [s for s in range(1, S_MAX + 1) if (i >> (s - 1)) & 1]


def enum_games():
    """按位掩码 i 从小到大枚举行动集：i_L 从 1..2^S_MAX-1，i_R 从 1..i_L。

    S(i_L), S(i_R) 分别给左右行动集；S_L == S_R 时为无偏，否则为有偏。
    """
    max_size = S_MAX if MAX_SIZE is None else MAX_SIZE
    for i_L in range(1, 2 ** S_MAX):
        S_L = _S_from(i_L)
        if not (MIN_SIZE <= len(S_L) <= max_size):
            continue
        for i_R in range(1, i_L + 1):
            S_R = _S_from(i_R)
            if not (MIN_SIZE <= len(S_R) <= max_size):
                continue
            if S_L == S_R:
                yield (f"S={S_L}",
                       kotzig_nim(S_L, terminal_sg=TERMINAL_SG, universe=UNIVERSE,
                                  long_only=LONG_ONLY))
            else:
                yield (f"S={S_L}:{S_R}",
                       partizan_kotzig_nim(S_L, S_R, terminal_sg=TERMINAL_SG,
                                           universe=UNIVERSE, long_only=LONG_ONLY))


def describe_dfa(fa_list):
    """给出 DFA 列表的描述：状态数、各等价类大小、转变总数、非平凡转变。"""
    if not fa_list:
        return {}
    n_states = len(fa_list[0].states)
    # 各 SG 值等价类大小（终态个数）
    class_sizes = [len(fa.final_states) for fa in fa_list]
    # 转变
    trans_map = fa_list[0].trans_map
    trivial = 0
    nontrivial = []
    for (state, chara), targets in sorted(trans_map.items()):
        for t in sorted(targets):
            if t == state + chara:
                trivial += 1
            else:
                nontrivial.append((state, chara, t))
    return {
        "n_states": n_states,
        "class_sizes": class_sizes,
        "n_trans": len(trans_map),
        "trivial": trivial,
        "nontrivial": nontrivial,
    }


def emit(f, text):
    """同时写入文件与标准输出（实时可见）。"""
    f.write(text)
    f.flush()
    print(text, end="", flush=True)


def find_period(seq):
    """找序列的（预周期 p, 周期 t）：最小 p, t 使 seq[i+t]==seq[i] 对所有 i>=p。

    要求 t <= (n-p)//2，确保尾部至少有约两段完整周期，避免把"只有一两项验证"的
    平凡周期误判为真实周期。
    """
    n = len(seq)
    for p in range(n):
        for t in range(1, (n - p) // 2 + 1):
            if all(seq[i] == seq[i + t] for i in range(p, n - t)):
                return (p, t)
    return None


def dfa_state_of(fa, word):
    """返回 word 在 DFA 中所属的状态（等价类代表词）。"""
    state = ""
    for chara in word:
        targets = fa.trans_map.get((state, chara))
        if not targets:
            return None
        state = next(iter(targets))
    return state


def _partizan_outcome(sg_L, sg_R):
    """由 (sg_L, sg_R) 得到 L/R/P/N（结局模式下 sg 为 0/1）。"""
    if sg_L == 0 and sg_R == 0:
        return "P"
    if sg_L != 0 and sg_R != 0:
        return "N"
    if sg_L != 0:
        return "L"
    return "R"


def emit_empty_board(game, fa_list, f):
    """输出空局面（长度 1..N）的结局/SG 值、等价类周期、值周期。"""
    tags = getattr(game, 'tags', ['M'])
    # 缓存中记录的最大空局面长度 N（扫描缓存键；短局面可能未记录，后面直接计算补齐）
    N = 0
    for key in game.recorded_sg:
        if key and key[0] in tags and all(c == "o" for c in key[1:]):
            N = max(N, len(key))
    if N == 0:
        emit(f, "empty board: no record in cache\n")
        return
    fa = fa_list[0]
    emit(f, f"\n[empty board (n = 1..{N})]\n")
    data = {}
    for tag in tags:
        sgs = []
        states = []
        for n in range(1, N + 1):
            w = tag + "o" * (n - 1)
            sgs.append(game.get_sg(w))  # 直接计算（含短局面，会填充缓存）
            states.append(dfa_state_of(fa, w))
        data[tag] = (sgs, states)

    if len(tags) == 1:  # 无偏
        tag = tags[0]
        sgs, states = data[tag]
        val_strs = [("P" if sg == 0 else "N") if OUTCOME_MODE else str(sg) for sg in sgs]
        emit(f, f"  value: {val_strs}\n")
        emit(f, f"  states: {states}\n")
        emit(f, f"  equivalence class period: {find_period(states)}\n")
        emit(f, f"  outcome/SG period: {find_period(sgs)}\n")
    else:  # 有偏
        sgs_L, states_L = data['L']
        sgs_R, states_R = data['R']
        val_strs = []
        for sg_L, sg_R in zip(sgs_L, sgs_R):
            if OUTCOME_MODE:
                val_strs.append(_partizan_outcome(sg_L, sg_R))
            else:
                val_strs.append(f"{sg_L}:{sg_R}")
        emit(f, f"  value: {val_strs}\n")
        for tag in ('L', 'R'):
            sgs, states = data[tag]
            emit(f, f"  {tag} states: {states}\n")
            emit(f, f"  {tag} equivalence class period: {find_period(states)}\n")
            emit(f, f"  {tag} outcome/SG period: {find_period(sgs)}\n")


def run_game(game, f):
    """对单个游戏计算结局/SG 值 DFA 并记录到文件 f。返回 (用时, 是否成功)。"""
    emit(f, f"\n{'=' * 70}\n")
    emit(f, f"Game: {game.describe()}\n")
    t0 = time.time()
    fa_list = game.get_sg_fa(test_len=TEST_LEN, max_state_num=MAX_STATE_NUM,
                             max_recorded_sg=MAX_RECORDED)
    t1 = time.time()
    dt_search = t1 - t0

    if not fa_list:
        emit(f, f"result: not found (state/record overflow, time {dt_search:.2f}s)\n")
        return dt_search, False

    # 验证
    t0 = time.time()
    ok = game.verify_fa(fa_list, print_progress=False)
    t1 = time.time()
    dt_verify = t1 - t0

    d = describe_dfa(fa_list)
    emit(f, f"states: {d['n_states']}\n")
    emit(f, f"equivalence class sizes (final states per SG): {d['class_sizes']}\n")
    emit(f, f"transitions: {d['n_trans']} (trivial {d['trivial']}, nontrivial {len(d['nontrivial'])})\n")
    emit(f, f"verified: {ok} (search {dt_search:.2f}s + verify {dt_verify:.2f}s)\n")

    if not ok:
        emit(f, f"result: not proved (verification failed, time {dt_search + dt_verify:.2f}s)\n")
        return dt_search + dt_verify, False

    # 所有状态（按 SG 值分组）
    emit(f, "\n[all states]\n")
    max_sg = len(fa_list) - 1
    for sg in range(max_sg + 1):
        emit(f, f"  SG={sg}: {sorted(fa_list[sg].final_states)}\n")
    non_final = [s for s in fa_list[0].states
                 if all(s not in fa.final_states for fa in fa_list)]
    emit(f, f"  non-final: {sorted(non_final)}\n")

    # 空局面（长度 1..N）的结局/SG 值与周期
    emit_empty_board(game, fa_list, f)

    # 非平凡转变（w@a->w'，其中 w' != w@a）
    emit(f, "\n[nontrivial transitions]\n")
    emit(f, "  " + ", ".join(f"{state}@{chara}->{t}"
                             for state, chara, t in d['nontrivial']) + "\n")
    emit(f, f"{len(d['nontrivial'])} nontrivial transitions in total\n")
    emit(f, f"result: success (time {dt_search + dt_verify:.2f}s)\n")
    return dt_search + dt_verify, True


def run_combination(terminal_sg, outcome_mode, universe, s_max):
    """按一组 (terminal_sg, outcome_mode, universe, s_max) 运行并写一个 txt。"""
    global TERMINAL_SG, OUTCOME_MODE, UNIVERSE, S_MAX
    TERMINAL_SG = terminal_sg
    OUTCOME_MODE = outcome_mode
    UNIVERSE = universe
    S_MAX = s_max
    set_mode()

    # 文件名：mode（oc/sg）+ terminal（空/mis/{n}mis）+ universe（空/qrch）
    tags = ["oc" if OUTCOME_MODE else "sg"]
    if TERMINAL_SG == 1:
        tags.append("mis")
    elif TERMINAL_SG > 1:
        tags.append(f"{TERMINAL_SG}mis")
    if UNIVERSE == "quasi_reachable":
        tags.append("qrch")
    base = "_".join(tags)
    fname = f"kotzig_{base}_smax{S_MAX}_min{MIN_SIZE}_testlen{TEST_LEN}.txt"
    fpath = os.path.join(OUT_DIR, fname)

    t_total0 = time.time()
    with open(fpath, "w", encoding="utf-8") as f:
        # 文件头：参数设置与计算范围/类型
        emit(f, "=" * 70 + "\n")
        emit(f, "Kotzig's nim outcome/SG DFA computation (game_dfa reproduction)\n")
        emit(f, "=" * 70 + "\n")
        emit(f, f"terminal SG: {TERMINAL_SG}\n")
        emit(f, f"mode: {'outcome(oc)' if OUTCOME_MODE else 'SG(sg)'}\n")
        emit(f, f"universe: {UNIVERSE}\n")
        emit(f, f"LONG_ONLY: {LONG_ONLY}\n")
        emit(f, f"max(S) <= {S_MAX}, each side at least {MIN_SIZE} moves\n")
        emit(f, f"test suffix length: {TEST_LEN}\n")
        emit(f, f"outcome/SG DFA max states: {MAX_STATE_NUM}\n")
        emit(f, f"proof DFA max states: None (no limit)\n")
        emit(f, f"max records: {MAX_RECORDED}\n")
        emit(f, f"start time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

        successful = []
        for label, game in enum_games():
            emit(f, f"\n----- {label} -----\n")
            _, ok = run_game(game, f)
            if ok:
                successful.append(label)

        t_total1 = time.time()
        emit(f, f"\n{'=' * 70}\n")
        emit(f, f"total time: {t_total1 - t_total0:.2f}s\n")
        emit(f, f"\n[successfully solved games]\n")
        emit(f, ", ".join(successful) + "\n")

    print(f"results written to {fpath}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for terminal_sg in (0, 1):
        for outcome_mode in (True, False):
            for universe in ("legal", "quasi_reachable"):
                s_max = QUASI_S_MAX if universe == "quasi_reachable" else LEGAL_S_MAX
                print(f"\n=== terminal_sg={terminal_sg} outcome_mode={outcome_mode} "
                      f"universe={universe} s_max={s_max} ===\n")
                run_combination(terminal_sg, outcome_mode, universe, s_max)
    print("all combinations done")


if __name__ == "__main__":
    main()
