#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_octal.py — 复现论文中的两位 octal 游戏（含 partizan 版本）结局 DFA 计算。

用法：直接运行（用下方默认参数），或修改参数后运行：
    python run_octal.py

输出：
  * results/octal/dfa/<模式>.txt       —— 记录结果的文本（仿照 kotzig's nim）。
  * results/octal/<模式>_figure.png    —— 已解决游戏的色块表（实时更新）。

游戏分类（决定色块颜色）：
  * trivial       有一方没有合法走法（白色，跳过）。
  * budgetary     （完全或几乎）预算游戏：预算映射无界，已被证明无结局 DFA
                  （浅青色，跳过）。normal 与 misère 下均跳过。
  * partial       部分预算游戏：在 {a,b} 上有局部预算（f(a)f(b)<0），无结局 DFA
                  （深蓝色，跳过）。
  * excluded      复杂的无偏 octal 游戏（SG 周期预周期+周期>50 或无法预测，
                  深灰色，跳过）。
  * proved        成功求出并验证结局 DFA（浅绿色）。
  * not_proved    求出 DFA 但验证失败（深红色）。
  * not_found     状态数或记录数溢出（黑色）。

注意：SG 值可能无界，故默认只计算结局 DFA（OUTCOME_MODE=True）；完整 SG 值的
代码保留在框架中（OUTCOME_MODE=False 时启用）。
"""
import json
import os
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(_SCRIPT_DIR)
import sys
import time

sys.setrecursionlimit(30000)
try:
    sys.stdout.reconfigure(encoding="utf-8")  # 标准输出与 txt 一致，避免中文乱码
except Exception:
    pass

import FA
import auto_games
import budget_figure_layout as BFL
from auto_games.octal_games import (octal_game, partizan_octal_game,
                                    is_complex_impartial)
from auto_games.budget_prover import prove as prove_game

# ==================== 可调参数 ====================
TERMINAL_SG = 0  # 0 = normal，1 = misère
OUTCOME_MODE = True  # True = 结局（默认）；False = 完整 SG 值
TEST_LEN = 30  # 测试后缀最大长度（论文用 30；小规模测试可用 8）
MAX_STATE_NUM = 1000  # 结局/SG DFA 状态数上限（论文用 500；测试可用 120）
MAX_RECORDED = 10000000  # SG 记录数上限，原论文用5000000
OUT_DIR = "results/octal/dfa"
RESULT_DIR = "results/octal"
CELL_SIZE = 7  # 色块边长（像素）；相邻色块间隔 1 像素白线
MAX_GAMES = None  # 最多计算的游戏数（None = 全部；小规模测试可设小值）
PROVE_SKIPPED = False  # 为跳过的（预算/部分预算）游戏生成严格证明并记录（较慢）

# 证明过程中构造的 DFA 不设状态上限（取消限制）
FA.MAX_STATE_NUM = None

# ==================== 颜色 ====================

COLORS = {
    "trivial": (255, 255, 255),  # 白
    "budgetary": (64, 192, 255),  # 浅青
    "partial": (0, 0, 192),  # 深蓝（部分预算）
    "proved": (128, 255, 128),  # 浅绿
    "not_proved": (192, 0, 0),  # 深红
    "not_found": (0, 0, 0),  # 黑
    "excluded": (64, 64, 64),  # 深灰
}
"""各结果分类对应的色块颜色。"""


def set_mode():
    auto_games.OUTCOME = OUTCOME_MODE


def mode_str():
    """模式字符串：oc/sg + 空/mis。"""
    tags = ["oc" if OUTCOME_MODE else "sg"]
    if TERMINAL_SG == 1:
        tags.append("mis")
    elif TERMINAL_SG > 1:
        tags.append(f"{TERMINAL_SG}mis")
    return "_".join(tags)


def enum_codes():
    """枚举 72 个两位 octal 码：0.00..0.77（64 个）与 4.0..4.7（8 个）。"""
    for i in range(72):
        if i < 64:
            yield f"0.{i // 8}{i % 8}"
        else:
            yield f"4.{i % 8}"


def is_trivial(game):
    """有一方没有合法走法。"""
    for tag in game.tags:
        if not any(game.legal_tooks[tag]):
            return True
    return False


def is_budgetary_game(game):
    """Support-based complete or properly almost game (no outcome DFA)."""
    levels = support_sets(game.terminal_sg)
    return game.code in levels["complete"] or game.code in levels["almost"]


def is_partial_game(game):
    """Support-based properly partial game (no outcome DFA)."""
    return game.code in support_sets(game.terminal_sg)["partial"]


def emit_proof(f, game):
    """为跳过的游戏生成严格证明并写入证明文件。"""
    if f is None:
        return
    p = prove_game(game)
    f.write(f"{game.code}\t{p.kind}\tholds={p.holds}\t{p.conclusion}\n")
    for s in p.steps:
        f.write(f"    [{s.name}] {s.value}  {s.detail}\n")
    f.flush()


def is_excluded(code_L, code_R):
    """复杂的无偏 octal 游戏（对角线）直接跳过。"""
    if code_L == code_R:
        return is_complex_impartial(code_L)
    return False


_SUPPORT_CACHE = {}


def _read_support_codes(path):
    codes = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                codes.add(s.split()[0])
    return codes


def support_sets(terminal_sg):
    """Current support-based complete/almost/partial code sets."""
    if terminal_sg in _SUPPORT_CACHE:
        return _SUPPORT_CACHE[terminal_sg]
    if terminal_sg not in (0, 1):
        result = {"complete": set(), "almost": set(), "partial": set()}
        _SUPPORT_CACHE[terminal_sg] = result
        return result
    infix = "" if terminal_sg == 0 else "_misere"
    root = os.path.join("results", "octal")
    result = {
        "complete": _read_support_codes(
            os.path.join(root, "support_complete" + infix + "_codes.txt")),
        "almost": _read_support_codes(
            os.path.join(root, "support_almost" + infix + "_codes.txt")),
        "partial": _read_support_codes(
            os.path.join(root, "support_partial" + infix + "_codes.txt")),
    }
    _SUPPORT_CACHE[terminal_sg] = result
    return result


SKIP_CLASSES = {"trivial", "budgetary", "partial", "excluded"}


def classify_skipped(game, code_L, code_R):
    """按当前（最新）预算分类判断游戏是否可跳过；返回类别或 None。

    与主循环中的分类顺序一致：trivial → budgetary（完全或几乎）→ partial →
    excluded。返回 None 表示需要计算结局 DFA。
    """
    if is_trivial(game):
        return "trivial"
    if is_budgetary_game(game):
        return "budgetary"
    if is_partial_game(game):
        return "partial"
    if is_excluded(code_L, code_R):
        return "excluded"
    return None


def refresh_cached_classes(results, details):
    """用当前分类刷新缓存结果，返回是否有改动。

    分类定义/查表更新后，旧的缓存结果可能已经过期（例如原本算成 not_found 的
    游戏现在应属于 partial）。这里把缓存按最新分类重判：若应跳过则改写缓存
    类别；若缓存是旧的跳过类别、但按当前定义已不再跳过，则删除缓存，稍后重新
    计算。
    """
    changed = False
    for key in list(results):
        code_L, code_R = key
        game = partizan_octal_game(f"{code_L}:{code_R}",
                                   terminal_sg=TERMINAL_SG)
        cls = classify_skipped(game, code_L, code_R)
        if cls is not None:
            if results[key] != cls:
                print(f"  reclassify {code_L}:{code_R}: "
                      f"{results[key]} -> {cls}", flush=True)
                results[key] = cls
                details[key] = {"left": code_L, "right": code_R,
                                "result": cls}
                changed = True
        elif results[key] in SKIP_CLASSES:
            print(f"  drop cached skip label {code_L}:{code_R}: "
                  f"{results[key]}", flush=True)
            del results[key]
            details.pop(key, None)
            changed = True
    return changed


def rewrite_results(path, results, details):
    """把刷新后的结果整体写回 JSONL（去重并保持缓存一致）。"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for key, result in results.items():
            item = dict(details.get(key, {}))
            item["left"], item["right"] = key
            item["result"] = result
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def word_to_tuple_str(word):
    """把 ox-词（前缀/状态）转成论文记法的元组字符串。

    例："Lxoooxoo" -> "(L; 3, 2+)"，"xoooxoox" -> "(3, 2)"，"x" -> "()"，
        "L" -> "(L)"（仅标签），"Lx" -> "(L; )"（空局面）。
    "+" 表示不完整的堆（末尾没有 x 闭合）。
    """
    if not word:
        return "()"
    tag = ""
    body = word
    if word[0] in ("L", "R"):
        tag = word[0]
        body = word[1:]
    if not body:  # 仅标签，如 "L"/"R"
        return f"({tag})"
    parts = body.split("x")
    incomplete = body[-1] != "x"
    heaps = []
    for i, p in enumerate(parts):
        h = len(p)
        if h == 0:
            continue
        s = str(h)
        if i == len(parts) - 1 and incomplete:
            s += "+"
        heaps.append(s)
    inner = ", ".join(heaps)
    if tag:
        return f"({tag}; {inner})"
    return f"({inner})"


def outcome_char(sL, sR):
    """把 (Left 胜?, Right 胜?) 转成单字符结局：L/R/P/N。"""
    if sL == 1 and sR == 1:
        return "N"
    if sL == 1:
        return "L"
    if sR == 1:
        return "R"
    return "P"


def max_heap_in_cache(game):
    """缓存（recorded_sg）中出现的最大堆大小。"""
    m = 0
    for std in game.recorded_sg:
        body = None
        if type(std) is tuple and std and type(std[0]) is str:
            body = std[1] if len(std) >= 2 else None
        elif type(std) is tuple:
            body = std
        if body:
            for h in body:
                if h > m:
                    m = h
    return m


def single_heap_outcomes(game, n):
    """单堆局面 (h,) 的结局序列（h = 1..n），字符 L/R/P/N。"""
    return [outcome_char(game.get_sg(("L", (h,))), game.get_sg(("R", (h,))))
            for h in range(1, n + 1)]


def predict_period(seq):
    """在有限序列中找最小 (preperiod, period)，使 seq[h]=seq[h-t] 对所有 h>=p+t。

    seq[0] 对应堆大小 1。要求至少一个完整周期用于确认（避免过短序列的假周期）。
    序列太短找不到则返回 None。
    """
    n = len(seq)
    for p in range(n):
        for t in range(1, n - p):
            if p + 2 * t > n:
                continue  # 至少一个完整周期用于确认
            if all(seq[h] == seq[h - t] for h in range(p + t, n)):
                return (p, t)
    return None


def fa_single_heap_period(fa_list):
    """从结局 FA 提取单堆局面 (L,(h,))/(R,(h,)) 结局的 (preperiod, period)。

    模拟 FA 读 "Lx" 后的 o 循环：单堆结局由该状态经 o^h 与结尾 x 决定，状态在
    有限 DFA 中最终循环，故结局也最终周期；返回精确的 (preperiod, period)。
    """
    f1 = fa_list[1] if len(fa_list) > 1 else None
    if f1 is None:
        return None
    state = next(iter(f1.init_states))
    for c in "Lx":
        if (state, c) not in f1.trans_map:
            return None
        state = next(iter(f1.trans_map[(state, c)]))
    seen = {}
    order = []
    while state not in seen:
        seen[state] = len(order)
        order.append(state)
        if (state, "o") not in f1.trans_map:
            return None
        state = next(iter(f1.trans_map[(state, "o")]))
    pre, per = seen[state], len(order) - seen[state]
    # 单堆结局序列：取足够长以确认结局周期（至少两个状态循环）
    length = pre + 2 * per + 4
    seq = []
    for h in range(1, length + 1):
        gL = 1 if f1.accepts("Lx" + "o" * h + "x") else 0
        gR = 1 if f1.accepts("Rx" + "o" * h + "x") else 0
        seq.append(outcome_char(gL, gR))
    return predict_period(seq)


def compute_single_heap_info(game, result, fa_list):
    """计算单堆结局序列与 (preperiod, period)。

    返回 (heaps_str, preperiod, period, source)：
        heaps_str 为 h=1..n 的结局字符串；n = 缓存最大堆（至少 TEST_LEN）。
        proved 时周期取自 FA（fa_single_heap_period），否则从序列预测。
    """
    n = max_heap_in_cache(game) or TEST_LEN
    heaps = single_heap_outcomes(game, n)
    if result == "proved" and fa_list is not None:
        pp = fa_single_heap_period(fa_list)
        src = "FA"
        if pp is None:
            pp = predict_period(heaps)
            src = "predicted"
    else:
        pp = predict_period(heaps)
        src = "predicted"
    preperiod, period = pp if pp else (None, None)
    return "".join(heaps), preperiod, period, src


#
# def emit_single_heap(f, heaps_str, preperiod, period, src):
#     """把单堆结局与周期写入 txt。"""
#     emit(f, f"single-heap outcomes: {heaps_str}\n")
#     if preperiod is not None:
#         emit(f, f"preperiod: ({preperiod}, {period})\n")
#     else:
#         emit(f, f"preperiod: unknown\n")


def run_game(game):
    """计算一个游戏的结局 DFA，返回 (结果分类, 状态数, 类大小, 用时, DFA 列表)。"""
    t0 = time.time()
    fa_list = game.get_sg_fa(test_len=TEST_LEN, max_state_num=MAX_STATE_NUM,
                             max_recorded_sg=MAX_RECORDED)
    t1 = time.time()
    dt_search = t1 - t0

    if not fa_list:
        return "not_found", None, None, dt_search, None

    n_states = len(fa_list[0].states)
    class_sizes = [len(fa.final_states) for fa in fa_list]

    t0 = time.time()
    try:
        ok = game.verify_fa(fa_list, print_progress=False)
    except (OverflowError, MemoryError, RecursionError):
        ok = False  # 证明过程中内存溢出 → 标记为未证明
    t1 = time.time()
    dt = dt_search + (t1 - t0)

    if ok:
        return "proved", n_states, class_sizes, dt, fa_list
    return "not_proved", n_states, class_sizes, dt, fa_list


def emit(f, text):
    """同时写入文件与标准输出（实时可见）。"""
    f.write(text)
    f.flush()
    print(text, end="", flush=True)


def emit_dfa_details(fa_list, f):
    """记录已证明 DFA 的详细信息（状态与非平凡转变用元组记法）。"""
    emit(f, "\n[all states]\n")
    max_sg = len(fa_list) - 1
    for sg in range(max_sg + 1):
        states = [word_to_tuple_str(s) for s in sorted(fa_list[sg].final_states)]
        emit(f, f"  {"o" if OUTCOME_MODE else "G"}={sg}: {states}\n")
    non_final = [s for s in fa_list[0].states
                 if all(s not in fa.final_states for fa in fa_list)]
    emit(f, f"  non-final: {[word_to_tuple_str(s) for s in sorted(non_final)]}\n")

    trans_map = fa_list[0].trans_map
    nontrivial = []
    for (state, chara), targets in sorted(trans_map.items()):
        for t in sorted(targets):
            if t != state + chara:
                nontrivial.append((state, chara, t))
    emit(f, "\n[nontrivial transitions]\n")
    emit(f, "  " + ", ".join(f"{word_to_tuple_str(s)}@{c}->{word_to_tuple_str(t)}"
                             for s, c, t in nontrivial) + "\n")
    emit(f, f"{len(nontrivial)} nontrivial transitions in total\n")


LEGEND_ITEMS = [
    ("proved", "proved (DFA verified)"),
    ("not_proved", "not_proved (verify failed)"),
    ("not_found", "not_found (overflow)"),
    ("budgetary", "(almost) budgetary"),
    ("partial", "partial budgetary"),
    ("excluded", "complex impartial"),
    ("trivial", "trivial (no move)"),
]


class ColorTable:
    """实时更新的色块表：行=Left 码（上→下），列=Right 码（左→右），
    相邻色块用 1 像素白色线条隔开。左、右两侧都标行码，上、下两侧都标列码
    （竖排），右上角标图例。每更新一个色块就覆盖保存一次。"""

    def __init__(self, path):
        from PIL import Image, ImageDraw
        codes = list(enum_codes())
        self.path = path
        self.codes = codes
        self.n = len(codes)
        self.gap = BFL.GAP
        self.font = BFL.load_font(BFL.LABEL_SIZE)
        self.legend_font = BFL.load_font(BFL.LEGEND_SIZE)
        self._legend_entries = [(COLORS[key], label)
                                for key, label in LEGEND_ITEMS]
        self.layout = BFL.make_layout(
            codes, self.font,
            [label for _, label in self._legend_entries], self.legend_font)
        self.img = Image.new(
            "RGB", (self.layout["width"], self.layout["height"]), (255, 255, 255))
        self.draw = ImageDraw.Draw(self.img)
        self.index = {code: i for i, code in enumerate(codes)}
        self.grid_x = self.layout["grid_x"]
        self.grid_y = self.layout["grid_y"]
        BFL.draw_labels(self.draw, codes, self.font, self.layout)
        BFL.draw_legend(self.draw, self._legend_entries, self.legend_font,
                        self.layout)
        self.save()

    def update(self, code_L, code_R, result):
        i = self.index[code_L]
        j = self.index[code_R]
        color = COLORS[result]
        self._fill_cell(i, j, color)  # 左下三角（Left >= Right）
        self._fill_cell(j, i, color)  # 右上三角（对称位置）
        self.save()

    def _fill_cell(self, i, j, color):
        BFL.fill_cell(self.draw, i, j, color, self.layout)

    def save(self):
        self.img.save(self.path)


def load_results(path):
    """读取已算出的结果。返回 (results, details)：
    results 为 {key: result 字符串}，details 为 {key: 完整条目}（含单堆结局/周期）。"""
    results = {}
    details = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                key = (item["left"], item["right"])
                result = item["result"]
                if result == "budget_race":
                    # 旧标签（基于 WCA 集合，范围已过时）不沿用，重新判定。
                    continue
                results[key] = result
                details[key] = item
    return results, details


def append_result(path, left, right, result, n_states, class_sizes, took,
                  single_heaps=None, preperiod=None, period=None, period_src=None):
    """增量写入一个结果到 JSONL。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    item = {"left": left, "right": right, "result": result,
            "states": n_states, "classes": class_sizes,
            "time": round(took, 3)}
    if single_heaps is not None:
        item["single_heaps"] = "".join(single_heaps)
    if preperiod is not None:
        item["preperiod"] = preperiod
        item["period"] = period
    if period_src is not None:
        item["period_src"] = period_src
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    set_mode()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    mode = mode_str()
    result_path = os.path.join(RESULT_DIR, f"{mode}.jsonl")
    figure_path = os.path.join(RESULT_DIR, f"{mode}_figure.png")
    fname = f"octal_{mode}_testlen{TEST_LEN}_maxstate{MAX_STATE_NUM}.txt"
    fpath = os.path.join(OUT_DIR, fname)

    results, details = load_results(result_path)
    if refresh_cached_classes(results, details):
        rewrite_results(result_path, results, details)
        print("cached classifications refreshed with the latest budget classes",
              flush=True)
    print(f"existing results: {len(results)}")

    codes = list(enum_codes())
    total = len(codes) * (len(codes) + 1) // 2

    counts = {}
    t_total0 = time.time()

    table = ColorTable(figure_path)
    # 已有结果也填进色块表
    for (code_L, code_R), result in results.items():
        table.update(code_L, code_R, result)

    proof_f = None
    if PROVE_SKIPPED:
        proof_path = os.path.join(RESULT_DIR, f"{mode}_proofs.txt")
        proof_f = open(proof_path, "w", encoding="utf-8")
        print(f"proofs will be written to {proof_path}")

    with open(fpath, "w", encoding="utf-8") as f:
        emit(f, "=" * 70 + "\n")
        emit(f, "Octal games outcome DFA computation (game_dfa reproduction)\n")
        emit(f, "=" * 70 + "\n")
        emit(f, f"terminal SG: {TERMINAL_SG}\n")
        emit(f, f"mode: {'outcome(oc)' if OUTCOME_MODE else 'SG(sg)'}\n")
        emit(f, f"test suffix length: {TEST_LEN}\n")
        emit(f, f"outcome DFA max states: {MAX_STATE_NUM}\n")
        emit(f, f"max records: {MAX_RECORDED}\n")
        emit(f, f"start time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        emit(f, "\nlegend:\n")
        emit(f, "  trivial      one player has no legal move (white, skipped)\n")
        emit(f, "  budgetary    (complete or almost) budgetary game (provably no outcome\n")
        emit(f, "               DFA; light blue, skipped)\n")
        emit(f, "  partial      partial budgetary game (local budget on {a,b}; provably no\n")
        emit(f, "               outcome DFA; blue, skipped)\n")
        emit(f, "  excluded     complex impartial octal game (dark gray, skipped)\n")
        emit(f, "  proved       outcome DFA found and verified (light green)\n")
        emit(f, "  not_proved   DFA found but verification failed/overflow (red)\n")
        emit(f, "  not_found    state/record overflow (black)\n")
        emit(f, "\nsingle-heap:   for each game the first n single-heap outcomes are recorded\n")
        emit(f, "               (n = max heap in the SG cache). preperiod/period are taken\n")
        emit(f, "               from the DFA when proved, otherwise predicted from the\n")
        emit(f, "               single-heap sequence.\n")

        done = 0
        computed = 0
        for i_L, code_L in enumerate(codes):
            for i_R, code_R in enumerate(codes[:i_L + 1]):
                key = (code_L, code_R)
                if key in results:
                    emit(f, f"\n----- {code_L}:{code_R} -----\n")
                    emit(f, f"result: {results[key]} (cached)\n")
                    d = details.get(key, {})
                    if "single_heaps" in d:
                        emit(f, f"single-heap outcomes: {d['single_heaps']}\n")
                        src = d.get("period_src", "?")
                        if d.get("preperiod") is not None:
                            emit(f, f"period: ({d['preperiod']}, {d['period']})\n")
                        else:
                            emit(f, f"period: unknown")
                    done += 1
                    continue
                if MAX_GAMES is not None and computed >= MAX_GAMES:
                    continue

                game = partizan_octal_game(f"{code_L}:{code_R}",
                                           terminal_sg=TERMINAL_SG)
                if is_trivial(game):
                    result, n_states, class_sizes, took, fa_list = \
                        "trivial", None, None, 0.0, None
                elif is_budgetary_game(game):
                    result, n_states, class_sizes, took, fa_list = \
                        "budgetary", None, None, 0.0, None
                    if PROVE_SKIPPED:
                        emit_proof(proof_f, game)
                elif is_partial_game(game):
                    result, n_states, class_sizes, took, fa_list = \
                        "partial", None, None, 0.0, None
                    if PROVE_SKIPPED:
                        emit_proof(proof_f, game)
                elif is_excluded(code_L, code_R):
                    result, n_states, class_sizes, took, fa_list = \
                        "excluded", None, None, 0.0, None
                else:
                    result, n_states, class_sizes, took, fa_list = run_game(game)

                heaps_str, preperiod, period, period_src = \
                    compute_single_heap_info(game, result, fa_list)
                append_result(result_path, code_L, code_R, result,
                              n_states, class_sizes, took,
                              single_heaps=heaps_str, preperiod=preperiod,
                              period=period, period_src=period_src)
                results[key] = result
                table.update(code_L, code_R, result)
                computed += 1
                done += 1

                emit(f, f"\n----- {code_L}:{code_R} -----\n")
                emit(f, f"result: {result}\n")
                if n_states is not None:
                    emit(f, f"states: {n_states}\n")
                    emit(f, f"class sizes: {class_sizes}\n")
                emit(f, f"single-heap outcomes: {heaps_str}\n")
                if preperiod is not None:
                    emit(f, f"period: ({preperiod}, {period})\n")
                else:
                    emit(f, f"period: unknown\n")
                emit(f, f"time: {took:.2f}s\n")

                if result == "proved":
                    emit_dfa_details(fa_list, f)

                if took > 5 or done % 100 == 0:
                    elapsed = time.time() - t_total0
                    print(f"  [{done}/{total}] {code_L}:{code_R} -> {result} "
                          f"({took:.1f}s, elapsed {elapsed / 60:.1f} min)", flush=True)

        # 统计
        for r in COLORS:
            counts[r] = sum(1 for v in results.values() if v == r)

        t_total1 = time.time()
        emit(f, f"\n{'=' * 70}\n")
        emit(f, f"[summary]\n")
        for r in ("trivial", "budgetary", "partial", "excluded", "proved",
                  "not_proved", "not_found"):
            emit(f, f"  {r}: {counts.get(r, 0)}\n")
        emit(f, f"  total: {sum(counts.values())}\n")
        emit(f, f"total time: {t_total1 - t_total0:.2f}s\n")

    table.save()
    if proof_f is not None:
        proof_f.close()
    print(f"results written to {fpath}")
    print(f"color table saved to {figure_path}")


if __name__ == "__main__":
    main()
