"""
auto_games.octal_games：octal game 及其 partizan 版本。

octal game 的局面用 ox-词表示：局面 = "x" + 若干 "o^h x"（每个堆 h >= 1）。
空局面是 "x"；单堆 (h) 是 "x" + "o"*h + "x"；多个堆之间各用一个 x 分隔，
两端也各有一个 x。例如 "x" 是空局面，"xox" 是单堆 (1,)，"xooox" 是单堆 (3,)，
"xooxx" 等价于单堆 (2,)（末尾多余 x 被标准化消除）。

编码 0.d1d2d3...（可写作 .d1d2d3...，即省略前导 0）中，第 i 位数字 d（0~7）
表示"拿走 i 个 o"的移动方式，其二进制第 k 位为 1 表示拿走后剩余可以拆成 k 堆
（k = 0 即整堆拿走）。partizan 版本用 L:R 分隔双方各自的编码。

为了简化计算，局面被标准化为按序排列的正整数元组（partizan 版本为 (标签, 元组)）。
"""
import os

from FA import *

from auto_games import OUTCOME, auto_game, mex, sg_str


# ==================== 复杂无偏 octal 游戏打表 ====================

_COMPLEX_CODES = None


def _load_complex_impartial_codes():
    """懒加载"复杂"无偏 octal 游戏编码表（预周期+周期>50 或预测失败）。

    表由 compute_complex_impartial.py 生成，存于 results/octal/complex_impartial.txt。
    """
    global _COMPLEX_CODES
    if _COMPLEX_CODES is None:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(os.path.dirname(here), "results", "octal",
                            "complex_impartial.txt")
        try:
            with open(path, encoding="utf-8") as f:
                _COMPLEX_CODES = frozenset(line.strip() for line in f if line.strip())
        except OSError:
            _COMPLEX_CODES = frozenset()
    return _COMPLEX_CODES


def is_complex_impartial(code):
    """判定无偏 octal 游戏是否"复杂"（SG 周期预周期+周期>50 或无法预测）。"""
    return octal_game._normalize_code(code) in _load_complex_impartial_codes()


# ==================== 部分预算（局部预算）打表 ====================

_PARTIAL_CODES = None
_PARTIAL_CODES_MISERE = None


def _load_partial_budgetary_codes():
    """懒加载"部分预算"游戏编码表（在 {a,b} 上有局部预算，f(a)f(b)<0）。

    表由 screen_local_budget.py 生成，存于 results/octal/local_budget_prop1.txt。
    """
    global _PARTIAL_CODES
    if _PARTIAL_CODES is None:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(os.path.dirname(here), "results", "octal",
                            "local_budget_prop1.txt")
        try:
            codes = set()
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        codes.add(line.split()[0])
            _PARTIAL_CODES = frozenset(codes)
        except OSError:
            _PARTIAL_CODES = frozenset()
    return _PARTIAL_CODES


def _load_partial_budgetary_misere_codes():
    """懒加载 misère"部分预算"游戏编码表（val=0 -> N 约定）。

    表由 screen_local_budget_misere.py 生成，存于
    results/octal/local_budget_prop1_misere.txt。
    """
    global _PARTIAL_CODES_MISERE
    if _PARTIAL_CODES_MISERE is None:
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(os.path.dirname(here), "results", "octal",
                            "local_budget_prop1_misere.txt")
        try:
            codes = set()
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#"):
                        codes.add(line.split()[0])
            _PARTIAL_CODES_MISERE = frozenset(codes)
        except OSError:
            _PARTIAL_CODES_MISERE = frozenset()
    return _PARTIAL_CODES_MISERE


# ==================== 编码解析 ====================

D_TO_HEAPNUMS = {'0': [], '1': [0], '2': [1], '3': [0, 1],
                 '4': [2], '5': [0, 2], '6': [1, 2], '7': [0, 1, 2],
                 '8': [3], '9': [0, 3], 'a': [1, 3], 'b': [0, 1, 3],
                 'c': [2, 3], 'd': [0, 2, 3], 'e': [1, 2, 3], 'f': [0, 1, 2, 3]}
"""各位编码对应的可行的分成的堆数。"""


def get_next_heaps(heap: int, legal_tooks):
    """以生成器形式给出对一个堆进行行动后得到的所有多重堆（升序元组）。"""
    # 拿走 took=heap 个子，无剩余
    if heap in legal_tooks[0]:
        yield ()

    # 拿走 took 个子，剩余不拆分
    for took in legal_tooks[1]:
        if heap > took:
            yield (heap - took,)

    # 拿走 took 个子，剩余分成两堆
    for took in legal_tooks[2]:
        if heap > took + 1:
            left12 = heap - took
            for left1 in range(1, left12 // 2 + 1):
                yield (left1, left12 - left1)

    # 拿走 took 个子，剩余分成三堆
    for took in legal_tooks[3]:
        if heap > took + 1:
            left123 = heap - took
            for left1 in range(1, left123 // 3 + 1):
                left23 = left123 - left1
                for left2 in range(left1, left23 // 2 + 1):
                    yield (left1, left2, left23 - left2)


def enum_multiheap(max_size, heap_num=None, min_heap=1, max_heap=None):
    """枚举局面（降序排列的正整数元组）。

    heap_num 为 int 时枚举恰好含 heap_num 个堆的元组；为 None 时枚举所有堆数。
    max_heap 为每个堆的大小上限（None 时即 max_size）。
    """
    cap = max_size if max_heap is None else min(max_size, max_heap)

    if type(heap_num) is int:
        if heap_num > cap:
            return
        if heap_num == 0:
            yield ()
        elif heap_num == 1:
            for heap in range(min_heap, cap + 1):
                yield (heap,)
        else:
            for ex_word in enum_multiheap(max_size, heap_num - 1, min_heap, max_heap):
                for heap in range(min_heap, min(ex_word[-1], cap - sum(ex_word)) + 1):
                    yield ex_word + (heap,)
    else:
        for l in (range(cap + 1) if heap_num is None else heap_num):
            for word in enum_multiheap(max_size, l, min_heap, max_heap):
                yield word


class octal_game(auto_game):
    """无偏 octal game（含 misère，通过 terminal_sg 控制）。"""

    def __init__(self, code="0.106", terminal_sg=0, name=None, max_heap=None):
        self.tags = [""]
        """标签。无偏游戏只有一个空标签。"""

        self.next_tag = {"": ""}
        """每个标签行动后轮到的下一标签。"""

        self.legal_tooks = {"": [set() for _ in range(4)]}
        """记录博弈规则：{标签: [拆分堆数: {拿取子数}]}。"""

        self.max_heap = max_heap
        """各堆大小的上限；None 表示不限制。用于研究 misère 商随堆大小的增长。"""

        super().__init__(charas=["x", "o"], terminal_sg=terminal_sg,
                         name=(code if name is None else name))
        self.renew_rule(code)

    def renew_rule(self, code):
        """根据编码更新游戏规则。"""
        code = self._normalize_code(code)
        self.code = code

        d_list = [chara for chara in code if chara in D_TO_HEAPNUMS]
        for took, d in enumerate(d_list):
            for heap_num in D_TO_HEAPNUMS[d]:
                self.legal_tooks[""][heap_num].add(took)

    @staticmethod
    def _normalize_code(code):
        """把编码转为标准格式：小数点前为 0，末尾没有 0。"""
        if code[:1] == ".":
            code = "0" + code
        while code[-1:] == "0":
            code = code[:-1]
        return code

    # ==================== 描述 ====================

    def describe(self):
        if self.terminal_sg == 0:
            game_name = f"octal game {self.code}"
        elif self.terminal_sg == 1:
            game_name = f"misere octal game {self.code}"
        else:
            game_name = f"{self.terminal_sg}-misere octal game {self.code}"

        moves = []
        for took in sorted(self.legal_tooks[""][0]):
            moves.append(f"({took})->(0)")
        for took in sorted(self.legal_tooks[""][1]):
            moves.append(f"(h+{took})->(h)")
        for took in sorted(self.legal_tooks[""][2]):
            moves.append(f"(h+{took})->(h1,h2)")

        return f"{game_name}: legal moves: {'; '.join(moves)}"

    # ==================== 游戏规则 ====================

    def _no_long_run_fa(self):
        """拒绝含 o^{max_heap+1} 连续段的词（即每个堆大小 <= max_heap）。"""
        K = self.max_heap
        states = list(range(K + 2))
        trans = {}
        for i in range(K):
            trans[(i, "x")] = {0}
            trans[(i, "o")] = {i + 1}
        trans[(K, "x")] = {0}
        trans[(K, "o")] = {K + 1}       # 段长超过 K -> 死状态
        trans[(K + 1, "x")] = {K + 1}
        trans[(K + 1, "o")] = {K + 1}
        return dfa(trans_map=trans, charas=["x", "o"], states=states,
                   init_states={0}, final_states=set(range(K + 1)),
                   name=f"no_run>{K}")

    def get_positions_fa(self):
        """合法局面：空局面 "x"，或 x (x|o)* x（与原程序一致）。

        原程序里 "x" 与 "xx" 都标准化为空局面，故显式接受 "x"。
        若设置了 max_heap，则进一步限制各堆大小不超过 max_heap。
        """
        x_ = nfa.words_acceptor("x", charas=list(self.charas))
        any_ = nfa.words_acceptor(["x", "o"], charas=list(self.charas)) @ "*"
        base = x_ | (x_ @ any_ @ x_)
        if self.max_heap is None:
            return base
        return base & self._no_long_run_fa()

    def to_rewrite(self, tags=None, reverse=False):
        """把行动规则转换成 ox-词的重写（不考虑标签）。"""
        if tags is None:
            tags = self.tags
        elif type(tags) is str:
            tags = [tags]

        rewrites = []
        for tag in tags:
            for took in self.legal_tooks[tag][0]:
                rewrites.append((f"x{took * 'o'}x", "x"))
            for took in self.legal_tooks[tag][1]:
                rewrites.append((f"x{took * 'o'}o", "xo"))
            for took in self.legal_tooks[tag][2]:
                rewrites.append((f"o{took * 'o'}o", "oxo"))

        if reverse:
            rewrites = [(next_subword, subword) for (subword, next_subword) in rewrites]

        return rewrites

    def next_fa(self, fa):
        """后继局面：无标签，直接按规则重写；限制堆大小时与论域求交。"""
        result = fa.comp_rewrite(self.to_rewrite())
        if self.max_heap is not None:
            result = result & self.get_positions_fa()
        return result

    def prev_fa(self, fa):
        """前驱局面：反向重写；限制堆大小时与论域求交（前驱可能超出堆上限）。"""
        result = fa.comp_rewrite(self.to_rewrite(reverse=True))
        if self.max_heap is not None:
            result = result & self.get_positions_fa()
        return result

    # ==================== 标准化与 SG ====================

    def is_legal_word(self, word):
        """合法局面：无偏为 "x" 或 "x(x|o)*x"（字符串扫描，避免重建 FA）。"""
        if type(word) is tuple:
            return True
        return (word.startswith("x") and word.endswith("x")
                and all(c == "x" or c == "o" for c in word))

    def is_extendable_prefix(self, word):
        """有效前缀：空串或以 "x" 开头（可扩展为合法局面）。"""
        if type(word) is tuple:
            return True
        return not word or word[0] == "x"

    def extension_charas(self):
        """BFS 只扩展 x/o（无偏游戏无标签字符）。"""
        return ["x", "o"]

    def standardize(self, word):
        """把局面标准化为按序排列的正整数元组。

        word 为 str 时是 ox-词（"x" 为空局面，其余形如 "x o^h1 x o^h2 ... x"）；
        word 为 tuple 时是已标准化（或未排序）的堆元组。
        """
        if type(word) is str:
            word = tuple(len(o) for o in word.split("x") if o)
        return tuple(heap for heap in sorted(word) if heap > 0)

    def standardize_prefix(self, prefix):
        """把前缀标准化为规范 str（用于"显然等价"的快速归约）。

        两个前缀等价当且仅当：末尾未闭合的 o 段长度相同，且其余 o 段
        （含开头段，故可区分 "x" 开头与 "o" 开头）中大小 > 0 的多重集相同。
        """
        if "x" not in prefix:
            return prefix

        serie = [len(o) for o in prefix.split("x")]
        tail = serie[-1]
        closed = tuple(sorted(h for h in serie[:-1] if h > 0))
        return f"{closed}|{tail}"

    def seed_prefixes(self):
        """合法局面以 x 开头；o 开头的词不可能合法。"""
        return ["x"]

    def enum_standard_suffixes(self, max_size):
        """枚举用于测试前缀同余的标准后缀（原程序 enum_test_suffix 风格）。

        后缀形如 "o^head x o^h1 x ... o^hk x"（multiheap 降序），数量为
        整数拆分级，远小于全部后缀。限制堆大小时各堆与 head 也不超过上限。
        """
        seen = set()
        for multiheap in enum_multiheap(max_size, min_heap=1, max_heap=self.max_heap):
            head_upb = max_size - sum(multiheap) - len(multiheap)
            if self.max_heap is not None:
                head_upb = min(head_upb, self.max_heap)
            for head in range(head_upb):
                suffix = head * "o" + "x" + "x".join("o" * heap for heap in multiheap) + "x"
                if suffix not in seen:
                    seen.add(suffix)
                    yield suffix

    def get_next_words(self, word):
        """word 为标准化后的堆元组；给出所有后继（未排序元组）。"""
        for i, heap in enumerate(word):
            for next_heaps in get_next_heaps(heap, self.legal_tooks[""]):
                yield word[:i] + next_heaps + word[i + 1:]

    def calcul_sg(self, word):
        # normal 无偏游戏的多重堆：SG = 各单堆 SG 的异或（异或拆分）。
        # 这是 Sprague–Grundy 定理：无偏游戏的 disjunctive sum 的 SG 为各分量
        # SG 的异或，可避免对多重堆做指数级的全递归。
        if self.terminal_sg == 0 and self.tags == [""] and len(word) >= 2:
            result = 0
            for heap in word:
                result ^= self.get_sg((heap,))
            return result
        next_sg_set = {self.get_sg(next_word) for next_word in self.get_next_words(word)}
        if not next_sg_set:
            return self.terminal_sg
        return mex(next_sg_set)

    # ==================== 枚举 ====================

    @staticmethod
    def enum_games(return_indexes=True, reverse=False, form="0.xxx|4.xx", terminal_sg=0):
        """枚举 octal game 的序号和编码。"""
        if form == "0.xxx" or form == "0.xxx|4.xx":
            index_upb = (8 ** 3 + 8 ** 2) if "4.xx" in form else (8 ** 3)

            for index in (range(index_upb - 1, -1, -1) if reverse else range(index_upb)):
                code = (f"0.{index // 64 % 8}{index // 8 % 8}{index % 8}"
                        if index < 8 ** 3 else f"4.{index // 8 % 8}{index % 8}")

                if return_indexes:
                    yield (index % 8, index // 8), octal_game(code, terminal_sg)
                else:
                    yield octal_game(code, terminal_sg)
        else:
            raise NotImplementedError

    @staticmethod
    def enum_algper_games():
        """枚举代数循环的 misère octal game 的序号和编码。"""
        for code in ["0.145", "0.157", "0.175", "0.26", "0.355", "0.357",
                     "0.516", "0.54", "0.724", "0.734"]:
            yield octal_game(f"{code}", terminal_sg=1)

    @staticmethod
    def enum_wildquat_games():
        """枚举 wild quaternary 游戏。"""
        for code in ["0.3102", "0.3122", "0.3123", "0.3312"]:
            yield octal_game(f"{code}", terminal_sg=1)


class partizan_octal_game(octal_game):
    """有偏 octal game。规则 L、R 的编码用 : 隔开。"""

    def __init__(self, code, terminal_sg=0, name=None):
        self.tags = ["L", "R"]
        """标签，表示玩家及其对应的规则。"""

        self.next_tag = {"L": "R", "R": "L"}
        """每个标签行动后轮到的下一标签。"""

        self.legal_tooks = {"L": [set() for _ in range(4)], "R": [set() for _ in range(4)]}
        """{标签: [拆分堆数: {拿取子数}]}。"""

        super(octal_game, self).__init__(charas=["L", "R", "x", "o"],
                                         terminal_sg=terminal_sg,
                                         name=(code if name is None else name))
        self.renew_rule(code)

        self.unmovable_heaps = self.get_unmovable_heaps()
        """双方都无法移动的堆（从局面中略去）。"""

    def renew_rule(self, code):
        """根据编码更新游戏规则。"""
        code_L, code_R = code.split(":")
        code_dict = {"L": self._normalize_code(code_L), "R": self._normalize_code(code_R)}

        for tag in self.tags:
            d_list = [chara for chara in code_dict[tag] if chara in D_TO_HEAPNUMS]
            for took, d in enumerate(d_list):
                for heap_num in D_TO_HEAPNUMS[d]:
                    self.legal_tooks[tag][heap_num].add(took)

        self.code = f"{code_dict['L']}:{code_dict['R']}"

    def get_unmovable_heaps(self):
        """无法移动的堆。"""
        unmovable_heaps = {"L": set(), "R": set()}
        for tag in self.tags:
            for heap in range(10):
                if not list(self.get_next_words((tag, (heap,)))):
                    unmovable_heaps[tag].add(heap)
        return unmovable_heaps

    # ==================== budget 映射与 sign-separable 判别 ====================

    def compute_f(self, H):
        """用"最简整数"规则构造性地求单堆 budget 值 f(1..H)（normal play）。

        f(a) = 区间 [L(a), R(a)] 中最接近 0 的整数：
            L(a) = max_{Left 走法 a→(h_i)} [ 1 + Σ f(h_i) ]   （无走法取 -∞）
            R(a) = min_{Right 走法 a→(h_i)} [ -1 + Σ f(h_i) ]  （无走法取 +∞）
        即：L<=0<=R 时 f=0；L>0 时 f=L；R<0 时 f=R。
        若某堆 L(a) > R(a)（热局，含 switch），该游戏不是数，返回 None。
        """
        f = {}
        INF = 10 ** 9
        for h in range(1, H + 1):
            L = -INF
            for (_, nb) in self.get_next_words(("L", (h,))):
                L = max(L, 1 + sum(f[x] for x in nb))
            R = INF
            for (_, nb) in self.get_next_words(("R", (h,))):
                R = min(R, -1 + sum(f[x] for x in nb))
            if L > R:
                return None  # 热局，不是数
            if L <= 0 <= R:
                f[h] = 0
            elif L > 0:
                f[h] = L
            else:
                f[h] = R  # R < 0
        return f

    def is_sign_separable(self, max_size):
        """数值验证是否存在整数 f(h) 使结局由 sign(Σ f(h)) 决定（normal play）。

        即对所有总 token <= max_size 的多重堆 M：
            get_sg(("L", M)) == 1  ⟺  Σ f(h) > 0
            get_sg(("R", M)) == 1  ⟺  Σ f(h) < 0
        """
        f = self.compute_f(max_size)
        if f is None:
            return False
        for M in enum_multiheap(max_size):
            v = sum(f.get(h, 0) for h in M)
            if (self.get_sg(("L", M)) == 1) != (v > 0):
                return False
            if (self.get_sg(("R", M)) == 1) != (v < 0):
                return False
        return True

    # ==================== (完全/几乎) 预算判别 ====================

    # misère 下（完全/几乎）预算游戏的查表（仅 2 位有偏游戏）。
    # 来源：results/octal/misere_budgetary_14.txt（对偶递推 + 符号反转 + val=0->N）。
    # 键用规范化编码（末尾 0 已去掉，如 "0.10" -> "0.1"）。
    _MISERE_COMPLETE_CODES = frozenset({
        "0.02:0.01", "0.1:0.01", "0.1:0.02", "0.1:0.03",
        "0.11:0.02", "0.12:0.01", "0.2:0.1",
    })
    # 注意：几乎预算还需预算 f 有正有负（否则仍有结局 DFA），故查表只保留混合符号的。
    _MISERE_ALMOST_CODES = frozenset({
        "0.11:0.03", "0.12:0.11", "0.2:0.11", "0.21:0.11", "0.3:0.11",
    })

    def _find_switch_heaps(self, H, misere=False):
        """找 switch 堆（递推 L(a)>R(a) 失效处）。返回 (f, switch列表)。

        f 为 cold 堆的 budget（switch 堆记为 None）；走法产生 switch 堆则跳过。
        misere=False 用 normal 递推，True 用对偶递推（交换 Left/Right 角色）。
        """
        f = {}
        hot = []
        INF = 10 ** 9
        for h in range(1, H + 1):
            L = -INF
            for (_, nb) in self.get_next_words(("R" if misere else "L", (h,))):
                if any(x in hot for x in nb):
                    continue
                L = max(L, 1 + sum(f.get(x, 0) for x in nb))
            R = INF
            for (_, nb) in self.get_next_words(("L" if misere else "R", (h,))):
                if any(x in hot for x in nb):
                    continue
                R = min(R, -1 + sum(f.get(x, 0) for x in nb))
            if L > R:
                hot.append(h)
                f[h] = None
            else:
                f[h] = 0 if (L <= 0 <= R) else (L if L > 0 else R)
        return f, hot

    def is_budgetary(self, H=64, mixed=True):
        """当前玩法下是否是（完全）预算的：无 switch 堆。

        mixed=True 时额外要求预算 f 混合符号（有正有负）；mixed=False 只要求无
        switch（旧定义）。

        normal：简单规则（compute_f 处处有定义，即 L(a)<=R(a) 对每个堆 a）。
        misère：查表（2 位有偏游戏，对偶递推 + 符号反转 + val=0->N）。
        """
        if self.terminal_sg == 1:
            return self.code in self._MISERE_COMPLETE_CODES
        f = self.compute_f(H)
        if f is None:
            return False
        if not mixed:
            return True
        return any(v > 0 for v in f.values()) and any(v < 0 for v in f.values())

    def is_almost_budgetary(self, H=64, mixed=True):
        """当前玩法下是否是几乎预算的：开关集有限。

        mixed=True 时额外要求冷堆预算 f 混合符号（有正有负）；mixed=False 只要求
        开关集有限（旧定义）。

        normal：开关集有限（最终周期确认）+（可选）检查预算符号混合。
        misère：查表（2 位有偏游戏，仅保留预算混合符号的）。
        """
        if self.terminal_sg == 1:
            return self.code in self._MISERE_ALMOST_CODES
        f, hot = self._find_switch_heaps(H, misere=False)
        if not hot:
            return False
        # 快速初筛：H 范围内的 switch 标志若在最终周期尾部仍有开关，则开关集无限。
        from auto_games.budget_prover import _confirm_switch_tail, _ultimate_period
        hot_set = set(hot)
        flags = [1 if h in hot_set else 0 for h in range(1, H + 1)]
        pp = _ultimate_period(flags)
        if pp is None:
            return False
        p, _ = pp
        if any(flags[p:]):
            return False
        # 候选再在更大的 H 上确认尾部确实全冷。
        ok, _, _ = _confirm_switch_tail(self, hot_set, H=max(256, 4 * H))
        if not ok:
            return False
        if not mixed:
            return True
        vals = [v for v in f.values() if v is not None]
        return any(v > 0 for v in vals) and any(v < 0 for v in vals)

    def is_partial_budgetary(self, H=64):
        """当前玩法下是否是部分预算的：在 {a,b} 上有局部预算（f(a)f(b)<0）。

        normal：查表（2 位有偏游戏，b<a<=13 范围内 167 个）。
        misère：查表（b<a<=6，val=0 -> N，131 个）。
        """
        if self.terminal_sg == 1:
            return self.code in _load_partial_budgetary_misere_codes()
        return self.code in _load_partial_budgetary_codes()

    # ==================== WCA 搜索与证明 ====================

    def encode_word(self, M):
        """把（已标准化）堆元组 M 编码为 ox-词 "x o^h1 x o^h2 ... x"（空局面为 "x"）。"""
        return "x" + "".join("o" * h + "x" for h in M)

    def get_wca(self, max_size=14, dmax=30, amax=30, bmax=120):
        """搜索 budget-race 的 WCA（盲单计数器自动机，结局语言）。

        步骤：
            1. 用最简整数递推 compute_f 求预算 f（构造性定义）；
            2. 检测 f 的线性周期结构 (h0, a, b, d)，f(h)=⌊(a·h+b)/d⌋ (h>=h0)；
            3. 用 from_budget 构造 WCA；
            4. 数值验证 WCA 结局（计数器符号）与游戏结局一致。

        返回 (status, wca)：
            ("not_budget_race", None)   热局（compute_f 返回 None，非数）；
            ("not_linear_floor", None)  f 存在但非线性周期，无法构造 WCA；
            ("proved", wca)             构造成功且验证通过；
            ("not_proved", wca)         构造成功但验证失败（应视为数值误差）。
        """
        from WCA import from_budget, detect_linear_floor_preperiod, COND_ZERO

        f = self.compute_f(max_size)
        if f is None:
            return ("not_budget_race", None)

        det = detect_linear_floor_preperiod(f, dmax=dmax, amax=amax, bmax=bmax)
        if det is None:
            return ("not_linear_floor", None)

        wca_m = from_budget(f, condition=COND_ZERO, name=f"wca({self.code})")
        ok = self.verify_spa_recursive(wca_m, max_size)
        return ("proved" if ok else "not_proved", wca_m)

    def verify_wca(self, wca_m, max_size=14):
        """数值验证 WCA 的结局与游戏结局一致（到总 token 数 <= max_size）。

        budget-race 结局：计数器 = d·Σ f(M)，其符号决定
            (L, M) 是 Left 胜  ⟺  符号 > 0；
            (R, M) 是 Right 胜 ⟺  符号 < 0。
        """
        for M in enum_multiheap(max_size):
            counter = wca_m.weight(self.encode_word(M))
            sign = 0 if counter == 0 else (1 if counter > 0 else -1)
            if self.get_sg(("L", M)) != (1 if sign > 0 else 0):
                return False
            if self.get_sg(("R", M)) != (1 if sign < 0 else 0):
                return False
        return True

    def verify_wca_recursive(self, wca_m, max_size=14):
        """递归式证明：WCA 的计数器符号满足 normal play 结局的递归定义。

        对每个局面 M（总 token <= max_size）验证：
            (i)  counter(M) > 0  ⟺  存在 Left 走法 M→M' 使 counter(M') >= 0；
            (ii) counter(M) < 0  ⟺  存在 Right 走法 M→M' 使 counter(M') <= 0。

        其中 counter = d·Σ f(M)（WCA 的计数器）。这两条正是结局递归
            Win_L(M) = [存在 Left 走法到 ¬Win_R]，Win_R(M) = [存在 Right 走法到 ¬Win_L]
        以预算形式写出（终局 counter=0 自然满足）。全部成立 ⟹ WCA 正确刻画结局。
        """
        for M in enum_multiheap(max_size):
            counter = wca_m.weight(self.encode_word(M))
            left_reaches_nonneg = any(
                wca_m.weight(self.encode_word(tuple(sorted(nb)))) >= 0
                for (_, nb) in self.get_next_words(("L", M)))
            if (counter > 0) != left_reaches_nonneg:
                return False
            right_reaches_nonpos = any(
                wca_m.weight(self.encode_word(tuple(sorted(nb)))) <= 0
                for (_, nb) in self.get_next_words(("R", M)))
            if (counter < 0) != right_reaches_nonpos:
                return False
        return True

    def next_wca(self, wca_m, tag, max_size=14):
        """前驱 WCA：{M : 存在 tag 走法 M→M' 使 M' ∈ L(wca_m)}。

        把游戏走法写成 WCA 语言运算：走法 h→(h_i) 使计数器变化
        d·Δ = counter(h_i) - counter(h)，前驱贡献 = shift_counter(d·Δ) ∩ 含堆 h。
        对所有堆 h 与走法取并。
        """
        from WCA import contains_subword

        result = None
        for h in range(1, max_size + 1):
            for (_, nb) in self.get_next_words((tag, (h,))):
                nb = tuple(sorted(nb))
                d_delta = (wca_m.weight(self.encode_word(nb))
                           - wca_m.weight(self.encode_word((h,))))
                contrib = wca_m.shift_counter(d_delta)
                contrib = contrib.intersect(contains_subword(self.encode_word((h,))))
                result = contrib if result is None else result.union(contrib)
        return result

    def verify_wca_recursive_ops(self, wca_m, max_size=14):
        """递归式证明（WCA 运算版）：把游戏走法写成 WCA 语言运算验证结局递归。

        用 next_wca 构造 next_L(¬Win_R)、next_R(¬Win_L)，再逐局面验证：
            Win_L = next_L(¬Win_R)，Win_R = next_R(¬Win_L)。
        """
        from WCA import COND_POS, COND_NEG

        win_L = wca_m.copy(name="Win_L")
        win_L.condition = COND_POS                      # {counter > 0}
        win_R = wca_m.copy(name="Win_R")
        win_R.condition = COND_NEG                      # {counter < 0}
        not_win_R = wca_m.copy(name="¬Win_R")
        not_win_R.condition = frozenset({0, 1})         # {counter >= 0}
        not_win_L = wca_m.copy(name="¬Win_L")
        not_win_L.condition = frozenset({0, -1})        # {counter <= 0}

        nl = self.next_wca(not_win_R, "L", max_size)
        nr = self.next_wca(not_win_L, "R", max_size)

        for M in enum_multiheap(max_size):
            w = self.encode_word(M)
            if win_L.accepts(w) != nl.accepts(w):
                return False
            if win_R.accepts(w) != nr.accepts(w):
                return False
        return True

    def next_spa(self, wca_m, base_sl, tag, max_size=14):
        """前驱 SPA（半线性自动机）：{M : ∃ tag 走法 M→M' 使 counter(M') ∈ base_sl}。

        走法 h→(h_i) 使计数器变化 d·Δ = counter(h_i) - counter(h)；
        前驱贡献 = (含堆 h, base_sl.shift(-d·Δ))。对所有 h 与走法取并。
        """
        from SPA import SPA
        from WCA import contains_subword

        pieces = []
        for h in range(1, max_size + 1):
            for (_, nb) in self.get_next_words((tag, (h,))):
                nb = tuple(sorted(nb))
                d_delta = (wca_m.weight(self.encode_word(nb))
                           - wca_m.weight(self.encode_word((h,))))
                pieces.append((contains_subword(self.encode_word((h,))),
                               base_sl.shift(-d_delta)))
        return SPA(pieces, budget=wca_m)

    def _verify_cold_local(self, f, max_size):
        """局部冷条件（"Win ⊆ next" 方向的每堆形式，无枚举）。

        f(h)>0 ⟹ ∃ Left 走法使 Σ f = f(h)-1（预算恰好减 1，故能到 >=0）；
        f(h)<0 ⟹ ∃ Right 走法使 Σ f = f(h)+1。
        这正是 compute_f 的"最简整数"规则对 f(h)=L(h)/R(h) 的保证。
        """
        for h in range(1, max_size + 1):
            fh = f.get(h, 0)
            if fh > 0:
                if not any(sum(f.get(x, 0) for x in nb) == fh - 1
                           for (_, nb) in self.get_next_words(("L", (h,)))):
                    return False
            elif fh < 0:
                if not any(sum(f.get(x, 0) for x in nb) == fh + 1
                           for (_, nb) in self.get_next_words(("R", (h,)))):
                    return False
        return True

    def verify_spa_recursive(self, wca_m, max_size=14):
        """递归式证明（半线性自动机版，全自动机层、无局面枚举）。

        Win_L = next_L(¬Win_R)、Win_R = next_R(¬Win_L)：
        * "next ⊆ Win" 方向用 SPA 的 SemiLinear 包含判定；
        * "Win ⊆ next" 方向用局部冷条件（每堆检查，等价于 compute_f 的保证）。
        """
        from SPA import SPA, pos, neg, nonneg, nonpos

        win_L = SPA([(None, pos())], budget=wca_m)
        win_R = SPA([(None, neg())], budget=wca_m)
        nl = self.next_spa(wca_m, nonneg(), "L", max_size)   # next_L(¬Win_R)
        nr = self.next_spa(wca_m, nonpos(), "R", max_size)   # next_R(¬Win_L)

        # 自动机层：next ⊆ Win（SPA 的 SemiLinear 包含）
        if not nl.is_subset_of(win_L) or not nr.is_subset_of(win_R):
            return False
        # 局部冷条件：Win ⊆ next（每堆检查，无局面枚举）
        f = self.compute_f(max_size)
        if not self._verify_cold_local(f, max_size):
            return False
        return True

    # ==================== 描述 ====================

    def describe(self):
        if self.terminal_sg == 0:
            game_name = f"partizan octal game {self.code}"
        elif self.terminal_sg == 1:
            game_name = f"partizan misere octal game {self.code}"
        else:
            game_name = f"partizan {self.terminal_sg}-misere octal game {self.code}"

        parts = [game_name]
        for tag in self.tags:
            moves = []
            for took in sorted(self.legal_tooks[tag][0]):
                moves.append(f"({took})->(0)")
            for took in sorted(self.legal_tooks[tag][1]):
                moves.append(f"(h+{took})->(h)")
            for took in sorted(self.legal_tooks[tag][2]):
                moves.append(f"(h+{took})->(h1,h2)")
            parts.append(f"{tag}: {'; '.join(moves)}")

        return "  ".join(parts)

    # ==================== 游戏规则 ====================

    def is_legal_word(self, word):
        """合法局面：(L|R) x，或 (L|R) x (x|o)* x。"""
        if type(word) is tuple:
            return True
        if not word or word[0] not in ("L", "R"):
            return False
        body = word[1:]
        return (body.startswith("x") and body.endswith("x")
                and all(c == "x" or c == "o" for c in body))

    def is_extendable_prefix(self, word):
        """有效前缀：空串、标签 L/R，或标签 + x 开头（标签后必须是 x）。"""
        if type(word) is tuple:
            return True
        if not word:
            return True
        if word[0] not in ("L", "R"):
            return False
        return len(word) == 1 or word[1] == "x"

    def get_positions_fa(self):
        """合法局面：(L|R) x，或 (L|R) x (x|o)* x。"""
        tag_ = nfa.words_acceptor(["L", "R"], charas=list(self.charas))
        x_ = nfa.words_acceptor("x", charas=list(self.charas))
        any_ = nfa.words_acceptor(["x", "o"], charas=list(self.charas)) @ "*"
        return tag_ @ (x_ | (x_ @ any_ @ x_))

    def next_fa(self, fa):
        """后继：去掉标签、按该标签规则重写、加下一标签。"""
        result = None
        for tag in self.tags:
            next_tag = self.next_tag[tag]
            body = fa.left_quot([tag])
            moved = body.comp_rewrite(self.to_rewrite([tag]))
            tagged = nfa.words_acceptor([next_tag], charas=list(self.charas)) @ moved
            result = tagged if result is None else (result | tagged)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    def prev_fa(self, fa):
        """前驱：反向重写并换标签。"""
        result = None
        for tag in self.tags:
            prev_tag = self.next_tag[tag]
            body = fa.left_quot([tag])
            moved = body.comp_rewrite(self.to_rewrite([prev_tag], reverse=True))
            tagged = nfa.words_acceptor([prev_tag], charas=list(self.charas)) @ moved
            result = tagged if result is None else (result | tagged)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    # ==================== 标准化与 SG ====================

    def standardize(self, word):
        """把局面标准化为 (标签, 按序排列的正整数元组)。

        word 为 str 时是标签 + ox-词（如 "Lx" 为空局面、"Lxox" 为单堆 (1,)）；
        word 为 tuple 时是 (标签, 堆元组)。
        """
        if type(word) is str:
            tag = word[:1]
            body = tuple(len(o) for o in word[1:].split("x") if o)
            word = (tag, body)

        tag, body = word
        body = tuple(sorted(heap for heap in body if heap > 0))

        # 去掉双方都无法移动的堆
        if self.unmovable_heaps is not None:
            body = tuple(heap for heap in body if
                         (heap not in self.unmovable_heaps["L"])
                         or (heap not in self.unmovable_heaps["R"]))

        return (tag, body)

    def seed_prefixes(self):
        """合法局面以标签 L 或 R 开头；x、o 开头不可能合法。"""
        return ["L", "R"]

    def enum_standard_suffixes(self, max_size):
        """枚举测试后缀（无标签 ox 后缀；标签只出现在前缀）。"""
        seen = set()
        for multiheap in enum_multiheap(max_size, min_heap=1):
            for head in range(max_size - sum(multiheap) - len(multiheap)):
                suffix = head * "o" + "x" + "x".join("o" * heap for heap in multiheap) + "x"
                if suffix not in seen:
                    seen.add(suffix)
                    yield suffix

    def get_next_words(self, word):
        """word 为 (标签, 堆元组)；给出所有后继。"""
        tag, body = word
        next_tag = self.next_tag[tag]

        for i, heap in enumerate(body):
            for next_heaps in get_next_heaps(heap, self.legal_tooks[tag]):
                next_body = body[:i] + next_heaps + body[i + 1:]
                yield (next_tag, next_body)

    def standardize_prefix(self, prefix):
        """把前缀标准化为规范 str（用于"显然等价"的快速归约）。

        partizan 的前缀 = 标签 + ox 词；标签必须相同，末尾未闭合 o 段长度
        相同，其余 o 段（含开头段）中大小 > 0 的多重集相同。
        """
        if "x" not in prefix:
            return prefix

        tag = prefix[0]
        serie = [len(o) for o in prefix[1:].split("x")]
        tail = serie[-1]
        closed = tuple(sorted(h for h in serie[:-1] if h > 0))
        return f"{tag}{closed}|{tail}"

    # ==================== 枚举 ====================

    @staticmethod
    def enum_games(return_indexes=True, reverse=False, form="0.xx|4.x", terminal_sg=0):
        """枚举 partizan octal game 的序号和编码。"""
        if form == "0.xx" or form == "0.xx|4.x":
            index_L_upb = 72 if "4.x" in form else 64

            for index_L in (range(index_L_upb - 1, -1, -1) if reverse else range(index_L_upb)):
                code_L = (f"0.{index_L // 8 % 8}{index_L % 8}"
                          if index_L < 64 else f"4.{index_L % 8}")

                for index_R in (range(index_L, -1, -1) if reverse else range(index_L + 1)):
                    code_R = (f"0.{index_R // 8 % 8}{index_R % 8}"
                              if index_R < 64 else f"4.{index_R % 8}")
                    code = f"{code_L}:{code_R}"

                    if return_indexes:
                        yield (index_L, index_R), partizan_octal_game(code, terminal_sg)
                    else:
                        yield partizan_octal_game(code, terminal_sg)
        else:
            raise NotImplementedError
