"""
auto_games.quaternary：四进制游戏（编码只含 0~3、不可拆堆的 octal game）的 p 进制
交织表示。

四进制游戏的移动只会"拿走后剩 0 堆（整堆拿走）"或"拿走后剩 1 堆（减小子）"，
不会把堆拆开，因此堆数不会上升，可以固定讨论一个堆数 d（元组维数）。

对 d 维局面 (x_1, ..., x_d)，给定素数 p，把每个堆按 p 进制展开后逐位交织：
    x_1 的第 0 位, x_2 的第 0 位, ..., x_d 的第 0 位,
    x_1 的第 1 位, x_2 的第 1 位, ..., x_d 的第 1 位, ...
末尾用 0 补齐（末尾的 0 不影响局面）。这样局面成为字符表 [0, 1, ..., p-1] 上的词，
词长为 d 的倍数。我们用它来研究原本（ox-词表示下）找不到结局 FA 的游戏在
p 进制自动结构下是否反而有结局 FA。
"""
from itertools import product

import FA
from FA import *
from FT import nft

from auto_games import OUTCOME, auto_game, mex
from auto_games.heap_game import heap_game

from auto_games.octal_games import D_TO_HEAPNUMS


def _normalize_code(code):
    """把 octal 编码转为标准格式：小数点前为 0，末尾没有 0。"""
    if code[:1] == ".":
        code = "0" + code
    while code[-1:] == "0":
        code = code[:-1]
    return code


def all_words(alphabet, length):
    """枚举 alphabet 上长度为 length 的全部词。"""
    if length == 0:
        yield ""
        return
    for ch in alphabet:
        for rest in all_words(alphabet, length - 1):
            yield ch + rest


class quaternary_game(heap_game):
    """四进制游戏（p 进制交织表示、固定 d 个堆）。"""

    def __init__(self, code="0.3102", p=2, d=2, terminal_sg=0, name=None):
        self.p = p
        self.d = d
        self.digits = [str(i) for i in range(p)]
        """p 进制字符表。"""

        self.legal_tooks = [set() for _ in range(2)]
        """[整堆拿走的 took 集合, 减小子(剩1堆)的 took 集合]。"""

        self.periodic = False
        """是否为周期编码 0.(d1...dm)^inf。"""

        self.block = None
        """周期编码的块（数字列表）；非周期时为 None。"""

        self.block_len = 0
        """周期编码的块长。"""

        super().__init__(charas=self.digits, terminal_sg=terminal_sg,
                         name=(name if name is not None else f"quat[{code}]_p{p}_d{d}"))
        self.renew_rule(code)

    # ==================== 规则解析 ====================

    def renew_rule(self, code):
        self.legal_tooks = [set() for _ in range(2)]
        self.periodic = False
        self.block = None
        self.block_len = 0

        # 周期编码 0.(d1...dm) 或 0.(d1...dm)^inf / ^∞
        if "(" in code:
            start = code.index("(") + 1
            end = code.index(")", start)
            block_str = code[start:end]
            block = [int(c) for c in block_str if c.isdigit()]
            if block:
                self.periodic = True
                self.block = block
                self.block_len = len(block)
                self.code = code
                return

        # 有限编码
        code = _normalize_code(code)
        self.code = code
        d_list = [c for c in code if c in D_TO_HEAPNUMS]
        for took, d in enumerate(d_list):
            for heap_num in D_TO_HEAPNUMS[d]:
                if heap_num < 2:            # 四进制游戏不含拆堆（heap_num 2/3）
                    self.legal_tooks[heap_num].add(took)

    def _in_remove(self, h):
        """堆 h 是否可整堆拿走。"""
        if self.periodic:
            return self.block[(h - 1) % self.block_len] in (1, 3)
        return h in self.legal_tooks[0]

    def _subtract_tooks(self, h):
        """枚举堆 h 的所有"减小子"took（t < h）。"""
        if self.periodic:
            m = self.block_len
            for r in range(m):
                if self.block[r] in (2, 3):
                    k = r + 1
                    while k < h:
                        yield k
                        k += m
        else:
            for t in self.legal_tooks[1]:
                if h > t:
                    yield t

    # ==================== 描述 ====================

    def describe(self):
        rule = "normal" if self.terminal_sg == 0 else f"misère(t={self.terminal_sg})"
        if self.periodic:
            return (f"quaternary {self.code} p={self.p} d={self.d} ({rule}): "
                    f"periodic block={self.block}")
        rm = sorted(self.legal_tooks[0])
        sub = sorted(self.legal_tooks[1])
        return (f"quaternary {self.code} p={self.p} d={self.d} ({rule}): "
                f"remove={rm}, subtract={sub}")

    # ==================== 游戏规则 ====================

    def get_positions_fa(self):
        """合法局面：词长为 d 的倍数。"""
        digit = nfa.words_acceptor(self.digits, charas=list(self.charas))
        return (digit @ self.d) @ "*"

    def next_fa(self, fa):
        """后继：对每个堆施加"整堆拿走"或"减小子"，用变换器复合。

        周期编码（无限 took 集）需"周期减法变换器"，此处暂不支持。
        """
        if self.periodic:
            raise NotImplementedError("周期编码的 next_fa 需周期减法变换器，尚未实现")
        result = None
        for k in range(self.d):
            for t in self.legal_tooks[0]:          # 整堆拿走（堆==t）
                valid = self._heap_eq_fa(k, t)
                moved = (fa & valid) @ self._set_heap_ft(k, 0)
                result = moved if result is None else (result | moved)
            for t in self.legal_tooks[1]:          # 减小子（堆>t）
                valid = self._heap_gt_fa(k, t)
                moved = (fa & valid) @ self._sub_heap_ft(k, t)
                result = moved if result is None else (result | moved)
        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    def prev_fa(self, fa):
        """前驱：用前向（长度保持的）变换器取定义域，再与合法移动条件求交。

        对"整堆拿走"(heap==t -> 0)：前驱 = {u' : heap==t 且 (u' 把该堆置 0) ∈ fa}。
        对"减小子"(heap>t -> heap-t)：前驱 = {u' : heap>t 且 (u' 减 t) ∈ fa}。
        两者都用长度保持的"置 0"/"减 t"变换器，避免了逆变换的长度扩展问题。
        """
        if self.periodic:
            raise NotImplementedError("周期编码的 prev_fa 需周期减法变换器，尚未实现")
        result = None
        for k in range(self.d):
            for t in self.legal_tooks[0]:          # 整堆拿走
                dom = self._set_heap_ft(k, 0).restrict_image(fa).domain()
                moved = dom & self._heap_eq_fa(k, t)
                result = moved if result is None else (result | moved)
            for t in self.legal_tooks[1]:          # 减小子
                dom = self._sub_heap_ft(k, t).restrict_image(fa).domain()
                moved = dom & self._heap_gt_fa(k, t)
                result = moved if result is None else (result | moved)
        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    # ==================== 标准化与 SG ====================

    def is_legal_word(self, word):
        if type(word) is tuple:
            return (len(word) == self.d
                    and all(type(h) is int and h >= 0 for h in word))
        return super().is_legal_word(word)

    def standardize(self, word):
        """把局面词标准化为 d 维堆元组。"""
        if type(word) is str:
            heaps = [0] * self.d
            for j, ch in enumerate(word):
                heaps[j % self.d] += int(ch) * (self.p ** (j // self.d))
            word = tuple(heaps)
        return word

    def encode(self, word):
        """把 d 维堆元组编码为最短交织词（standardize 的逆）。"""
        m = 0
        for h in word:
            m = max(m, len(self._p_digits(h)))
        out = []
        for block in range(m):
            for k in range(self.d):
                ds = self._p_digits(word[k])
                out.append(str(ds[block]) if block < len(ds) else "0")
        return "".join(out)

    def standardize_prefix(self, prefix):
        """前缀标准化。

        p 进制交织表示下，前缀（部分数字序列）完全由自身确定，没有非平凡的
        "显然等价"（不同前缀代表不同的部分局面，未来行为不同）。故直接返回
        前缀本身，仅依赖同余归约合并状态。
        """
        return prefix

    def seed_prefixes(self):
        return list(self.digits)

    def enum_standard_suffixes(self, max_size):
        """测试后缀：{0..p-1} 上长度 <= max_size 的全部词。"""
        yield ""
        for length in range(1, max_size + 1):
            for w in all_words(self.digits, length):
                yield w

    def get_next_words(self, word):
        """word 为 d 维堆元组；给出所有后继（元组）。"""
        for i, heap in enumerate(word):
            if self._in_remove(heap):              # 整堆拿走 -> 0
                nw = list(word)
                nw[i] = 0
                yield tuple(nw)
            for t in self._subtract_tooks(heap):   # 减小子
                nw = list(word)
                nw[i] = heap - t
                yield tuple(nw)

    # ==================== p 进制算术变换器与判定 ====================

    def _p_digits(self, n):
        """n 的 p 进制数字（低位在前）。n=0 时为空表（表示"所有位都是 0"）。"""
        ds = []
        while n:
            ds.append(n % self.p)
            n //= self.p
        return ds

    def _sub_heap_ft(self, k, t):
        """变换器：把第 k 个堆减 t（低位借位）。输入输出字符表同为 digits。"""
        return self._arith_heap_ft(k, t, add=False)

    def _add_heap_ft(self, k, t):
        """变换器：把第 k 个堆加 t（低位进位）。"""
        return self._arith_heap_ft(k, t, add=True)

    def _arith_heap_ft(self, k, t, add):
        p = self.p
        t_digits = self._p_digits(t)
        m = len(t_digits)
        states = [(par, plc, carry)
                  for par in range(self.d)
                  for plc in range(m + 1)
                  for carry in (0, 1)]
        trans = {}
        for (par, plc, carry) in states:
            td = t_digits[plc] if plc < m else 0
            for dg in range(p):
                ch = str(dg)
                if par == k:
                    if add:
                        val = dg + td + carry
                        out = str(val % p)
                        ncarry = val // p
                    else:
                        val = dg - td - carry
                        if val < 0:
                            out = str(val + p)
                            ncarry = 1
                        else:
                            out = str(val)
                            ncarry = 0
                    nplc = min(plc + 1, m)
                else:
                    out = ch
                    ncarry = carry
                    nplc = plc
                nxt = ((par + 1) % self.d, nplc, ncarry)
                trans.setdefault(((par, plc, carry), ch), set()).add((nxt, out))
        # 终止状态与输出
        final_outputs = {}
        for (par, plc, carry) in states:
            if not add:
                # 减法：借位须为 0（否则输入 < t，非法），无需扩展
                if carry == 0:
                    final_outputs[(par, plc, carry)] = {""}
            else:
                # 加法：进位可延伸到词尾，需输出"剩余待加的值"（t 的高位 + 进位）
                if par == 0:
                    final_outputs[(par, plc, carry)] = {
                        self._rem_block_output(k, t, plc, carry)}
        return nft(trans_map=trans, in_charas=list(self.charas),
                   out_charas=list(self.charas), states=states,
                   init_states={(0, 0, 0)}, final_outputs=final_outputs,
                   name=f"{'-' if not add else '+'}{t}@{k}")

    def _rem_block_output(self, k, t, plc, carry):
        """加法的词尾扩展：把剩余待加值 (t // p^plc + carry) 按交织格式输出。"""
        rem = (t // (self.p ** plc)) + carry
        ds = []
        while rem:
            ds.append(rem % self.p)
            rem //= self.p
        return "".join("0" * k + str(d) + "0" * (self.d - k - 1) for d in ds)

    def _set_heap_ft(self, k, c):
        """变换器：把第 k 个堆设为常数 c（其余堆不变）。"""
        p = self.p
        c_digits = self._p_digits(c)
        m = len(c_digits)
        states = [(par, plc) for par in range(self.d) for plc in range(m + 1)]
        trans = {}
        for (par, plc) in states:
            cd = c_digits[plc] if plc < m else 0
            for dg in range(p):
                ch = str(dg)
                out = str(cd) if par == k else ch
                nplc = min(plc + 1, m) if par == k else plc
                nxt = ((par + 1) % self.d, nplc)
                trans.setdefault(((par, plc), ch), set()).add((nxt, out))
        return nft(trans_map=trans, in_charas=list(self.charas),
                   out_charas=list(self.charas), states=states,
                   init_states={(0, 0)}, final_outputs={s: {""} for s in states},
                   name=f"set{k}={c}")

    def _heap_eq_fa(self, k, c):
        """第 k 个堆 == c 的 FA。"""
        p = self.p
        c_digits = self._p_digits(c)
        m = len(c_digits)
        # 状态：(par, plc, ok)；plc 已确认的 c 位数（封顶 m），ok 是否匹配
        states = [(par, plc, ok)
                  for par in range(self.d)
                  for plc in range(m + 1)
                  for ok in (0, 1)]
        trans = {}
        for (par, plc, ok) in states:
            cd = c_digits[plc] if plc < m else 0
            for dg in range(p):
                ch = str(dg)
                if par == k:
                    nok = 1 if (ok and dg == cd) else 0
                    nplc = min(plc + 1, m)
                else:
                    nok = ok
                    nplc = plc
                nxt = ((par + 1) % self.d, nplc, nok)
                trans.setdefault(((par, plc, ok), ch), set()).add(nxt)
        # 终止：匹配且已确认完 c 的全部数字（c>0 时需读完至少 m 个该堆数字；
        # c=0 时 m=0，任何"全 0"（含空词）都被接受）
        final = {s for s in states if s[2] == 1 and s[1] >= m}
        return dfa(trans_map=trans, charas=list(self.charas), states=states,
                   init_states={(0, 0, 1)}, final_states=final,
                   name=f"heap{k}={c}", max_state_num=FA.MAX_STATE_NUM)

    def _heap_gt_fa(self, k, t):
        """第 k 个堆 > t 的 FA。"""
        # 用 p 进制比较：从低位到高位比较不便，改用"补集"：非 (<= t)。
        # <= t 即等于某个 0..t 的数；> t 为其余。
        leq = None
        for c in range(t + 1):
            fa = self._heap_eq_fa(k, c)
            leq = fa if leq is None else (leq | fa)
        return -leq

    # ==================== 枚举 ====================

    @staticmethod
    def enum_games(return_indexes=False, codes=None, p=2, d=2, terminal_sg=0):
        if codes is None:
            codes = ["0.3102", "0.3122", "0.3123", "0.3312"]
        for code in codes:
            game = quaternary_game(code, p=p, d=d, terminal_sg=terminal_sg)
            if return_indexes:
                yield code, game
            else:
                yield game
