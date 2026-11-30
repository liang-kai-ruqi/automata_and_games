"""
auto_games.subtraction2d：二维减法游戏（subtraction game in two dimensions）。

局面是二元组 (x, y)（x, y >= 0），移动集 S 是一族二维向量 (a, b)。
一次移动把局面映到 (x-a, y-b)，要求结果两个分量都 >= 0。

与论文（Larsson–Saha–Yokoo, "Subtraction games in more than one dimension"）
不同，我们允许移动向量有负分量：只要 a + b > 0，总坐标和 x + y 就严格减小，
游戏仍有限步终止。例如 (-1, 2) 表示 x 增 1、y 减 2（总和减 1）。

局面用与 quaternary_game 相同的 p 进制交织表示（默认 p=2）：字符表 [0..p-1]，
(x, y) 编码为 x_0 y_0 x_1 y_1 ...（低位在前），末尾补 0。
"""
from FA import *
from FT import nft

from auto_games import OUTCOME, auto_game, mex
from auto_games.quaternary import quaternary_game


class subtraction2d_game(quaternary_game):
    """二维减法游戏（p 进制交织表示，移动集 S 允许负分量）。"""

    def __init__(self, S, p=2, terminal_sg=0, name=None):
        self.S = sorted({tuple(s) for s in S})
        """移动集：二维向量 (a, b) 的集合。"""
        for a, b in self.S:
            if a + b <= 0:
                raise ValueError(f"减法向量 ({a},{b}) 的两分量和须为正（否则不终止）")

        self.p = p
        self.d = 2
        self.digits = [str(i) for i in range(p)]

        super(quaternary_game, self).__init__(
            charas=self.digits, terminal_sg=terminal_sg,
            name=(name if name is not None else f"sub2d{self.S}_p{p}"))

    # ==================== 描述 ====================

    def describe(self):
        rule = "normal" if self.terminal_sg == 0 else f"misère(t={self.terminal_sg})"
        return f"2D subtraction game S={self.S} p={self.p} ({rule})"

    # ==================== 游戏规则 ====================

    def get_next_words(self, word):
        """word = (x, y)；给出所有后继（分量相减）。"""
        x, y = word
        for a, b in self.S:
            nx, ny = x - a, y - b
            if nx >= 0 and ny >= 0:
                yield (nx, ny)

    # ==================== 移动的 FA 层实现 ====================

    def _heap_ge_fa(self, k, c):
        """第 k 个堆 >= c 的 FA（c <= 0 时无约束，返回 None）。"""
        if c <= 0:
            return None
        lt = None
        for i in range(c):
            fa = self._heap_eq_fa(k, i)
            lt = fa if lt is None else (lt | fa)
        return -lt

    def _valid_fa(self, a, b):
        """移动 (a,b) 合法性的 FA：x >= a 且 y >= b（负分量自动满足）。"""
        fas = []
        for k, c in ((0, a), (1, b)):
            f = self._heap_ge_fa(k, c)
            if f is not None:
                fas.append(f)
        if not fas:
            return None
        result = fas[0]
        for f in fas[1:]:
            result = result & f
        return result

    def _move_ft(self, a, b):
        """变换器：把局面映到 (x-a, y-b)（负分量即加法）。"""
        T = None
        if a != 0:
            T = self._arith_heap_ft(0, abs(a), add=(a < 0))
        if b != 0:
            Tb = self._arith_heap_ft(1, abs(b), add=(b < 0))
            T = Tb if T is None else T.compose_ft(Tb)
        return T

    def next_fa(self, fa):
        result = None
        for a, b in self.S:
            T = self._move_ft(a, b)
            valid = self._valid_fa(a, b)
            src = fa if valid is None else (fa & valid)
            moved = src @ T
            result = moved if result is None else (result | moved)
        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    def prev_fa(self, fa):
        result = None
        for a, b in self.S:
            T = self._move_ft(a, b)
            valid = self._valid_fa(a, b)
            dom = T.restrict_image(fa).domain()
            if valid is not None:
                dom = dom & valid
            result = dom if result is None else (result | dom)
        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result
