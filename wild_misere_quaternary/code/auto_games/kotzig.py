"""
auto_games.kotzig：Kotzig's nim（模块化 nim）及其 partizan 版本。

Kotzig's nim 在 n 格的圆环棋盘上进行：一枚棋子（token）沿顺时针移动，每步移动
s ∈ S 格（S 为移动集，s_max = max S），且目标格必须是空格 e；移动后棋子原所在格
变成障碍 x，随后把整个环旋转，使棋子始终位于词首。

局面用词表示：棋子（token）+ 若干格（e 表示空格、x 表示障碍）。例如 "M" 是 1 格
空棋盘（终局），"Me" 是 2 格空棋盘，"Mex" 表示棋子后依次是空格、障碍。

移动规则（棋子越过的格子数为 s-1）：设局面为 M c1 c2 ... c_{n-1}，其中 c_s = e
为目标格，则
    M c1 ... c_{s-1} e c_{s+1} ... c_{n-1}  ↦  M c_{s+1} ... c_{n-1} x c1 ... c_{s-1}.
即棋子越过 s-1 个格、落在第 s 格，原位置变 x，越过的格子与原 x 一起旋转到词尾。

初始局面是空棋盘 M e^{n-1}（全部空格、无任何障碍）。从空棋盘出发可达的局面正是
我们需要搜索与证明的"可达局面"论域。

partizan 版本给棋子加标签 L/R，双方各有移动集 S_L / S_R，行动后标签翻转。
"""
from itertools import combinations

from FA import *

from auto_games import OUTCOME, auto_game, mex, sg_str


# ==================== 工具函数 ====================

def all_words(alphabet, length):
    """枚举 alphabet 上长度为 length 的全部词。"""
    if length == 0:
        yield ""
        return
    for ch in alphabet:
        for rest in all_words(alphabet, length - 1):
            yield ch + rest


class kotzig_nim(auto_game):
    """无偏 Kotzig's nim（移动集 S）。"""

    CELLS = ["e", "x"]
    """格子的取值：e 空格、x 障碍。"""

    def __init__(self, S=(1, 2), terminal_sg=0, name=None, universe="legal"):
        self.S = sorted(set(S))
        """移动集（正整数，升序）。"""
        self.s_max = max(self.S)
        self.universe = universe
        """论域："legal" 为全部合法局面，"quasi_reachable" 为弱可达局面。"""

        super().__init__(charas=["M", "e", "x"], terminal_sg=terminal_sg,
                         name=(name if name is not None else f"Kotzig{S}"))

    def is_in_universe(self, word):
        """论域：默认合法局面；可改为弱可达局面（排除含长空段的不可达局面）。"""
        if self.universe == "quasi_reachable":
            return self.is_quasi_reachable(word)
        return self.is_legal_word(word)

    # ==================== 描述 ====================

    def describe(self):
        rule = "normal" if self.terminal_sg == 0 else f"misère(terminal={self.terminal_sg})"
        return f"Kotzig's nim S={self.S} ({rule}): charas={self.charas}"

    # ==================== 游戏规则 ====================

    def get_positions_fa(self):
        """合法局面：棋子 M 在词首，其余为任意 e/x 序列。"""
        token = nfa.words_acceptor("M", charas=list(self.charas))
        cells = nfa.words_acceptor(["e", "x"], charas=list(self.charas)) @ "*"
        return token @ cells

    def get_initials_fa(self):
        """初始局面：空棋盘 M e^{n-1}（棋子后全为空格）。"""
        token = nfa.words_acceptor("M", charas=list(self.charas))
        empties = nfa.words_acceptor("e", charas=list(self.charas)) @ "*"
        return token @ empties

    def next_fa(self, fa):
        """后继：M u e v ↦ M v x u（|u|=s-1, s∈S）。"""
        token = nfa.words_acceptor("M", charas=list(self.charas))
        result = None
        for s in self.S:
            for u in all_words(self.CELLS, s - 1):
                body = fa.left_quot(["M" + u + "e"])
                moved = token @ body @ nfa.words_acceptor("x" + u, charas=list(self.charas))
                result = moved if result is None else (result | moved)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    def prev_fa(self, fa):
        """前驱：M v x u ↤ M u e v（|u|=s-1, s∈S）。"""
        token = nfa.words_acceptor("M", charas=list(self.charas))
        result = None
        for s in self.S:
            for u in all_words(self.CELLS, s - 1):
                body = fa.right_quot(["x" + u]).left_quot(["M"])
                moved = token @ nfa.words_acceptor(u + "e", charas=list(self.charas)) @ body
                result = moved if result is None else (result | moved)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    # ==================== 标准化 ====================

    def standardize(self, word):
        """局面已是规范形式（棋子在词首），无需进一步标准化。"""
        return word

    def seed_prefixes(self):
        """合法局面以棋子 M 开头。"""
        return ["M"]

    def enum_standard_suffixes(self, max_size):
        """测试后缀为 {e,x}*（棋子只出现在词首，后缀只补格子）。"""
        yield ""
        for length in range(1, max_size + 1):
            for w in all_words(self.CELLS, length):
                yield w

    # ==================== 词层面的行动与逆 ====================

    def get_next_words(self, word):
        """word = "M" + body；给出所有后继（作为词）。"""
        body = word[1:]
        n = len(body)
        for s in self.S:
            if n >= s and body[s - 1] == "e":
                yield "M" + body[s:] + "x" + body[:s - 1]

    def get_prev_words(self, word):
        """word = "M" + body；给出所有前驱（next 的逆）。"""
        body = word[1:]
        n = len(body)
        for s in self.S:
            if n >= s and body[n - s] == "x":
                u = body[n - s + 1:]
                v = body[:n - s]
                yield "M" + u + "e" + v

    # ==================== SG 值 / 结局 ====================

    def calcul_sg(self, word):
        next_sg = {self.get_sg(nw) for nw in self.get_next_words(word)}
        if not next_sg:
            return self.terminal_sg
        return mex(next_sg)

    # ==================== 弱可达（quasi-reachable）====================

    def get_quasi_reachable_fa(self):
        """弱可达局面：M e* (x e^{<s_max})*。

        即任意 x 之后的连续 e 段长度都 < s_max。这是"可达局面"的一个正则超集，
        常被用作可达性搜索的论域。
        """
        token = nfa.words_acceptor("M", charas=list(self.charas))
        e_star = nfa.words_acceptor("e", charas=list(self.charas)) @ "*"
        # x e^{s-1} 对 1 <= s <= s_max，即 x 后跟 0..s_max-1 个 e
        blocks = [nfa.words_acceptor("x" + "e" * (s - 1), charas=list(self.charas))
                  for s in self.S]
        block = blocks[0]
        for b in blocks[1:]:
            block = block | b
        return token @ e_star @ (block @ "*")

    def is_quasi_reachable(self, word):
        """判断局面是否弱可达（字符串扫描版）。"""
        if word[:1] != "M":
            return False
        run = 0
        for c in word[1:]:
            if c == "e":
                run += 1
                if run >= self.s_max:
                    return False
            else:  # x
                run = 0
        return True

    # ==================== 枚举 ====================

    @staticmethod
    def enum_games(s_max=4, min_size=2, terminal_sg=0):
        """枚举 S_max <= s_max 的非平凡移动集（|S| >= min_size）。"""
        for size in range(min_size, s_max + 1):
            for S in combinations(range(1, s_max + 1), size):
                yield list(S), kotzig_nim(list(S), terminal_sg)


class partizan_kotzig_nim(kotzig_nim):
    """有偏 Kotzig's nim（移动集 S_L : S_R，标签 L/R，行动后翻转）。"""

    def __init__(self, S_L=(1, 3), S_R=(1, 2), terminal_sg=0, name=None):
        self.tags = ["L", "R"]
        self.next_tag = {"L": "R", "R": "L"}
        self.move_sets = {"L": sorted(set(S_L)), "R": sorted(set(S_R))}
        self.s_max = max(self.move_sets["L"] + self.move_sets["R"])
        self.universe = "legal"
        """论域：默认全部合法局面。"""

        super(kotzig_nim, self).__init__(charas=["L", "R", "e", "x"],
                                         terminal_sg=terminal_sg,
                                         name=(name if name is not None
                                               else f"Kotzig{{{S_L}:{S_R}}}"))

    def describe(self):
        rule = "normal" if self.terminal_sg == 0 else f"misère(terminal={self.terminal_sg})"
        return (f"partizan Kotzig's nim S_L={self.move_sets['L']} "
                f"S_R={self.move_sets['R']} ({rule})")

    # ==================== 游戏规则 ====================

    def get_positions_fa(self):
        """合法局面：标签 L/R 在词首，其余为任意 e/x 序列。"""
        labels = nfa.words_acceptor(["L", "R"], charas=list(self.charas))
        cells = nfa.words_acceptor(["e", "x"], charas=list(self.charas)) @ "*"
        return labels @ cells

    def get_initials_fa(self):
        """初始局面：空棋盘、Left 先手，即 L e^{n-1}。"""
        token = nfa.words_acceptor("L", charas=list(self.charas))
        empties = nfa.words_acceptor("e", charas=list(self.charas)) @ "*"
        return token @ empties

    def next_fa(self, fa):
        """后继：θ u e v ↦ θ' v x u（θ 行动、标签翻转为 θ'）。"""
        result = None
        for tag in self.tags:
            next_tag = self.next_tag[tag]
            for s in self.move_sets[tag]:
                for u in all_words(self.CELLS, s - 1):
                    body = fa.left_quot([tag + u + "e"])
                    moved = (nfa.words_acceptor(next_tag, charas=list(self.charas))
                             @ body
                             @ nfa.words_acceptor("x" + u, charas=list(self.charas)))
                    result = moved if result is None else (result | moved)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    def prev_fa(self, fa):
        """前驱：θ v x u ↤ θ' u e v（θ' 行动到 θ，θ'=next_tag[θ]）。"""
        result = None
        for tag in self.tags:
            prev_tag = self.next_tag[tag]
            for s in self.move_sets[prev_tag]:
                for u in all_words(self.CELLS, s - 1):
                    body = fa.right_quot(["x" + u]).left_quot([tag])
                    moved = (nfa.words_acceptor(prev_tag, charas=list(self.charas))
                             @ nfa.words_acceptor(u + "e", charas=list(self.charas))
                             @ body)
                    result = moved if result is None else (result | moved)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return result

    def seed_prefixes(self):
        return ["L", "R"]

    # ==================== 词层面的行动与逆 ====================

    def get_next_words(self, word):
        tag = word[0]
        body = word[1:]
        next_tag = self.next_tag[tag]
        for s in self.move_sets[tag]:
            if len(body) >= s and body[s - 1] == "e":
                yield next_tag + body[s:] + "x" + body[:s - 1]

    def get_prev_words(self, word):
        tag = word[0]
        body = word[1:]
        prev_tag = self.next_tag[tag]
        for s in self.move_sets[prev_tag]:
            if len(body) >= s and body[len(body) - s] == "x":
                u = body[len(body) - s + 1:]
                v = body[:len(body) - s]
                yield prev_tag + u + "e" + v
