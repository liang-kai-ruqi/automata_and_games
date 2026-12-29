"""
auto_games.kotzig：Kotzig's nim（模块化 nim）及其 partizan 版本。

Kotzig's nim 在 n 格的圆环棋盘上进行：一枚棋子（token）沿顺时针移动，每步移动
s ∈ S 格（S 为移动集，s_max = max S），且目标格必须是空格 o；移动后棋子原所在格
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

    CELLS = ["x", "o"]
    """格子的取值：x 障碍、o 空格（障碍优先，障碍越多局面越简单）。"""

    def __init__(self, S=(1, 2), terminal_sg=0, name=None, universe="legal",
                 long_only=True):
        self.S = sorted(set(S))
        """移动集（正整数，升序）。"""
        self.s_max = max(self.S)
        self.universe = universe
        """论域："legal" 为全部合法局面，"quasi_reachable" 为弱可达局面。"""
        self.long_only = long_only
        """LONG_ONLY：仅对充分长的局面（len > s_max）做归约与终态标记。"""

        super().__init__(charas=["M", "x", "o"], terminal_sg=terminal_sg,
                         name=(name if name is not None else f"Kotzig{S}"))

    def is_in_universe(self, word):
        """论域：默认合法局面；弱可达论域下排除含长空段的不可达局面。"""
        if self.universe == "quasi_reachable":
            return self.is_quasi_reachable(word)
        return self.is_legal_word(word)

    def is_legal_word(self, word):
        """合法局面：棋子 M/L/R 在词首，其余为 o/x。

        用字符串扫描，避免每次调用都重建位置 FA（这是旧版快、新版慢的主要原因）。
        """
        tags = getattr(self, 'tags', ['M'])
        if not word or word[0] not in tags:
            return False
        return all(c == "o" or c == "x" for c in word[1:])

    # ==================== 描述 ====================

    def describe(self):
        rule = "normal" if self.terminal_sg == 0 else f"misere(terminal={self.terminal_sg})"
        return f"Kotzig's nim S={self.S} ({rule}): charas={self.charas}"

    # ==================== 游戏规则 ====================

    def get_positions_fa(self):
        """合法局面：棋子 M 在词首，其余为任意 o/x 序列。"""
        token = nfa.words_acceptor("M", charas=list(self.charas))
        cells = nfa.words_acceptor(["o", "x"], charas=list(self.charas)) @ "*"
        return token @ cells

    def get_initials_fa(self):
        """初始局面：空棋盘 M e^{n-1}（棋子后全为空格）。"""
        token = nfa.words_acceptor("M", charas=list(self.charas))
        empties = nfa.words_acceptor("o", charas=list(self.charas)) @ "*"
        return token @ empties

    def next_fa(self, fa):
        """后继：M u e v ↦ M v x u（|u|=s-1, s∈S）。"""
        token = nfa.words_acceptor("M", charas=list(self.charas))
        result = None
        for s in self.S:
            for u in all_words(self.CELLS, s - 1):
                body = fa.left_quot(["M" + u + "o"])
                moved = token @ body @ nfa.words_acceptor("x" + u, charas=list(self.charas))
                result = moved if result is None else (result | moved)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return self._restrict(result)

    def prev_fa(self, fa):
        """前驱：M v x u ↤ M u e v（|u|=s-1, s∈S）。"""
        token = nfa.words_acceptor("M", charas=list(self.charas))
        result = None
        for s in self.S:
            for u in all_words(self.CELLS, s - 1):
                body = fa.right_quot(["x" + u]).left_quot(["M"])
                moved = token @ nfa.words_acceptor(u + "o", charas=list(self.charas)) @ body
                result = moved if result is None else (result | moved)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return self._restrict(result)

    # ==================== 标准化 ====================

    def standardize(self, word):
        """局面已是规范形式（棋子在词首），无需进一步标准化。"""
        return word

    def seed_prefixes(self):
        """合法局面以棋子 M 开头。"""
        return ["M"]

    def extension_charas(self):
        """BFS 只扩展格子字符，避免产生 "MM" 之类的非法分支。"""
        return list(self.CELLS)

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
            if n >= s and body[s - 1] == "o":
                yield "M" + body[s:] + "x" + body[:s - 1]

    def get_prev_words(self, word):
        """word = "M" + body；给出所有前驱（next 的逆）。"""
        body = word[1:]
        n = len(body)
        for s in self.S:
            if n >= s and body[n - s] == "x":
                u = body[n - s + 1:]
                v = body[:n - s]
                yield "M" + u + "o" + v

    # ==================== SG 值 / 结局 ====================

    def calcul_sg(self, word):
        next_sg = {self.get_sg(nw) for nw in self.get_next_words(word)}
        if not next_sg:
            return self.terminal_sg
        return mex(next_sg)

    # ==================== 弱可达（quasi-reachable）====================

    def get_quasi_reachable_fa(self):
        """弱可达局面：M e* (x e^{<s_max})*。

        即任意 x 之后的连续 o 段长度都 < s_max。这是"可达局面"的一个正则超集，
        常被用作可达性搜索的论域。
        """
        tags = getattr(self, 'tags', ['M'])
        token = nfa.words_acceptor(tags, charas=list(self.charas))
        e_star = nfa.words_acceptor("o", charas=list(self.charas)) @ "*"
        # x e^{s} 对 s = 0..s_max-1（x 后跟 0..s_max-1 个 e）
        blocks = [nfa.words_acceptor("x" + "o" * s, charas=list(self.charas))
                  for s in range(self.s_max)]
        block = blocks[0]
        for b in blocks[1:]:
            block = block | b
        return token @ e_star @ (block @ "*")

    def is_quasi_reachable(self, word):
        """判断局面是否弱可达（字符串扫描版）。

        弱可达：每个 x 之后的连续 o 段长度都 < s_max（词首的 o 段不受限）。
        """
        tags = getattr(self, 'tags', ['M'])
        if word[:1] not in tags:
            return False
        run = 0
        seen_x = False
        for c in word[1:]:
            if c == "o":
                run += 1
                if seen_x and run >= self.s_max:
                    return False
            else:  # x
                seen_x = True
                run = 0
        return True

    def _restrict(self, fa):
        """弱可达论域下，把 FA 限制在弱可达局面上（非弱可达局面视为无行动）。"""
        if self.universe == "quasi_reachable":
            return fa & self.get_quasi_reachable_fa()
        return fa

    def _move_sets(self):
        """返回所有玩家的移动集列表（无偏 [S]，有偏 [S_L, S_R]）。"""
        ms = getattr(self, 'move_sets', None)
        if ms is not None:
            return list(ms.values())
        return [self.S]

    def standardize_suffix(self, suffix):
        """后缀标准化（新版本，递归可达 + 截断）：
        (2) 截断 s_max 个连续障碍之后的部分（该屏障永久无法越过）；
        (1) 把"前向不可达"的空位改为障碍（其所有可能的前驱位置都被障碍占满）。
        反复应用直到不动点。
        """
        if not suffix:
            return suffix
        s_max = self.s_max
        all_moves = set()
        for ms in self._move_sets():
            all_moves.update(ms)
        changed = True
        while changed:
            changed = False
            # (2) 截断：找到 s_max 个连续 x，其后全部截掉
            barrier = "x" * s_max
            idx = suffix.find(barrier)
            if idx >= 0:
                new_suffix = suffix[:idx + s_max]
                if new_suffix != suffix:
                    suffix = new_suffix
                    changed = True
            # (1) 前向不可达空位 -> 障碍
            chars = list(suffix)
            n = len(chars)
            reachable = [False] * (n + 1)
            reachable[0] = True
            for i in range(1, n + 1):
                if chars[i - 1] != "o":
                    continue
                for s in all_moves:
                    if i - s >= 0 and reachable[i - s]:
                        reachable[i] = True
                        break
            new_chars = list(chars)
            for i in range(n):
                if chars[i] == "o" and not reachable[i + 1]:
                    new_chars[i] = "x"
                    changed = True
            suffix = "".join(new_chars)
        return suffix

    def is_long_word(self, word):
        """是否"充分长"局面（LONG_ONLY 开关：为 True 时长度 <= s_max 的局面保持孤立）。"""
        if not self.long_only:
            return True
        return len(word) > self.s_max

    def reduce_only_to_final(self):
        """LONG_ONLY 开启时，归约只允许归约到终态（跳过孤立的短局面）。"""
        return self.long_only

    def get_long_fa(self):
        """充分长的局面（len > s_max，即 token + 至少 s_max 个格）。"""
        tags = getattr(self, 'tags', ['M'])
        token = nfa.words_acceptor(tags, charas=list(self.charas))
        cells = nfa.words_acceptor(self.CELLS, charas=list(self.charas))
        tail = cells @ "*"
        for _ in range(self.s_max):
            tail = cells @ tail
        return token @ tail

    def get_terminals_fa(self):
        """终局（无合法行动）的 FA；弱可达论域下限制在弱可达局面。"""
        if self.universe == "quasi_reachable":
            qr = self.get_quasi_reachable_fa()
            term = qr - self.prev_fa(qr)
        else:
            term = super().get_terminals_fa()
        if self.long_only:
            term = term & self.get_long_fa()
        return term

    # ==================== 枚举 ====================

    @staticmethod
    def enum_games(s_max=4, min_size=2, terminal_sg=0):
        """枚举 S_max <= s_max 的非平凡移动集（|S| >= min_size）。"""
        for size in range(min_size, s_max + 1):
            for S in combinations(range(1, s_max + 1), size):
                yield list(S), kotzig_nim(list(S), terminal_sg)


class partizan_kotzig_nim(kotzig_nim):
    """有偏 Kotzig's nim（移动集 S_L : S_R，标签 L/R，行动后翻转）。"""

    def __init__(self, S_L=(1, 3), S_R=(1, 2), terminal_sg=0, name=None,
                 universe="legal", long_only=True):
        self.tags = ["L", "R"]
        self.next_tag = {"L": "R", "R": "L"}
        self.move_sets = {"L": sorted(set(S_L)), "R": sorted(set(S_R))}
        self.s_max = max(self.move_sets["L"] + self.move_sets["R"])
        self.universe = universe
        """论域：默认全部合法局面。"""
        self.long_only = long_only
        """LONG_ONLY 开关。"""

        super(kotzig_nim, self).__init__(charas=["L", "R", "x", "o"],
                                         terminal_sg=terminal_sg,
                                         name=(name if name is not None
                                               else f"Kotzig{{{S_L}:{S_R}}}"))

    def describe(self):
        rule = "normal" if self.terminal_sg == 0 else f"misere(terminal={self.terminal_sg})"
        return (f"partizan Kotzig's nim S_L={self.move_sets['L']} "
                f"S_R={self.move_sets['R']} ({rule})")

    # ==================== 游戏规则 ====================

    def get_positions_fa(self):
        """合法局面：标签 L/R 在词首，其余为任意 o/x 序列。"""
        labels = nfa.words_acceptor(["L", "R"], charas=list(self.charas))
        cells = nfa.words_acceptor(["o", "x"], charas=list(self.charas)) @ "*"
        return labels @ cells

    def get_initials_fa(self):
        """初始局面：空棋盘、Left 先手，即 L e^{n-1}。"""
        token = nfa.words_acceptor("L", charas=list(self.charas))
        empties = nfa.words_acceptor("o", charas=list(self.charas)) @ "*"
        return token @ empties

    def next_fa(self, fa):
        """后继：θ u e v ↦ θ' v x u（θ 行动、标签翻转为 θ'）。"""
        result = None
        for tag in self.tags:
            next_tag = self.next_tag[tag]
            for s in self.move_sets[tag]:
                for u in all_words(self.CELLS, s - 1):
                    body = fa.left_quot([tag + u + "o"])
                    moved = (nfa.words_acceptor(next_tag, charas=list(self.charas))
                             @ body
                             @ nfa.words_acceptor("x" + u, charas=list(self.charas)))
                    result = moved if result is None else (result | moved)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return self._restrict(result)

    def prev_fa(self, fa):
        """前驱：θ v x u ↤ θ' u e v（θ' 行动到 θ，θ'=next_tag[θ]）。"""
        result = None
        for tag in self.tags:
            prev_tag = self.next_tag[tag]
            for s in self.move_sets[prev_tag]:
                for u in all_words(self.CELLS, s - 1):
                    body = fa.right_quot(["x" + u]).left_quot([tag])
                    moved = (nfa.words_acceptor(prev_tag, charas=list(self.charas))
                             @ nfa.words_acceptor(u + "o", charas=list(self.charas))
                             @ body)
                    result = moved if result is None else (result | moved)

        if result is None:
            result = nfa.words_acceptor([], charas=list(self.charas))
        return self._restrict(result)

    def seed_prefixes(self):
        return ["L", "R"]

    # ==================== 词层面的行动与逆 ====================

    def get_next_words(self, word):
        tag = word[0]
        body = word[1:]
        next_tag = self.next_tag[tag]
        for s in self.move_sets[tag]:
            if len(body) >= s and body[s - 1] == "o":
                yield next_tag + body[s:] + "x" + body[:s - 1]

    def get_prev_words(self, word):
        tag = word[0]
        body = word[1:]
        prev_tag = self.next_tag[tag]
        for s in self.move_sets[prev_tag]:
            if len(body) >= s and body[len(body) - s] == "x":
                u = body[len(body) - s + 1:]
                v = body[:len(body) - s]
                yield prev_tag + u + "o" + v
