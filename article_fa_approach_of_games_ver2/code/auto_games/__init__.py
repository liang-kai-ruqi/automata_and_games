"""
auto_games：FA 可表组合学游戏的框架。

一个组合学游戏若能满足以下两个条件，就称为"FA 可表"（finite-automaton-representable）：
    1. 全部合法局面构成一个正则语言（由 get_positions_fa 给出）；
    2. 行动（next）映射保持正则性：把一个正则语言（局面的集合）映到它的
       全部后继局面，结果仍是正则语言（由 next_fa 给出）。

论文 game_dfa 给出了原理，rewriting_games.py 中的 rewriting_game 类是
"重写游戏"这一特殊类型的具体实现。

本模块给出基类 auto_game，它只提供框架；具体游戏继承该类，重写其中的
游戏规则（抽象方法）与可选的标准化方法，并可添加额外函数。

运算符约定（与 FA、FT、WFA、WFT 一致）：
    +   不交并         *   笛卡尔积
    |   并             &   交
    @   拼接           -   差、补
    ~   逆/交换        <=  被包含
"""
from collections import deque

from ACG import *
import FA
from FA import *


# ==================== 全局设置 ====================

OUTCOME = True
"""计算结局（OC，只区分 P/N，即 SG 值只取 0/1）而不是完整 SG 值。

与 rewriting_games.py 一致：为 True 时按结局模式，为 False 时按完整 SG 值模式。
"""

TEST_LEN = 8
"""默认的测试后缀最大长度。"""

MAX_STATE_NUM = 1000
"""默认的自动机状态数上限。"""

MAX_RECORDED_SG = 5000000
"""默认的 SG 值记录数上限。"""


def mex(values):
    """结局模式下返回 0/1（是否含有 0），SG 模式下返回最小未出现的自然数。"""
    if OUTCOME:
        return 1 if 0 in values else 0
    m = 0
    while m in values:
        m += 1
    return m


def sg_str(sg):
    """SG 值（或结局）的显示字符串。"""
    if OUTCOME:
        return "P" if sg == 0 else "N"
    return str(sg)


class auto_game:
    """FA 可表组合学游戏的基类。

    属性：
        name        游戏名（str）。
        charas      字符表（list），覆盖合法局面全部可能出现的字符。
        terminal_sg 终局的 SG 值；0 为 normal rule，否则为 misere rule。
        recorded_sg 计算 SG 值/结局时的记录（缓存）。

    子类需要重写的"游戏规则"（抽象方法）：
        get_positions_fa  给出全部合法局面的 FA。
        next_fa           给出一个 FA 中全部局面的后继局面的 FA。
        prev_fa           给出能行动到某个 FA 中局面的全部前驱局面的 FA。
        calcul_sg         计算一个（标准化后的）局面的 SG 值/结局。
        enum_games        枚举该子类在特定范围内的全部游戏（静态方法）。

    关于"论域"（universe of discourse）：
        计算 SG 值/结局时，论域外的局面一律返回 -1 以将其排除。默认论域就是
        全部合法局面（is_in_universe 默认等价于 is_legal_word）；子类可覆盖
        is_in_universe，以把论域改为"可达局面""弱可达局面"等更严格的集合。

    关于"可达性"（从初始局面出发可达）：
        子类可覆盖 get_initials_fa 给出初始局面的 FA；在此之上，框架提供
        get_reachable（递归计算，带缓存：-1 论域外 / 0 不可达 / 1 可达），
        以及 get_reachable_fa / verify_reachable_fa 用于搜索与证明"可达局面"
        的自动机。子类需实现 get_prev_words 以支持该递归计算。

    子类可选重写的"标准化"方法（默认都是平凡情形）：
        standardize              局面的标准化（结果可以不是 str）。
        standardize_prefix       前缀的标准化（必须保持 str）。
        standardize_suffix       后缀的标准化（必须保持 str）。
        is_standard_word         判断一个局面是否为合法标准局面。
    """

    def __init__(self, charas=None, terminal_sg=0, name=None):
        self.name = name if name is not None else type(self).__name__
        """游戏名。"""

        self.charas = list(charas) if charas is not None else []
        """字符表。"""

        self.terminal_sg = terminal_sg
        """终局的 SG 值：0 为 normal rule，否则为 misere rule。"""

        self.recorded_sg = {}
        """SG 值/结局的记录（缓存）。"""

        self.recorded_outcome_length = {}
        """四类 minimax 长度值的缓存，键为 (标准化局面, winner, loser)。"""

        self.recorded_outcome = {}
        """normal play P/N 的独立缓存：0=P，1=N。"""

        self.recorded_reachable = {}
        """可达性的记录（缓存）：标准化局面 -> -1(论域外)/0(不可达)/1(可达)。"""

    # ==================== 描述 ====================

    def describe(self):
        """给出游戏的文字描述。"""
        text = f"{self.name}: "
        text += f"terminal_sg={self.terminal_sg}, "
        text += f"charas={sorted_items(self.charas)}"
        return text

    def __str__(self):
        return self.describe()

    # ==================== 游戏规则（抽象，由子类重写）====================

    def get_positions_fa(self):
        """给出全部合法局面的 FA（游戏规则的一部分）。"""
        raise NotImplementedError

    def next_fa(self, fa):
        """输入一个 FA，给出其中全部局面按游戏规则行动后的全部后继局面的 FA。"""
        raise NotImplementedError

    def prev_fa(self, fa):
        """输入一个 FA，给出能行动到其中某个局面的全部前驱局面的 FA。

        next_fa 是行动映射的正向（后继），prev_fa 是其反向（前驱）。
        验证递归条件时需要前驱，故也要求子类实现；若子类的行动映射可逆，
        可用 next_fa 的逆实现。
        """
        raise NotImplementedError

    def calcul_sg(self, word):
        """计算一个（标准化后的）局面的 SG 值/结局。

        word 是 get_sg 标准化后的局面。子类在此处按游戏规则递归计算：
        枚举 word 的全部后继，取其后继 SG 值集合的 mex（用本模块的 mex）。
        没有任何后继时返回 self.terminal_sg。
        """
        raise NotImplementedError

    def get_prev_words(self, word):
        """枚举一个（标准化后的）局面的全部前驱（未排序）。

        prev 是 next 的逆：u' 是 u 的前驱当且仅当 u ∈ next(u')。
        用于可达性的递归计算（calcul_reachable）。仅当子类把初始局面设为
        合法局面的真子集时才需要实现；默认初始局面即全部合法局面，可达性
        退化为合法性，此方法不会被调用。
        """
        raise NotImplementedError

    @staticmethod
    def enum_games(*args, **kwargs):
        """枚举当前子类在特定范围内的全部游戏。"""
        raise NotImplementedError

    # ==================== 合法局面与枚举 ====================

    def is_legal_word(self, word):
        """判断 word 是否为合法局面（直接用 FA 判断）。"""
        return bool(self.get_positions_fa()(word))

    def is_in_universe(self, word):
        """判断 word 是否属于论域（universe of discourse）。

        计算 SG 值/结局/可达性时，论域外的局面一律返回 -1 以排除。
        默认论域即全部合法局面；子类可覆盖为"可达局面""弱可达局面"等更严格
        的集合，从而把计算限制在更小的范围内。
        """
        return self.is_legal_word(word)

    def is_extendable_prefix(self, word):
        """判断前缀 word 是否应继续扩展（BFS 探索时的剪枝条件）。

        默认：论域前缀封闭时，前缀在论域内即可继续扩展。对合法语言非前缀封闭
        的游戏（如 octal，前缀 "L"/"xo" 本身非法但其扩展合法），子类覆盖此方法
        以允许这些前缀继续扩展。
        """
        return self.is_in_universe(word)

    def enum_words(self, max_size):
        """枚举词长不超过 max_size 的全部合法局面（直接用 FA 枚举）。"""
        yield from self.get_positions_fa().enum_words(length=range(max_size + 1))

    # ==================== 初始局面 ====================

    def get_initials_fa(self):
        """给出全部初始局面的 FA。

        默认为全部合法局面（即每个合法局面都是初始局面，此时"可达性"退化为
        "合法性"）；有特定初始局面的子类（如 Kotzig's nim 的空棋盘）覆盖此方法。
        """
        return self.get_positions_fa()

    def is_initial_word(self, word):
        """判断 word 是否为初始局面（直接用 FA 判断）。"""
        return bool(self.get_initials_fa()(word))

    def enum_initials(self, max_size):
        """枚举词长不超过 max_size 的全部初始局面。"""
        yield from self.get_initials_fa().enum_words(length=range(max_size + 1))

    # ==================== 标准化 ====================

    def standardize(self, word):
        """把局面标准化（合并显然等价的局面）。

        默认为平凡情形：直接给出原局面。局面默认为 str 格式，但标准化后的
        局面不一定是 str（有时会为便于计算而改成 int 等）。
        """
        return word

    def is_standard_word(self, word):
        """判断 word 是否为合法标准局面。

        标准局面不一定依旧构成正则语言，判断方式由具体实例给出；
        原类中默认所有合法局面都是标准局面。
        """
        return self.is_legal_word(word)

    def enum_standard_words(self, max_size):
        """枚举词长不超过 max_size 的全部合法标准局面。"""
        seen = set()
        for word in self.enum_words(max_size):
            std = self.standardize(word)
            if std not in seen:
                seen.add(std)
                yield std

    # ==================== 前缀与后缀 ====================

    def _prefix_fa(self):
        """合法局面语言的全部前缀构成的 FA（所有活状态都作为终止状态）。"""
        fa = self.get_positions_fa().copy()
        fa.final_states = set(fa.reachable_states())
        return fa

    def _suffix_fa(self):
        """合法局面语言的全部后缀构成的 FA（所有活状态都作为初始状态）。"""
        fa = self.get_positions_fa().copy()
        fa.init_states = set(fa.reachable_states())
        return fa

    def enum_prefixes(self, max_size):
        """枚举词长不超过 max_size 的合法局面的全部前缀。"""
        yield from self._prefix_fa().enum_words(length=range(max_size + 1))

    def enum_suffixes(self, max_size):
        """枚举词长不超过 max_size 的合法局面的全部后缀。"""
        yield from self._suffix_fa().enum_words(length=range(max_size + 1))

    def standardize_prefix(self, prefix):
        """把前缀标准化（等价类合并），必须保持 str 格式。默认为平凡情形。"""
        return prefix

    def seed_prefixes(self):
        """get_sg_fa 的 BFS 初始前缀（从空串出发一步可达的字符）。

        默认为全部单字符；若某些字符不可能作为合法局面的开头，子类可
        覆盖此方法以跳过它们，避免探索死分支。
        """
        return list(self.charas)

    def extension_charas(self):
        """BFS 扩展前缀时使用的字符表（默认为全部字符）。

        若某些字符只出现在词首（如 Kotzig's nim 的棋子 M/L/R），子类可
        覆盖此方法以跳过它们，避免探索 "MM" 之类的非法分支。
        """
        return self.charas

    def is_long_word(self, word):
        """判断局面是否为"充分长"（参与归约与终态标记）。

        旧版 LONG_ONLY：不够长的局面保持孤立（不归约、不标终态）。默认全部为
        充分长；子类可覆盖。
        """
        return True

    def reduce_only_to_final(self):
        """归约是否只允许归约到终态（旧版 LONG_ONLY 行为）。

        默认 False（可归约到任意状态）；子类在 LONG_ONLY 开启时覆盖为 True。
        """
        return False

    def standardize_suffix(self, suffix):
        """把后缀标准化（等价类合并），必须保持 str 格式。默认为平凡情形。"""
        return suffix

    def enum_standard_prefixes(self, max_size):
        """枚举词长不超过 max_size 的合法局面的全部标准前缀。"""
        seen = set()
        for prefix in self.enum_prefixes(max_size):
            std = self.standardize_prefix(prefix)
            if std not in seen:
                seen.add(std)
                yield std

    def enum_standard_suffixes(self, max_size):
        """枚举词长不超过 max_size 的合法局面的全部标准后缀。"""
        seen = set()
        for suffix in self.enum_suffixes(max_size):
            std = self.standardize_suffix(suffix)
            if std not in seen:
                seen.add(std)
                yield std

    # ==================== SG 值 / 结局 ====================

    def get_sg(self, word):
        """计算局面的 SG 值/结局。论域外的局面返回 -1。

        默认为：先判断是否属于论域，再标准化，然后查记录；没有记录则计算后
        加入记录。不做 rewriting_game 中的异或拆分。
        """
        if not self.is_in_universe(word):
            return -1
        std = self.standardize(word)
        sg = self.recorded_sg.get(std)
        if sg is None:
            sg = self.calcul_sg(std)
            self.recorded_sg[std] = sg
        return sg

    # ==================== 四类胜负优化长度 ====================

    def get_normal_outcome(self, word):
        """Normal-play outcome: 0 for P, 1 for N, -1 outside the universe.

        This recursion does not use the global OUTCOME shortcut (for some
        multiheap games, e.g. octal, that shortcut XORs 0/1 outcome bits
        instead of full SG values and is not a correct P/N test).
        """
        if not self.is_in_universe(word):
            return -1
        std = self.standardize(word)
        if std in self.recorded_outcome:
            return self.recorded_outcome[std]
        opts = [self.standardize(nw) for nw in self.get_next_words(std)]
        if not opts:
            result = 0  # normal play: the player unable to move loses
        else:
            result = 1 if any(self.get_normal_outcome(nw) == 0 for nw in opts) else 0
        self.recorded_outcome[std] = result
        return result

    def get_outcome_length(self, word, winner="min", loser="max"):
        """Compute the length of a play under one of four optimality rules.

        At an N-position the winner must choose a move to a P-position and
        may minimize or maximize the remaining length.  At a P-position the
        loser may minimize or maximize over all (necessarily N) options.
        ``winner`` and ``loser`` are each either ``"min"`` or ``"max"``.

        The value is 0 at terminal positions and includes the current move
        at every nonterminal position.  For normal play (terminal positions
        are P) all four values have parity: odd for N, even for P.
        This function is defined on the generic acyclic game interface
        (``standardize`` + ``get_next_words`` + ``get_sg``).

        The four standard specialisations are:
          * (winner=min, loser=max): Smith's remoteness;
          * (winner=max, loser=min): the suspense number;
          * (min, min): both players minimize;
          * (max, max): both players maximize.
        """
        if winner not in ("min", "max") or loser not in ("min", "max"):
            raise ValueError("winner and loser must be 'min' or 'max'")
        if not self.is_in_universe(word):
            return -1
        std = self.standardize(word)
        key = (std, winner, loser)
        cached = self.recorded_outcome_length.get(key)
        if cached is not None:
            return cached
        # Standardize options before recursion and caching.
        options = []
        for nw in self.get_next_words(std):
            options.append(self.standardize(nw))
        if not options:
            value = 0
        else:
            losing = (self.get_normal_outcome(std) == 0)
            if losing:
                candidates = options
                prefer = loser
            else:
                # The mover is winning; only moves to P-positions are
                # winner-optimal in this definition.
                candidates = [nw for nw in options
                              if self.get_normal_outcome(nw) == 0]
                if not candidates:
                    # Should not happen for a consistent outcome function;
                    # keep a defensive error rather than inventing a move.
                    raise RuntimeError(
                        "N-position without a move to a P-position: %r" % (std,)
                    )
                prefer = winner
            vals = [self.get_outcome_length(nw, winner, loser)
                    for nw in candidates]
            value = 1 + (min(vals) if prefer == "min" else max(vals))
        self.recorded_outcome_length[key] = value
        return value

    def get_remoteness(self, word):
        """Smith's remoteness: winner minimizes, loser maximizes."""
        return self.get_outcome_length(word, "min", "max")

    def get_suspense(self, word):
        """Suspense number: winner maximizes, loser minimizes."""
        return self.get_outcome_length(word, "max", "min")

    def get_minmin_length(self, word):
        """Length when both winner and loser minimize."""
        return self.get_outcome_length(word, "min", "min")

    def get_maxmax_length(self, word):
        """Length when both winner and loser maximize."""
        return self.get_outcome_length(word, "max", "max")

    # ==================== 同余与划分 ====================

    def prefix_cong(self, prefix1, prefix2, suffixes):
        """根据后缀集测试两个前缀是否同余。

        对任意后缀 w：u ~ v <=> G(uw) = G(vw)，其中 G 为 SG 值/结局。
        两边同时为非法局面（G 都为 -1）不破坏同余，但只有一边非法则破坏同余。
        """
        for suffix in suffixes:
            if self.get_sg(prefix1 + suffix) != self.get_sg(prefix2 + suffix):
                return False
        return True

    def get_sg_fa(self, test_suffixes=None, test_len=None,
                  max_state_num=MAX_STATE_NUM, max_recorded_sg=MAX_RECORDED_SG,
                  print_progress=False):
        """给定一系列标准后缀，根据同余对前缀进行划分，得到游戏可能的结局/SG 值 FA。

        返回一个 dfa 列表：第 g 个 dfa 接受 SG 值（结局）为 g 的全部合法局面。
        状态数或记录数溢出时返回 None。
        """
        if test_suffixes is None:
            if test_len is None:
                test_len = TEST_LEN
            test_suffixes = list(self.enum_standard_suffixes(test_len))

        states = [""]
        spec_state_num = 1        # 初始空串状态不参与归约（其出边不完整）
        rep_of = {"": ""}          # 每个（已处理）原始前缀 -> 它在 dfa 中的代表状态
        std_of = {"": self.standardize_prefix("")}
        # 每个代表状态 -> 它的标准前缀（用于"显然等价"的快速归约）
        trans_map = {}
        final_states_list = []

        def add_final(sg, state):
            if sg < 0:
                return  # 论域外（get_sg 返回 -1），不作为任何 SG 值的终态
            while len(final_states_list) <= sg:
                final_states_list.append(set())
            final_states_list[sg].add(state)

        # 空前缀
        if self.is_legal_word(""):
            add_final(self.get_sg(""), "")

        queue = deque(self.seed_prefixes())

        while queue:
            now_state = queue.popleft()
            prev_state = rep_of[now_state[:-1]]
            chara = now_state[-1]

            # 快速归约：标准前缀相同（显然等价）
            reduced = False
            std_now = self.standardize_prefix(now_state)
            if self.is_long_word(now_state):
                for old_state in states[spec_state_num:]:
                    if std_of[old_state] == std_now:
                        rep_of[now_state] = old_state
                        trans_map[(prev_state, chara)] = {old_state}
                        reduced = True
                        if print_progress:
                            print(f"    equivalent trans: {prev_state}·{chara}->{old_state}")
                        break

            # 尝试归约到已有状态
            if not reduced and self.is_long_word(now_state):
                for old_state in states[spec_state_num:]:
                    if (self.reduce_only_to_final()
                            and not any(old_state in fl for fl in final_states_list)):
                        continue
                    if self.is_legal_word(now_state) != self.is_legal_word(old_state):
                        continue
                    if self.prefix_cong(old_state, now_state, test_suffixes):
                        rep_of[now_state] = old_state
                        trans_map[(prev_state, chara)] = {old_state}
                        reduced = True
                        if print_progress:
                            print(f"    reductive trans: {prev_state}·{chara}->{old_state}")
                        break

            if reduced:
                continue

            # 新状态
            rep_of[now_state] = now_state
            states.append(now_state)
            std_of[now_state] = std_now
            if self.is_legal_word(now_state) and self.is_long_word(now_state):
                sg = self.get_sg(now_state)
                add_final(sg, now_state)
                if print_progress:
                    print(f"    new {sg_str(sg)}-state: {now_state}")
            trans_map[(prev_state, chara)] = {now_state}

            if len(states) > max_state_num:
                return None
            if len(self.recorded_sg) > max_recorded_sg:
                return None

            # 只扩展仍可扩展为合法局面的前缀（逐个字符检查，剪掉死分支）
            for c in self.extension_charas():
                if self.is_extendable_prefix(now_state + c):
                    queue.append(now_state + c)

        # 由划分构造 dfa 列表
        max_sg = len(final_states_list) - 1
        dfa_list = []
        for sg in range(max_sg + 1):
            dfa_list.append(dfa(trans_map=trans_map, charas=list(self.charas),
                                states=states, init_states={""},
                                final_states=final_states_list[sg],
                                name=f"U_{sg}({self.name})",
                                max_state_num=FA.MAX_STATE_NUM))
        return dfa_list

    # ==================== 验证递归条件 ====================

    def get_movables_fa(self):
        """可动局面（至少有一个合法行动）的 FA。"""
        return self.prev_fa(self.get_positions_fa())

    def get_terminals_fa(self):
        """终局（没有任何合法行动）的 FA。"""
        return self.get_positions_fa() - self.get_movables_fa()

    def verify_fa(self, sg_fa_list, print_progress=True):
        """根据游戏规则验证得到的结局/SG 值 FA 是否满足递归条件。

        全部条件满足则说明该 FA 成功求解了游戏，返回 True，否则返回 False。

        条件（设 max_sg 为最大 SG 值，T 为终局局面）：
            (i)   终局局面的 SG 值总是 terminal_sg：T <= U_{terminal_sg}；
            (ii)  任一局面行动后都不可能保持原本的 SG 值：
                  U_g & next(U_g) = 空（结局模式下只检验 g=0）；
            (iii) 任一局面行动后都能到达所有更小的 SG 值：
                  U_g <= prev(U_g') 对任意 0 <= g' < g <= max_sg
                  （终局没有行动，故 terminal_sg>0 时对 g==terminal_sg 用 U_g - T）。
        """
        try:
            terms_fa = self.get_terminals_fa()
            next_fa_list = [self.next_fa(U) for U in sg_fa_list]
            prev_fa_list = [self.prev_fa(U) for U in sg_fa_list]
        except OverflowError:
            return False

        max_sg = len(sg_fa_list) - 1

        def cond(text, ok):
            if print_progress:
                print(f"  {text}: {('True' if ok else 'False')}")
            return ok

        # 条件 (i)
        if self.terminal_sg > max_sg:
            return cond(f"terminal_sg={self.terminal_sg} 超出范围 0..{max_sg}", False)
        if not cond(f"T <= U_{self.terminal_sg}",
                    terms_fa <= sg_fa_list[self.terminal_sg]):
            return False

        # 条件 (ii)
        for sg in (range(1) if OUTCOME else range(max_sg + 1)):
            if not cond(f"U_{sg} & next(U_{sg}) = empty",
                        (sg_fa_list[sg] & next_fa_list[sg]).is_empty()):
                return False

        # 条件 (iii)
        for sg in range(1, max_sg + 1):
            for smaller_sg in range(sg):
                source = sg_fa_list[sg]
                text = f"U_{sg}"
                if 0 < self.terminal_sg == sg:
                    source = source - terms_fa
                    text = f"U_{sg} - T"
                if not cond(f"{text} <= prev(U_{smaller_sg})",
                            source <= prev_fa_list[smaller_sg]):
                    return False

        return True

    # ==================== 可达性 ====================

    def get_reachable(self, word):
        """判断局面是否从初始局面可达。

        返回值：-1 表示论域外（非法），0 表示论域内但不可达，1 表示可达。
        与 get_sg 类似：先判断论域，再判断是否初始，然后标准化、查缓存；没有
        记录则递归计算后加入缓存。初始判定用原始词（FA 层），避免标准化后
        类型改变（如元组）导致 FA 判定失效。
        """
        if not self.is_in_universe(word):
            return -1
        std = self.standardize(word)
        if self.is_initial_word(word):
            self.recorded_reachable[std] = 1
            return 1
        r = self.recorded_reachable.get(std)
        if r is None:
            r = self.calcul_reachable(std)
            self.recorded_reachable[std] = r
        return r

    def calcul_reachable(self, word):
        """递归计算（标准化后的）局面是否从初始局面可达。

        初始判定已在 get_reachable 中用原始词完成；此处只需检查是否存在可达
        的前驱：局面可达当且仅当存在一个可达的前驱。由于游戏无环（前驱链的
        测度严格递减），递归必然终止。子类需实现 get_prev_words（next 的逆）。
        """
        for pred in self.get_prev_words(word):
            if self.get_reachable(pred) == 1:
                return 1
        return 0

    def reachable_cong(self, prefix1, prefix2, suffixes):
        """根据后缀集测试两个前缀是否"可达性同余"。

        对任意后缀 w：u ~ v <=> R(uw) = R(vw)，其中 R 为可达性（-1/0/1）。
        两边同时为论域外（-1）不破坏同余，但只有一边论域外则破坏同余。
        """
        for suffix in suffixes:
            if self.get_reachable(prefix1 + suffix) != self.get_reachable(prefix2 + suffix):
                return False
        return True

    def get_reachable_fa(self, test_suffixes=None, test_len=None,
                         max_state_num=MAX_STATE_NUM, max_recorded=MAX_RECORDED_SG,
                         print_progress=False):
        """给定标准后缀，按可达性同余划分前缀，搜索"全部可达局面"的 DFA。

        算法与 get_sg_fa 完全类似：BFS 枚举前缀，快速归约（标准前缀相同）与
        同余归约（可达性同余），把可达性为 1 的前缀记为终止状态。
        返回接受全部可达局面的 dfa；状态数或记录数溢出时返回 None。
        """
        if test_suffixes is None:
            if test_len is None:
                test_len = TEST_LEN
            test_suffixes = list(self.enum_standard_suffixes(test_len))

        states = [""]
        spec_state_num = 1        # 初始空串状态不参与归约（其出边不完整）
        rep_of = {"": ""}          # 每个（已处理）原始前缀 -> 它在 dfa 中的代表状态
        std_of = {"": self.standardize_prefix("")}
        # 每个代表状态 -> 它的标准前缀（用于"显然等价"的快速归约）
        trans_map = {}
        final_states = set()

        # 空前缀
        if self.get_reachable("") == 1:
            final_states.add("")

        queue = deque(self.seed_prefixes())

        while queue:
            now_state = queue.popleft()
            prev_state = rep_of[now_state[:-1]]
            chara = now_state[-1]

            # 快速归约：标准前缀相同（显然等价）
            reduced = False
            std_now = self.standardize_prefix(now_state)
            for old_state in states[spec_state_num:]:
                if std_of[old_state] == std_now:
                    rep_of[now_state] = old_state
                    trans_map[(prev_state, chara)] = {old_state}
                    reduced = True
                    if print_progress:
                        print(f"    equivalent trans: {prev_state}·{chara}->{old_state}")
                    break

            # 尝试归约到已有状态
            if not reduced:
                for old_state in states[spec_state_num:]:
                    if self.is_in_universe(now_state) != self.is_in_universe(old_state):
                        continue
                    if self.reachable_cong(old_state, now_state, test_suffixes):
                        rep_of[now_state] = old_state
                        trans_map[(prev_state, chara)] = {old_state}
                        reduced = True
                        if print_progress:
                            print(f"    reductive trans: {prev_state}·{chara}->{old_state}")
                        break

            if reduced:
                continue

            # 新状态
            rep_of[now_state] = now_state
            states.append(now_state)
            std_of[now_state] = std_now
            if self.get_reachable(now_state) == 1:
                final_states.add(now_state)
                if print_progress:
                    print(f"    new reachable-state: {now_state}")
            trans_map[(prev_state, chara)] = {now_state}

            if len(states) > max_state_num:
                return None
            if len(self.recorded_reachable) > max_recorded:
                return None

            for c in self.extension_charas():
                queue.append(now_state + c)

        return dfa(trans_map=trans_map, charas=list(self.charas),
                   states=states, init_states={""},
                   final_states=final_states,
                   name=f"Reach({self.name})",
                   max_state_num=FA.MAX_STATE_NUM)

    def verify_reachable_fa(self, reach_fa, print_progress=True):
        """验证得到的"可达局面"自动机是否满足递归条件。

        可达集合 R 是映射 X ↦ I ∪ next(X) 的最小不动点（I 为初始局面集合）。
        在无环游戏中它由以下三条条件唯一刻画：
            (i)   I <= R：初始局面一定可达；
            (ii)  next(R) <= R：R 对 next 封闭（可达局面的后继仍可达）；
            (iii) R - I <= next(R)：每个非初始的可达局面都有可达的前驱。
        """
        try:
            init_fa = self.get_initials_fa()
            next_reach = self.next_fa(reach_fa)
        except OverflowError:
            return False

        def cond(text, ok):
            if print_progress:
                print(f"  {text}: {('True' if ok else 'False')}")
            return ok

        # 条件 (i)
        if not cond("I <= R", init_fa <= reach_fa):
            return False

        # 条件 (ii)
        if not cond("next(R) <= R", next_reach <= reach_fa):
            return False

        # 条件 (iii)
        if not cond("R - I <= next(R)", (reach_fa - init_fa) <= next_reach):
            return False

        return True


from auto_games.octal_games import octal_game, partizan_octal_game  # noqa: E402
from auto_games.kotzig import kotzig_nim, partizan_kotzig_nim  # noqa: E402
from auto_games.heap_game import heap_game  # noqa: E402
from auto_games.quaternary import quaternary_game  # noqa: E402
from auto_games.subtraction2d import subtraction2d_game  # noqa: E402
from auto_games.pass_octal_games import pass_octal_game  # noqa: E402
