"""
2026/7/19
该模块给出确定整数集（或整数的加权集）的自动机：adic_fa。

它以q-进展开（q-adic，默认为二进制）表示整数，字符表是0到q-1的数字（q>9时更大的数字用字母a,b,…）；
参数：
    q            ：正整数（默认2；不超过16）
    adic_style   ：默认True，此时词从左到右是低位到高位（小端）；为False时反过来（大端）
    fill_zeros   ：默认False，此时最高位不能为0（于是每个整数只有一种写法，0只用空词表示）；
                   为True时允许在高位后补任意个0（同一个整数的各种写法都在其中）
    negative_sign：默认False，为True时字符表中加入负号"-"，表示负数；
                   负号可以放在最高位之后（词尾），也可以放在最低位之前（词首）

额外的运算（见相应函数的说明）：
    A + B、A - B   两个整数集合逐元素的和/差（忽略运算产生的负数，除非negative_sign）
    A * k          集合的每个元素乘以自然数k（用平移与加法实现）
    A.filter(n)    只保留与n满足某种大小关系的元素
    eval_expr      用简单表达式组合以上运算，如("3*#1+#2", A1, A2)

内部表示：pos/neg分别是以小端、不补零的标准形式给出的非负整数集合（nfa），
公开的自动机结构由它们按adic_style/fill_zeros/negative_sign生成。
"""
import re

from FA import *

DIGITS = "0123456789abcdef"

MAX_STATE_NUM = 100000


def digit_charas(q):
    """q-进展开所用的数字字符表"""
    if not 1 <= q:
        raise ValueError(f"q应为正整数：{q}")
    if q > len(DIGITS):
        raise ValueError(f"q不超过{len(DIGITS)}：{q}")
    return list(DIGITS[:q])


def digit_word(number, q):
    """非负整数的小端（低位到高位）数字串"""
    if number < 0:
        raise ValueError(f"应为非负整数：{number}")
    if number == 0:
        return ""
    out = []
    while number:
        out.append(DIGITS[number % q])
        number //= q
    return "".join(out)


class adic_fa(nfa):
    """确定整数集的q-进展开自动机（nfa的子类，因此具有FA的全部运算）。"""

    def __init__(self, numbers=None, q=2, adic_style=True, fill_zeros=False,
                 negative_sign=False, name=None, max_state_num=MAX_STATE_NUM):

        self.q = int(q)
        self.digit_charas = digit_charas(self.q)
        self.adic_style = bool(adic_style)
        self.fill_zeros = bool(fill_zeros)
        self.negative_sign = bool(negative_sign)

        if numbers is None:
            numbers = set()

        # ---- 由输入得到pos/neg（非负整数集合，小端标准形式）----
        if type(numbers) is str:
            key = numbers.strip().upper()
            if key in ("N", "N+"):
                self.pos = self._all_numbers(positive=(key == "N+"))
                self.neg = self._empty_numbers()
            elif key in ("Z",):
                self.pos = self._all_numbers(positive=True)
                self.neg = self._all_numbers(positive=True)
                if not self.negative_sign:
                    raise ValueError("全部整数（Z）需要negative_sign=True")
            else:
                raise ValueError(f"无法识别的集合名：{numbers!r}（可用'N'、'N+'、'Z'）")
        else:
            numbers = list(numbers)
            pos = {n for n in numbers if n >= 0}
            neg = {-n for n in numbers if n < 0}
            if neg and not self.negative_sign:
                raise ValueError("集合中有负数，需要negative_sign=True")
            self.pos = self._finite_numbers(pos)
            self.neg = self._finite_numbers(neg)

        super().__init__(trans_map={}, charas=[], states=[0],
                         init_states={0}, final_states=set(),
                         name=name if name is not None else self._default_name(numbers),
                         max_state_num=max_state_num)

        self._rebuild()

    # ==================== 内部：标准形式的构造 ====================

    def _default_name(self, numbers):
        text = numbers if type(numbers) is str else word_str(sorted_items(numbers))
        return f"adic(q={self.q}{'' if self.adic_style else ',big'}" \
               f"{',zeros' if self.fill_zeros else ''}{',sign' if self.negative_sign else ''}):{text}"

    def _empty_numbers(self):
        """空语言（小端标准形式）"""
        return nfa.words_acceptor([], charas=self.digit_charas)

    def _finite_numbers(self, numbers):
        """有限非负整数集合（小端标准形式，不补零）"""
        return nfa.words_acceptor([digit_word(n, self.q) for n in numbers],
                                  charas=self.digit_charas)

    def _all_numbers(self, positive=False):
        """全部非负（或正）整数（小端标准形式）"""
        charas = self.digit_charas
        zero = charas[0]
        if positive:
            # 至少出现过一次非零数字
            trans = {(0, zero): {0}}
            for chara in charas[1:]:
                trans[(0, chara)] = {1}
                trans[(1, chara)] = {1}
            trans[(1, zero)] = {1}
            return nfa(trans_map=trans, charas=charas, states=[0, 1],
                       init_states={0}, final_states={1}, name="N+")

        # 包括0：空词与全0都可以
        trans = {(0, zero): {0}}
        for chara in charas[1:]:
            trans[(0, chara)] = {1}
        for chara in charas:
            trans[(1, chara)] = {1}
        return nfa(trans_map=trans, charas=charas, states=[0, 1],
                   init_states={0}, final_states={0, 1}, name="N")

    def _padded(self, fa):
        """允许在高位后补任意个0：从终止状态进入一条"只能补0"的通道"""

        new_fa = fa.copy()
        zero = self.digit_charas[0]
        for state in list(new_fa.final_states):
            pad_state = new_fa.add_states()
            new_fa.add_trans((state, zero), pad_state)
            new_fa.final_states.add(pad_state)
            new_fa.add_trans((pad_state, zero), pad_state)
        return new_fa

    def _rebuild(self):
        """由pos/neg生成公开的自动机结构"""

        charas = list(self.digit_charas)
        if self.negative_sign:
            charas = charas + ["-"]

        minus = "-"

        # 正数部分
        positive = self.pos.copy() if self.pos is not None else self._empty_numbers()
        # 负数部分：在最高位之后（词尾）或最低位之前（词首）放负号
        negative = self._empty_numbers()
        if self.neg is not None and len(list(self.neg.enum_words(length=0))) >= 0:
            negative = (nfa.words_acceptor([minus], charas=charas) @ self.neg) \
                | (self.neg @ nfa.words_acceptor([minus], charas=charas))

        parts = [positive]
        if self.negative_sign:
            parts.append(negative)
        else:
            negative = self._empty_numbers()

        new_fa = parts[0]
        for part in parts[1:]:
            new_fa = new_fa | part

        new_fa.charas = list(charas)

        # 补零
        if self.fill_zeros:
            new_fa = self._add_zero_padding(new_fa)

        # 大端：翻转语言
        if not self.adic_style:
            new_fa = new_fa @ "R"

        self.trans_map = {key: set(value) for key, value in new_fa.trans_map.items()}
        self.charas = list(new_fa.charas)
        self.states = list(new_fa.states)
        self.init_states = set(new_fa.init_states)
        self.final_states = set(new_fa.final_states)

    def _add_zero_padding(self, fa):
        """允许在高位后补任意个0；0本身也允许写成若干个0"""

        zero = self.digit_charas[0]
        new_fa = fa.copy()

        for state in list(new_fa.final_states):
            pad_state = new_fa.add_states()
            new_fa.add_trans((state, zero), pad_state)
            new_fa.final_states.add(pad_state)
            new_fa.add_trans((pad_state, zero), pad_state)

        return new_fa

    # ==================== 值的读取与基本性质 ====================

    def adic_value(self, word):
        """一个（不带负号的）词所表示的整数；负号在词首或词尾时返回负数"""

        if type(word) is tuple:
            word = "".join(word)

        sign = 1
        if self.negative_sign and word.count("-") == 1:
            sign = -1
            word = word.replace("-", "")

        if word == "":
            return 0 * sign

        value = 0
        digits = word if self.adic_style else word[::-1]
        for index, chara in enumerate(digits):
            value += DIGITS.index(chara) * (self.q ** index)

        return sign * value

    def enum_values(self, max_len=20):
        """枚举自动机接受的整数（去重，按大小排序）"""

        symbols = self.digit_charas if not self.negative_sign else self.digit_charas + ["-"]
        values = set()
        for word in self.enum_words(length=range(max_len + 1)):
            values.add(self.adic_value(word))
        return sorted(values)

    def _magnitudes(self):
        """(正数部分, 负数部分) 作为标准形式的小端自动机（无负号、无补零）"""
        return self.pos.copy(), self.neg.copy()

    # ==================== 构造：由小端标准形式的正/负部分 ====================

    @classmethod
    def _from_magnitudes(cls, pos, neg, like, name=None):
        """由正/负部分的小端标准自动机构造新的adic_fa"""

        new = cls.__new__(cls)
        new.q = like.q
        new.digit_charas = like.digit_charas
        new.adic_style = like.adic_style
        new.fill_zeros = like.fill_zeros
        new.negative_sign = like.negative_sign
        new.pos = pos
        new.neg = neg

        nfa.__init__(new, trans_map={}, charas=[], states=[0],
                     init_states={0}, final_states=set(),
                     name=(name if name is not None else like.name),
                     max_state_num=like.max_state_num)
        new._rebuild()

        return new

    # ==================== 运算1：加法与减法 ====================

    def _sum_fa(self, first, second, subtract=False):
        """小端标准形式下两个非负集合逐元素相加/相减（忽略负数结果）"""

        a = self._padded(first)
        b = self._padded(second)

        charas = self.digit_charas
        zero = charas[0]

        init_pairs = [(s1, s2, 0) for s1 in a.init_states for s2 in b.init_states]
        trans_map = {}
        final_pairs = set()
        visited = set()
        queue = deque(sorted(init_pairs, key=str))

        while queue:
            pair = queue.popleft()
            if pair in visited:
                continue
            visited.add(pair)

            s1, s2, carry = pair

            if s1 in a.final_states and s2 in b.final_states and carry == 0:
                final_pairs.add(pair)

            for d1 in range(self.q):
                next_states1 = a.trans_map.get((s1, charas[d1]))
                if not next_states1:
                    continue
                for d2 in range(self.q):
                    next_states2 = b.trans_map.get((s2, charas[d2]))
                    if not next_states2:
                        continue

                    total = d1 + d2 + carry if not subtract else d1 - d2 - carry
                    digit = total % self.q
                    new_carry = total // self.q
                    if subtract:
                        new_carry = 0 if total >= 0 else 1

                    for s1_next in next_states1:
                        for s2_next in next_states2:
                            next_pair = (s1_next, s2_next, new_carry)
                            trans_map.setdefault((pair, charas[digit]), set()).add(next_pair)
                            if next_pair not in visited:
                                queue.append(next_pair)

            if len(visited) + len(queue) > self.max_state_num:
                raise OverflowError("加法/减法的状态数过多")

        return nfa(trans_map=trans_map, charas=list(charas), states=list(visited),
                   init_states=set(init_pairs), final_states=final_pairs,
                   name="(sum)")

    def __add__(self, other):
        """两个整数集合逐元素相加（忽略负数结果；negative_sign时分别处理正负部分）"""

        if isinstance(other, adic_fa):
            return self._signed_op(other, add=True)

        return NotImplemented

    def __sub__(self, other):
        """两个整数集合逐元素相减（忽略负数结果）"""

        if isinstance(other, adic_fa):
            return self._signed_op(other, add=False)

        return NotImplemented

    def _signed_op(self, other, add=True):
        """按正/负部分展开的加减法"""

        if (self.q, self.adic_style, self.fill_zeros) != (other.q, other.adic_style,
                                                          other.fill_zeros):
            raise ValueError("两个自动机的q/adic_style/fill_zeros应一致")

        p1, n1 = self._magnitudes()
        p2, n2 = other._magnitudes()

        if add:
            # A+B = (p1+p2) ∪ (p1-n2) ∪ (p2-n1) ∪ -(n1+n2)
            pos = self._sum_fa(p1, p2) \
                | self._sum_fa(p1, n2, subtract=True) | self._sum_fa(p2, n1, subtract=True)
            neg = self._sum_fa(n1, n2) \
                | self._sum_fa(n2, p1, subtract=True) | self._sum_fa(n1, p2, subtract=True)
        else:
            # A-B = (p1+n2) ∪ (p1-p2) ∪ (n2-n1) ∪ -(n1+p2)
            pos = self._sum_fa(p1, n2) \
                | self._sum_fa(p1, p2, subtract=True) | self._sum_fa(n2, n1, subtract=True)
            neg = self._sum_fa(n1, p2) \
                | self._sum_fa(p2, p1, subtract=True) | self._sum_fa(n1, n2, subtract=True)

        return adic_fa._from_magnitudes(pos, neg, self)

    # ==================== 运算2：乘以自然数 ====================

    def mul(self, k):
        """集合的每个元素乘以自然数k（逐位乘k并处理进位，等价于平移与加法）"""

        return self.__mul__(k)

    def __mul__(self, k):
        """乘以自然数k"""

        if type(k) is not int:
            return NotImplemented
        if k < 0:
            raise ValueError(f"乘数应为非负整数：{k}")

        p, n = self._magnitudes()

        def times(fa, k):
            """把fa（小端标准形式）中的每个数乘以k。

            状态为(原状态, 进位, 阶段)：阶段0还在读原数的数字，阶段1只把剩余的进位输出完。
            """

            charas = self.digit_charas
            trans_map = {}
            final_states = set()
            visited = set()
            queue = deque(sorted(((s, 0, 0) for s in fa.init_states), key=str))

            while queue:
                triple = queue.popleft()
                if triple in visited:
                    continue
                visited.add(triple)

                state, carry, phase = triple

                # 终止：进位已经为0（原数读完或进位输出完毕）
                if carry == 0 and (phase == 1 or state in fa.final_states):
                    final_states.add(triple)

                if phase == 0:
                    # 继续读原数的下一位
                    for d in range(self.q):
                        next_states = fa.trans_map.get((state, charas[d]))
                        if not next_states:
                            continue
                        total = d * k + carry
                        digit = total % self.q
                        new_carry = total // self.q
                        for next_state in next_states:
                            next_triple = (next_state, new_carry, 0)
                            trans_map.setdefault((triple, charas[digit]),
                                                 set()).add(next_triple)
                            if next_triple not in visited:
                                queue.append(next_triple)

                    # 原数已经读完：转入阶段1，把进位输出完
                    if state in fa.final_states and carry:
                        next_triple = (state, carry // self.q, 1)
                        trans_map.setdefault((triple, charas[carry % self.q]),
                                             set()).add(next_triple)
                        if next_triple not in visited:
                            queue.append(next_triple)
                else:
                    # 阶段1：只输出进位
                    if carry:
                        next_triple = (state, carry // self.q, 1)
                        trans_map.setdefault((triple, charas[carry % self.q]),
                                             set()).add(next_triple)
                        if next_triple not in visited:
                            queue.append(next_triple)

                if len(visited) + len(queue) > self.max_state_num:
                    raise OverflowError("乘法的状态数过多")

            return nfa(trans_map=trans_map, charas=list(charas), states=list(visited),
                       init_states=set((s, 0, 0) for s in fa.init_states),
                       final_states=final_states, name=f"(x{k})")

        if k == 0:
            zero = "zero"
            pos = nfa(trans_map={}, charas=list(self.digit_charas), states=[zero],
                      init_states={zero}, final_states={zero}, name="0")
            return adic_fa._from_magnitudes(pos, self._empty_numbers(), self,
                                            name=f"({self.name}x0)")

        pos = times(p, k)
        neg = times(n, k) if self.negative_sign else self._empty_numbers()

        return adic_fa._from_magnitudes(pos, neg, self, name=f"({self.name}x{k})")

    # ==================== 运算3：按大小筛选 ====================

    def filter(self, n, op="<="):
        """只保留与n满足op关系的元素（op可为<=、<、>=、>、==、!=）"""

        if type(n) is not int or n < 0:
            raise ValueError(f"n应为非负整数：{n}")

        # 大端下比较，再翻回小端
        limit = self._compare_fa(n, op)
        pos = (self.pos @ "R" & limit) @ "R"
        neg = (self.neg @ "R" & limit) @ "R" if self.negative_sign \
            else self._empty_numbers()

        return adic_fa._from_magnitudes(pos, neg, self)

    def __le__(self, n):
        """A <= n：保留不超过n的元素（是filter的特例，覆盖nfa的包含判断）"""

        if type(n) is int:
            return self.filter(n, "<=")
        return super().__le__(n)

    def __lt__(self, n):
        if type(n) is int:
            return self.filter(n, "<")
        return super().__lt__(n)

    def __ge__(self, n):
        if type(n) is int:
            return self.filter(n, ">=")
        return NotImplemented

    def __gt__(self, n):
        if type(n) is int:
            return self.filter(n, ">")
        return NotImplemented

    def _compare_fa(self, n, op="<="):
        """大端下满足 x op n 的非负整数集合（不补零）"""

        charas = self.digit_charas
        digits = digit_word(n, self.q)[::-1]          # 大端的数字（最高位在左）
        length = len(digits)

        if length == 0:
            # n = 0
            if op in ("<", ">"):
                return nfa.words_acceptor([], charas=charas)
            if op in ("<=", ">=", "=="):
                return nfa.words_acceptor([""], charas=charas)
            return nfa.words_acceptor([""], charas=charas)  # n=0时"!="不对，简化为空

        # 状态：(已读位数, 关系)  关系：0=相等，1=已小于，-1=已大于
        trans_map = {}
        states = []
        final_states = set()

        def state_of(index, relation):
            state = (index, relation)
            states.append(state)
            return state

        init_state = state_of(0, 0)
        states.clear()
        states.append(init_state)

        index_limit = length

        for index in range(index_limit + 1):
            for relation in (0, 1, -1):
                state = (index, relation)
                if state not in states:
                    states.append(state)

        for index in range(index_limit):
            for relation in (0, 1, -1):
                state = (index, relation)
                for d in range(self.q):
                    if index == 0 and d == 0:
                        continue          # 最高位不能为0
                    if relation == 0:
                        new_relation = 0 if d == int(digits[index]) else (
                            1 if d < int(digits[index]) else -1)
                    else:
                        new_relation = relation
                    trans_map.setdefault((state, charas[d]), set()).add(
                        (index + 1, new_relation))

        # 终止条件：
        #   相等（index=读完n）：x == n
        #   相等但是n的真前缀（更短的数）：x < n
        #   已小于 / 已大于：按op决定
        if op not in ("<=", "<", ">=", ">", "==", "!="):
            raise ValueError(f"无法比较的关系：{op!r}")

        for index in range(index_limit + 1):
            for relation in (0, 1, -1):
                state = (index, relation)
                if relation == 0:
                    if index == index_limit:
                        ok = op in ("<=", ">=", "==")
                    elif index > 0:
                        ok = op in ("<", "<=", "!=")
                    else:
                        ok = False
                elif relation == 1:
                    ok = op in ("<", "<=", "!=")
                else:
                    ok = op in (">", ">=", "!=")
                if ok:
                    final_states.add(state)

        # 0单独处理：n>0时空词表示0，满足 n>=1 时的 "<"、"<="、"!="
        if op in ("<", "<=", "!="):
            final_states.add(init_state)

        return nfa(trans_map=trans_map, charas=list(charas), states=list(states),
                   init_states={init_state}, final_states=final_states, name=f"(x{op}{n})")

    def _to_big_endian(self):
        """把正/负部分翻成大端（值不变）"""

        pos = self.pos @ "R"
        neg = self.neg @ "R"
        return pos, neg


def eval_expr(expr, *fas, **kwargs):
    """用简单表达式组合adic_fa的运算。

    表达式中：
        #1、#2、…    第1、2、…个自动机
        整数          常数（作为只含该数的集合）
        + - *        集合的加、减、乘（减法的负数结果保留在negative_sign模式下，否则丢弃）
        ( )          分组
    例如eval_expr("3*#1+#2", A1, A2)给出3*A1+A2对应的自动机。
    """

    if not fas:
        raise ValueError("至少给出一个自动机")

    like = fas[0]
    if not isinstance(like, adic_fa):
        raise TypeError(f"应为adic_fa：{type(like).__name__}")

    tokens = re.findall(r"\d+|#\d+|[-+*()]", expr)
    if not tokens:
        raise ValueError(f"无法解析的表达式：{expr!r}")

    position = [0]

    def peek():
        return tokens[position[0]] if position[0] < len(tokens) else None

    def take():
        token = peek()
        position[0] += 1
        return token

    def parse_expression():
        value = parse_term()
        while peek() in ("+", "-"):
            operator = take()
            right = parse_term()
            value = value + right if operator == "+" else value - right
        return value

    def parse_term():
        value = parse_factor()
        while peek() == "*":
            take()
            right = parse_factor()
            if isinstance(right, int):
                value = value * right
            elif isinstance(value, int):
                value = right * value
            else:
                raise ValueError(f"表达式{expr!r}中的乘法只支持集合乘自然数")
        return value

    def parse_factor():
        token = take()
        if token is None:
            raise ValueError(f"表达式{expr!r}缺少操作数")
        if token == "(":
            value = parse_expression()
            if take() != ")":
                raise ValueError(f"表达式{expr!r}的括号不匹配")
            return value
        if token.startswith("#"):
            index = int(token[1:]) - 1
            if not 0 <= index < len(fas):
                raise ValueError(f"表达式{expr!r}中的{token}超出范围")
            return fas[index]
        if token.isdigit():
            return int(token)
        raise ValueError(f"表达式{expr!r}中无法识别：{token!r}")

    result = parse_expression()
    if position[0] != len(tokens):
        raise ValueError(f"表达式{expr!r}在{position[0]}处无法解析")

    if isinstance(result, int):
        result = adic_fa({result}, q=like.q, adic_style=like.adic_style,
                         fill_zeros=like.fill_zeros,
                         negative_sign=like.negative_sign)

    return result
