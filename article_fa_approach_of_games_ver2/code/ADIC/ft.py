"""
2026/7/19
adic_ft：实现整数运算的有限状态转换器（FT）。

固定另一个数之后，加法、减法、乘法与筛选都可以做成"读入一个整数的q-进展开、
写出结果整数的q-进展开"的转换器；把它与原来的adic_fa复合，就得到结果集合的FA：

    A = adic_fa({1, 2, 3}, q=2)
    A @ adic_ft.add(2)      # {3, 4, 5}
    A @ adic_ft.sub(1)      # {0, 1, 2}
    A @ adic_ft.mul(3)      # {3, 6, 9}
    A @ adic_ft.filter(2)   # {1, 2}

要点：
    加、减、乘的进位是"从低位到高位"传播的，所以这些转换器只适用于小端（adic_style=True）；
    进位要靠输入末尾的补零（fill_zeros=True）才能输出完，故默认fill_zeros=True，
    复合时会自动把输入的FA补零。
    筛选转换器是"条件恒等"：读入的词原样写出，但值不满足比较时没有路径。
"""
from FA import *
from FT import nft

from ADIC import DIGITS, adic_fa, digit_charas, digit_word


class adic_ft(nft):
    """实现整数运算的转换器（nft的子类，因此可以用FA/FT的全部运算）。"""

    def __init__(self, trans_map=None, q=2, adic_style=True, fill_zeros=True,
                 name=None, in_charas=None, out_charas=None, **kwargs):

        self.q = int(q)
        self.digit_charas = digit_charas(self.q)
        self.adic_style = bool(adic_style)
        self.fill_zeros = bool(fill_zeros)

        super().__init__(trans_map=trans_map,
                         in_charas=list(self.digit_charas),
                         out_charas=list(self.digit_charas),
                         states=kwargs.pop("states", None),
                         init_states=kwargs.pop("init_states", None),
                         final_outputs=kwargs.pop("final_outputs", None),
                         name=(name if name is not None else f"adic_ft(q={self.q})"),
                         **kwargs)

    # ==================== 构造：加法与减法 ====================

    @classmethod
    def add(cls, b, q=2, adic_style=True, fill_zeros=True, name=None):
        """x ↦ x + b 的转换器（b可为负，此时就是减法）。

        状态为(已处理b的位数, 进位)，进位取值-1、0、1；输入必须先补零（fill_zeros）。
        """

        if not adic_style:
            raise ValueError("加法/减法的进位从低位传向高位，只适用于小端（adic_style=True）")

        digits = digit_charas(q)
        sign = 1 if b >= 0 else -1
        b_digits = [int(ch) for ch in digit_word(abs(b), q)]   # 低位在前，b=0时为空
        length = len(b_digits)

        trans_map = {}
        states = []

        for i in range(length + 1):
            for carry in (-1, 0, 1):
                state = (i, carry)
                states.append(state)
                for d in range(q):
                    b_digit = b_digits[i] if i < length else 0
                    total = d + sign * b_digit + carry
                    digit = total % q
                    new_carry = (total - digit) // q
                    next_state = (i + 1 if i < length else i, new_carry)
                    trans_map.setdefault((state, digits[d]), set()).add(
                        (next_state, digits[digit]))

        init_states = {(0, 0)}
        final_outputs = {state: {""} for state in states
                         if state[0] == length and state[1] == 0}

        return cls(trans_map=trans_map, q=q, adic_style=adic_style,
                   fill_zeros=fill_zeros, name=name if name is not None
                   else f"(x+{b})" if b >= 0 else f"(x{b})",
                   states=states, init_states=init_states,
                   final_outputs=final_outputs)

    @classmethod
    def sub(cls, b, **kwargs):
        """x ↦ x - b 的转换器"""
        return cls.add(-b, **kwargs)

    # ==================== 构造：乘法 ====================

    @classmethod
    def mul(cls, k, q=2, adic_style=True, fill_zeros=True, name=None):
        """x ↦ k·x 的转换器（状态就是进位，取值0到k-1）"""

        if not adic_style:
            raise ValueError("乘法的进位从低位传向高位，只适用于小端（adic_style=True）")
        if k < 0:
            raise ValueError(f"乘数应为非负整数：{k}")

        digits = digit_charas(q)
        trans_map = {}
        states = []

        for carry in range(max(k, 1)):
            state = (carry,)
            states.append(state)
            for d in range(q):
                total = d * k + carry
                digit = total % q
                new_carry = total // q
                trans_map.setdefault((state, digits[d]), set()).add(
                    ((new_carry,), digits[digit]))

        return cls(trans_map=trans_map, q=q, adic_style=adic_style,
                   fill_zeros=fill_zeros,
                   name=name if name is not None else f"(x{k})",
                   states=states, init_states={(0,)},
                   final_outputs={(0,): {""}})

    # ==================== 构造：筛选 ====================

    @classmethod
    def filter(cls, n, op="<=", q=2, adic_style=True, fill_zeros=False, name=None):
        """条件恒等转换器：只保留满足 x op n 的词（原样写出）"""

        if type(n) is not int or n < 0:
            raise ValueError(f"n应为非负整数：{n}")

        helper = adic_fa(set(), q=q)
        fa = helper._compare_fa(n, op)          # 大端的比较语言
        if adic_style:
            fa = fa @ "R"                        # 转成小端

        trans_map = {}
        for (state, chara), next_states in fa.trans_map.items():
            for next_state in next_states:
                trans_map.setdefault((state, chara), set()).add((next_state, chara))

        return cls(trans_map=trans_map, q=q, adic_style=adic_style,
                   fill_zeros=fill_zeros,
                   name=name if name is not None else f"(x{op}{n})",
                   states=list(fa.states), init_states=set(fa.init_states),
                   final_outputs={state: {""} for state in fa.final_states})

    @classmethod
    def identity(cls, q=2, adic_style=True, fill_zeros=False, name=None):
        """恒等转换器（每个数字原样写出）"""

        digits = digit_charas(q)
        trans_map = {(0, chara): {(0, chara)} for chara in digits}

        return cls(trans_map=trans_map, q=q, adic_style=adic_style,
                   fill_zeros=fill_zeros,
                   name=name if name is not None else "adic_id",
                   states=[0], init_states={0}, final_outputs={0: {""}})

    # ==================== 与FA复合 ====================

    def apply(self, fa, name=None):
        """把adic_fa经本转换器复合，得到结果集合的FA（nfa）。

        会自动把输入的FA补零（因为进位要靠补零输出完）。
        """

        if not isinstance(fa, adic_fa):
            raise TypeError(f"应为adic_fa：{type(fa).__name__}")
        if fa.q != self.q:
            raise ValueError(f"q不一致：{fa.q}与{self.q}")
        if fa.adic_style != self.adic_style:
            raise ValueError("adic_style不一致：请先用相同的adic_style构造FA")

        pos, neg = fa._magnitudes()
        if self.fill_zeros:
            pos = fa._padded(pos)
            if fa.negative_sign:
                neg = fa._padded(neg)

        work = adic_fa._from_magnitudes(pos, neg, fa)

        return self.compose_fa(work, name=(name if name is not None
                                            else f"{fa.name}@{self.name}"))


# ==================== 便于直接使用的函数 ====================

def add_const(b, **kwargs):
    """给出实现 x ↦ x+b 的转换器"""
    return adic_ft.add(b, **kwargs)


def sub_const(b, **kwargs):
    """给出实现 x ↦ x-b 的转换器"""
    return adic_ft.sub(b, **kwargs)


def mul_const(k, **kwargs):
    """给出实现 x ↦ k·x 的转换器"""
    return adic_ft.mul(k, **kwargs)


def filter_const(n, op="<=", **kwargs):
    """给出实现"只保留 x op n"的条件恒等转换器"""
    return adic_ft.filter(n, op, **kwargs)


def apply_ft(fa, ft, name=None):
    """把FA经转换器复合（等价于fa @ ft）"""
    return ft.apply(fa, name=name)
