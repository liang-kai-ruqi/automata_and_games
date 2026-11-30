"""
2026/7/19
加权有限状态转换器（weighted finite-state transducer，WFT）。

表示（要求2）：
    状态表states（长度n）、输入字符表in_charas（长度m）、输出字符表out_charas（长度r）；
    转变是4阶张量trans_tensor（形状(n, n, m+1, r+1)）：
        T[i, j, a, b]是"从状态i读入in_charas[a]、写出out_charas[b]转到状态j"的权重；
        两条字符轴的最后一个下标都是ε（读入空词/写出空词）。
    初始与终止状态是1阶张量：init_tensor[i]、final_tensor[i]。
    词对(x, y)的权重为所有"从初始状态到终止状态、读入的字符去掉ε后为x、
    写出的字符去掉ε后为y"的路径权重之和。

dtype与q：与WFA相同（浮点数用(+,×)半环；无符号整数用(Z_q, +, ×)）。

运算：
    |   级数和（两个正则转换之和）
    &   Hadamard积（逐词对相乘）
    +   不交和（字符表不交化后求和）
    *   笛卡尔积（词对会变成四元组，未实现）
    @   拼接/复合：self @ other（先施加self再施加other）、与整数重复、
        与"*"/"+"求Kleene闭包（要求空词对的权重为0）、与"R"求反转
    -   逐词对取负（未实现差），~ 逆（交换输入与输出字符轴）
    reverse()  反转（输入词与输出词都反序）
    其余：support()（得到nft）、from_ft()、to_ft()、evaluate()、copy()、describe()

注意：加权转换器的复合要求拼接处（self的输出轴与other的输入轴）没有ε-转移；
一般情形涉及ε-对齐的"过滤"（两个转换的ε位置不必对齐），此处从略，遇到时抛出
NotImplementedError。无ε时
    T[(i1,i2), (j1,j2), a, b] = Σ_m T1[i1, j1, a, m] · T2[i2, j2, m, b]
是最直接的乘积构造，结果是精确的。
"""
import numpy as np

from FA import *
from FT import nft
from WFA import weight_ops, rename_state, word_type_of

MAX_STATE_NUM = 100000


def eps_of(word_type):
    """ε在给定词格式下的写法"""
    return "" if word_type is str else ()


def split_word(word, charas, word_type):
    """把词拆成字符（符号）组成的元组"""
    if word_type is tuple:
        return tuple(word)
    return segment_word(word, charas)


class wft(weight_ops):
    """加权有限状态转换器（转变是4阶张量）。

    结构：
        in_charas    ：输入字符表（list，不含ε）。
        out_charas   ：输出字符表（list，不含ε）。
        trans_tensor ：4阶张量，形状(n, n, len(in_charas)+1, len(out_charas)+1)。
        init_tensor  ：1阶张量，形状(n,)。
        final_tensor ：1阶张量，形状(n,)。
    """

    in_charas: list
    out_charas: list
    states: list
    trans_tensor: np.ndarray
    init_tensor: np.ndarray
    final_tensor: np.ndarray
    name: str

    def __init__(self, trans_map=None, in_charas: str | list = None,
                 out_charas: str | list = None, states: list = None, init=None,
                 final=None, dtype=float, q=None, name="T", trans_tensor=None,
                 init_tensor=None, final_tensor=None, max_state_num=MAX_STATE_NUM):

        self.init_weight_dtype(dtype, q)
        self.max_state_num = max_state_num

        trans_map = self.normalize_trans_map(trans_map)

        # ===== 字符表 =====
        if in_charas is None:
            in_charas = sorted_items({chara for state, chara, out in trans_map
                                      if len(chara) > 0})
        if out_charas is None:
            out_charas = sorted_items({out for state, chara, out in trans_map
                                       if len(out) > 0})
        self.in_charas = list(in_charas)
        self.out_charas = list(out_charas)
        self.in_chara_index = {chara: index for index, chara in enumerate(self.in_charas)}
        self.out_chara_index = {chara: index for index, chara in enumerate(self.out_charas)}

        self.in_word_type = word_type_of(self.in_charas)
        self.out_word_type = word_type_of(self.out_charas)
        self.empty_in = eps_of(self.in_word_type)
        self.empty_out = eps_of(self.out_word_type)

        # ===== 状态表 =====
        if states is None:
            if trans_tensor is not None:
                states = list(range(np.shape(trans_tensor)[0]))
            else:
                all_states = set()
                for (state, chara, out), targets in trans_map.items():
                    all_states.add(state)
                    all_states |= set(targets)
                for value in (init, final):
                    if type(value) is dict:
                        all_states |= set(value)
                    elif type(value) is set or type(value) is frozenset:
                        all_states |= set(value)
                states = sorted_items(all_states) if all_states else [0]
        self.states = list(states)
        self.state_index = {state: index for index, state in enumerate(self.states)}

        n = len(self.states)
        ma = len(self.in_charas) + 1
        mb = len(self.out_charas) + 1

        # ===== 转变张量 =====
        if trans_tensor is not None:
            tensor = np.array(trans_tensor)
            if tuple(np.shape(tensor)) != (n, n, ma, mb):
                raise ValueError(f"trans_tensor的形状应为{(n, n, ma, mb)}：{np.shape(tensor)}")
            self.trans_tensor = self._finish(tensor)
        else:
            tensor = self._zeros((n, n, ma, mb))
            for (state, chara, out), targets in trans_map.items():
                i = self.state_index[state]
                a = self.in_chara_slot(chara)
                b = self.out_chara_slot(out)
                for next_state, weight in targets.items():
                    tensor[i, self.state_index[next_state], a, b] += weight
            self.trans_tensor = self._finish(tensor)

        # ===== 初始与终止向量 =====
        if init_tensor is not None:
            self.init_tensor = self._finish(np.array(init_tensor))
        else:
            self.init_tensor = self._finish(self._vector(init))
        if final_tensor is not None:
            self.final_tensor = self._finish(np.array(final_tensor))
        else:
            self.final_tensor = self._finish(self._vector(final))

        self.name = name

    '''↓↓下标与写法：↓↓'''

    def in_chara_slot(self, chara):
        """输入字符（或ε）在张量中的下标"""
        if len(chara) == 0:
            return len(self.in_charas)
        return self.in_chara_index[chara]

    def out_chara_slot(self, chara):
        """输出字符（或ε）在张量中的下标"""
        if len(chara) == 0:
            return len(self.out_charas)
        return self.out_chara_index[chara]

    @staticmethod
    def normalize_trans_map(trans_map):
        """把转变统一成{(状态, 输入字符, 输出字符): {下一状态: 权重}}。

        允许的写法：
            {(状态, 输入字符, 输出字符): {下一状态: 权重}}
            {((状态, 输入字符, 输出字符), 下一状态): 权重}
        """

        if trans_map is None:
            return {}

        result = {}
        for key, value in trans_map.items():
            if type(value) is dict:
                result.setdefault(key, {}).update(value)
            else:
                (state, chara, out), next_state = key
                result.setdefault((state, chara, out), {})[next_state] = value

        return result

    def _vector(self, value):
        """把初始/终止权重统一成长度为n的工作向量"""

        n = len(self.states)

        if value is None:
            return self._zeros(n)

        if type(value) is dict:
            vector = self._zeros(n)
            for state, weight in value.items():
                vector[self.state_index[state]] += weight
            return vector

        if type(value) is set or type(value) is frozenset:
            vector = self._zeros(n)
            for state in value:
                vector[self.state_index[state]] += self.one
            return vector

        array = np.array(value, dtype=self._work_dtype()).ravel()
        if array.size != n:
            raise ValueError(f"向量的长度应为{n}：{array.size}")

        return array

    @property
    def num_states(self):
        """状态数"""
        return len(self.states)

    @property
    def num_in_charas(self):
        """输入字符数（不含ε）"""
        return len(self.in_charas)

    @property
    def num_out_charas(self):
        """输出字符数（不含ε）"""
        return len(self.out_charas)

    def to_local_word(self, word):
        """把输入词转换成该转换器的输入格式"""

        if self.in_word_type is str:
            return word if type(word) is str else word_to_str(word)

        if type(word) is tuple:
            return word

        return segment_word(word, self.in_charas)

    def segment_word(self, word):
        """把输入词拆成字符"""
        return split_word(word, self.in_charas, self.in_word_type)

    def local_out_word(self, symbols):
        """把输出字符拼成输出词"""

        if self.out_word_type is str:
            return "".join(symbols)

        return tuple(symbols)

    def append_symbol(self, word, symbol):
        """在输出词的末尾添加一个字符"""
        return word + symbol if self.out_word_type is str else word + (symbol,)

    '''↓↓枚举与打印：↓↓'''

    @staticmethod
    def _to_python(weight):
        """把张量元素转换成Python数"""
        weight = np.asarray(weight)
        if weight.dtype == object or np.issubdtype(weight.dtype, np.integer):
            return int(weight)
        return float(weight)

    def enum_trans(self):
        """枚举(状态, 输入字符, 输出字符, 下一状态, 权重)（ε用空词表示）"""

        tensor = np.asarray(self.trans_tensor)
        ma = self.num_in_charas + 1
        mb = self.num_out_charas + 1

        for i, state in enumerate(self.states):
            for j, next_state in enumerate(self.states):
                for a in range(ma):
                    for b in range(mb):
                        weight = tensor[i, j, a, b]
                        if weight == 0:
                            continue
                        chara = self.in_charas[a] if a < ma - 1 else self.empty_in
                        out = self.out_charas[b] if b < mb - 1 else self.empty_out
                        yield state, chara, out, next_state, self._to_python(weight)

    def describe(self, max_len=None):
        """打印时的文本"""

        trans_list = list(self.enum_trans())
        if max_len is not None:
            trans_list = trans_list[:max_len]

        def show(word, eps):
            return chara_str(word) if len(word) else eps

        trans_text = ", ".join(
            f"{deblank(state)}·{show(chara, 'eps')}/{show(out, 'eps')}/{weight}"
            f"->{deblank(next_state)}"
            for state, chara, out, next_state, weight in trans_list)

        init_text = ", ".join(f"{deblank(self.states[i])}:{self._to_python(self.init_tensor[i])}"
                              for i in range(self.num_states) if self.init_tensor[i] != 0)
        final_text = ", ".join(f"{deblank(self.states[i])}:{self._to_python(self.final_tensor[i])}"
                               for i in range(self.num_states) if self.final_tensor[i] != 0)

        text = f"Weighted finite state transducer {self.name}:\n"
        text += (f"  states (size={self.num_states}): "
                 f"{", ".join(deblank(state) for state in self.states[:max_len])}\n"
                 f"  in_charas (size={self.num_in_charas}): "
                 f"{", ".join(deblank(chara) for chara in self.in_charas[:max_len])}\n"
                 f"  out_charas (size={self.num_out_charas}): "
                 f"{", ".join(deblank(chara) for chara in self.out_charas[:max_len])}\n"
                 f"  trans_tensor (shape={tuple(np.shape(self.trans_tensor))}, "
                 f"dtype={self.dtype}, q={self.q}, "
                 f"nonzero={sum(1 for _ in self.enum_trans())}): \n"
                 f"    {trans_text}\n"
                 f"  init_tensor (size={self.num_states}): {init_text}\n"
                 f"  final_tensor (size={self.num_states}): {final_text}\n")

        return text

    def __str__(self):
        """默认的字符串表示"""
        return self.describe(50)

    '''↓↓求词的象（带权重）：↓↓'''

    def evaluate(self, word, max_step=500, max_num=100000):
        """词在该转换器中的象：{输出词: 权重}"""

        word = self.to_local_word(word)
        symbols = list(self.segment_word(word))
        length = len(symbols)

        tensor = self._work(self.trans_tensor)
        final = self._work(self.final_tensor)
        ma = self.num_in_charas + 1
        mb = self.num_out_charas + 1

        results = {}

        def add(output, value):
            total = results.get(output, self.zero) + value
            total = self._check_scalar(total)
            results[output] = total

        # 当前层的配置：(状态下标, 输入位置, 输出词, 权重)
        layer = [(i, 0, self.empty_out, self._to_python(self.init_tensor[i]))
                 for i in range(self.num_states) if self.init_tensor[i] != 0]

        steps = 0
        while layer:
            steps += 1
            if steps > max_step:
                raise OverflowError("路径过多（可能有输出非空的ε-环），无法给出有限的象")

            next_layer = []

            for index, pos, output, weight in layer:
                final_weight = final[index]
                if final_weight != 0 and pos == length:
                    add(output, self._check_scalar(weight * self._to_python(final_weight)))

                for a in range(ma):
                    if a < ma - 1:
                        if pos >= length or symbols[pos] != self.in_charas[a]:
                            continue
                        next_pos = pos + 1
                    else:
                        next_pos = pos

                    for b in range(mb):
                        for j in range(self.num_states):
                            step_weight = tensor[index, j, a, b]
                            if step_weight == 0:
                                continue
                            if b < mb - 1:
                                next_output = self.append_symbol(output, self.out_charas[b])
                            else:
                                next_output = output
                            next_weight = self._check_scalar(
                                weight * self._to_python(step_weight))
                            next_layer.append((j, next_pos, next_output, next_weight))

            if len(next_layer) > max_num:
                raise OverflowError("路径过多，请减小输出或检查转换器")

            layer = next_layer

        return results

    def __call__(self, words, max_step=500):
        """转换器被调用。

        参数为词（或有限个词的集合）时，给出相应的象；
        参数为加权转换器时为复合运算：先施加self再施加参数（返回新的wft）。
        """

        # 复合
        if isinstance(words, wft):
            return self.compose_ft(words)

        if is_word(words):
            return self.evaluate(words, max_step=max_step)

        return {self.to_local_word(word): self.evaluate(word, max_step=max_step)
                for word in to_word_set(words)}

    '''↓↓关于结构的修改：↓↓'''

    def copy(self, name=None):
        """复制"""

        return wft(in_charas=list(self.in_charas), out_charas=list(self.out_charas),
                   states=list(self.states),
                   trans_tensor=self.trans_tensor.copy(),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def add_states(self, num=None, old_state=None):
        """添加新状态（张量相应扩展）"""

        count = 1 if num is None else num
        new_states = []

        for _ in range(count):
            state = ("s", len(self.states))
            while state in self.state_index:
                state = ("s", state[1] + 1)
            self.states.append(state)
            self.state_index[state] = len(self.states) - 1
            new_states.append(state)

        n = len(self.states)
        tensor = self._zeros((n, n, self.num_in_charas + 1, self.num_out_charas + 1))
        old = np.shape(self.trans_tensor)
        tensor[:old[0], :old[1], :, :] = self._work(self.trans_tensor)
        self.trans_tensor = self._finish(tensor)

        zeros = np.zeros(count, dtype=self._work_dtype())
        self.init_tensor = self._finish(np.concatenate([self._work(self.init_tensor), zeros]))
        self.final_tensor = self._finish(np.concatenate([self._work(self.final_tensor), zeros]))

        return new_states if num is not None else new_states[0]

    def add_trans(self, trans, next_state=None, weight=None):
        """添加转变（同一转变的权重相加）：

            add_trans((状态, 输入字符, 输出字符), 下一状态, 权重)
        """

        if next_state is None:
            trans, next_state, weight = trans
        if weight is None:
            weight = self.one

        state, chara, out = trans

        if len(chara) > 0 and chara not in self.in_chara_index:
            raise ValueError(f"输入字符不在字符表中：{chara}")
        if len(out) > 0 and out not in self.out_chara_index:
            raise ValueError(f"输出字符不在字符表中：{out}")

        tensor = self._work(self.trans_tensor)
        tensor[self.state_index[state], self.state_index[next_state],
               self.in_chara_slot(chara), self.out_chara_slot(out)] += weight
        self.trans_tensor = self._finish(tensor)

    def set_init(self, state, weight=None):
        """设置某个状态的初始权重"""
        vector = self._work(self.init_tensor)
        vector[self.state_index[state]] = self.one if weight is None else weight
        self.init_tensor = self._finish(vector)

    def set_final(self, state, weight=None):
        """设置某个状态的终止权重"""
        vector = self._work(self.final_tensor)
        vector[self.state_index[state]] = self.one if weight is None else weight
        self.final_tensor = self._finish(vector)

    def remove_unreachable_states(self):
        """删除不可达（从非零初始状态经非零转变到不了）的状态"""

        adjacency = {}
        tensor = np.asarray(self.trans_tensor)
        for i in range(self.num_states):
            for j in range(self.num_states):
                if np.any(tensor[i, j, :, :] != 0):
                    adjacency.setdefault(i, set()).add(j)

        reachable = set()
        stack = [i for i in range(self.num_states) if self.init_tensor[i] != 0]
        while stack:
            index = stack.pop()
            if index in reachable:
                continue
            reachable.add(index)
            stack.extend(adjacency.get(index, ()))

        if len(reachable) < self.num_states:
            keep = sorted(reachable) or [0]
            self.trans_tensor = np.asarray(self.trans_tensor)[
                np.ix_(keep, keep, range(self.num_in_charas + 1),
                       range(self.num_out_charas + 1))]
            self.init_tensor = np.asarray(self.init_tensor)[keep]
            self.final_tensor = np.asarray(self.final_tensor)[keep]
            self.states = [self.states[index] for index in keep]
            self.state_index = {state: index for index, state in enumerate(self.states)}

    '''↓↓与FT的互相转换：↓↓'''

    def to_ft(self, name=None):
        """支撑集（权重非0的词对组成的正则转换）的nft"""

        trans_map = {}
        for state, chara, out, next_state, weight in self.enum_trans():
            out_word = out if len(out) > 0 else self.empty_out
            trans_map.setdefault((state, chara), set()).add((next_state, out_word))

        return nft(trans_map=trans_map, in_charas=list(self.in_charas),
                   out_charas=list(self.out_charas), states=list(self.states),
                   init_states={self.states[i] for i in range(self.num_states)
                                if self.init_tensor[i] != 0},
                   final_outputs={self.states[i]: {self.empty_out}
                                  for i in range(self.num_states)
                                  if self.final_tensor[i] != 0},
                   name=f"supp({self.name})" if name is None else name)

    def support(self, name=None):
        """支撑集的nft（与to_ft相同）"""
        return self.to_ft(name)

    @classmethod
    def from_ft(cls, ft, dtype=float, q=None, name=None):
        """由nft构造加权转换器（每条转变、初始与终止状态的权重都是1）"""

        ft = ft.to_nft() if hasattr(ft, "to_nft") else ft

        in_charas = list(ft.in_charas)
        out_charas = list(ft.out_charas)
        in_type = word_type_of(in_charas)
        out_type = word_type_of(out_charas)
        eps_in = eps_of(in_type)
        eps_out = eps_of(out_type)

        new = cls(in_charas=in_charas, out_charas=out_charas, states=list(ft.states),
                  init={state: 1 for state in ft.init_states},
                  final={state: 1 for state in ft.final_outputs},
                  dtype=dtype, q=q,
                  name=(f"w({ft.name})" if name is None else name))

        for (state, chara), targets in ft.trans_map.items():
            for next_state, out_word in targets:
                symbols = list(split_word(out_word, out_charas, out_type))
                # 输出词拆成一条链：第一步读入chara、写出第一个字符，其余只写不读
                current = state
                for position, symbol in enumerate(symbols):
                    last = position == len(symbols) - 1
                    if last:
                        new.add_trans((current, chara, symbol), next_state, 1)
                    else:
                        middle = new.add_states()
                        new.add_trans((current, chara, symbol), middle, 1)
                        current = middle
                        chara = eps_in
                if not symbols:
                    new.add_trans((state, chara, eps_out), next_state, 1)

        return new

    '''↓↓运算：级数和与拼接：↓↓'''

    def align_with(self, other):
        """统一两个转换器的dtype、q与字符表，返回两个副本"""

        if self.dtype != other.dtype:
            raise ValueError(f"两个转换器的dtype不同（{self.dtype}与{other.dtype}）")
        if self.q != other.q:
            raise ValueError(f"两个转换器的q不同（{self.q}与{other.q}）")

        first, second = self.copy(), other.copy()

        if first.in_word_type is not second.in_word_type:
            second = second.convert_format(first.in_word_type, first.out_word_type)
        if first.out_word_type is not second.out_word_type:
            second = second.convert_format(first.in_word_type, first.out_word_type)

        in_charas = list(first.in_charas)
        in_charas += [chara for chara in second.in_charas if chara not in in_charas]
        out_charas = list(first.out_charas)
        out_charas += [chara for chara in second.out_charas if chara not in out_charas]

        return (first.convert_charas(in_charas, out_charas),
                second.convert_charas(in_charas, out_charas))

    def convert_charas(self, in_charas, out_charas, name=None):
        """换成新的输入/输出字符表（原有字符按名字对应，ε仍在最后一个下标）"""

        in_charas = list(in_charas)
        out_charas = list(out_charas)
        ma, mb = len(in_charas) + 1, len(out_charas) + 1

        tensor = self._zeros((self.num_states, self.num_states, ma, mb))
        old = self._work(self.trans_tensor)

        for a in range(self.num_in_charas + 1):
            if a < self.num_in_charas:
                chara = self.in_charas[a]
                new_a = in_charas.index(chara) if chara in in_charas else None
                if new_a is None:
                    continue
            else:
                new_a = ma - 1

            for b in range(self.num_out_charas + 1):
                if b < self.num_out_charas:
                    out = self.out_charas[b]
                    new_b = out_charas.index(out) if out in out_charas else None
                    if new_b is None:
                        continue
                else:
                    new_b = mb - 1

                tensor[:, :, new_a, new_b] = old[:, :, a, b]

        return wft(in_charas=in_charas, out_charas=out_charas, states=list(self.states),
                   trans_tensor=self._finish(tensor),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def convert_in_charas(self, in_charas, name=None):
        """只换输入字符表"""
        return self.convert_charas(in_charas, self.out_charas, name=name)

    def convert_out_charas(self, out_charas, name=None):
        """只换输出字符表"""
        return self.convert_charas(self.in_charas, out_charas, name=name)

    def align_middle(self, other):
        """统一复合拼接处的字符表（self的输出与other的输入），返回两个副本"""

        if self.dtype != other.dtype:
            raise ValueError(f"两个转换器的dtype不同（{self.dtype}与{other.dtype}）")
        if self.q != other.q:
            raise ValueError(f"两个转换器的q不同（{self.q}与{other.q}）")

        first, second = self.copy(), other.copy()

        # 中间字符表的格式要一致
        if first.out_word_type is not second.in_word_type:
            new_in = [convert_chara(chara, first.out_word_type)
                      for chara in second.in_charas]
            second = second.convert_in_charas(new_in)

        middle = list(first.out_charas)
        middle += [chara for chara in second.in_charas if chara not in middle]

        return first.convert_out_charas(middle), second.convert_in_charas(middle)

    def convert_format(self, in_type, out_type=None, name=None):
        """把字符（从而词）的格式转换成str或tuple（张量不变）"""

        if out_type is None:
            out_type = self.out_word_type

        new_in = [convert_chara(chara, in_type) for chara in self.in_charas]
        new_out = [convert_chara(chara, out_type) for chara in self.out_charas]

        return wft(in_charas=new_in, out_charas=new_out, states=list(self.states),
                   trans_tensor=self.trans_tensor.copy(),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def _combine_states(self, other):
        """两个转换器状态的并（把other的状态改名以免冲突）"""
        return list(self.states) + [rename_state(state, "A2") for state in other.states]

    def union(self, other):
        """级数和（用 | 运算符调用）"""

        if not isinstance(other, wft):
            return NotImplemented

        first, second = self.align_with(other)

        n1, n2 = first.num_states, second.num_states
        ma, mb = first.num_in_charas + 1, first.num_out_charas + 1

        tensor = self._zeros((n1 + n2, n1 + n2, ma, mb))
        tensor[:n1, :n1, :, :] = first._work(first.trans_tensor)
        tensor[n1:, n1:, :, :] = second._work(second.trans_tensor)

        init = np.concatenate([first._work(first.init_tensor),
                               second._work(second.init_tensor)])
        final = np.concatenate([first._work(first.final_tensor),
                                second._work(second.final_tensor)])

        return wft(in_charas=list(first.in_charas), out_charas=list(first.out_charas),
                   states=first._combine_states(second),
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}|{other.name})",
                   max_state_num=self.max_state_num)

    def __matmul__(self, other):
        """拼接、与整数重复、与"*"/"+"求Kleene闭包、与"R"求反转"""

        if type(other) is str:
            if other in ("*", "+"):
                return self.kleene_star(other)
            if other in ("R", "r"):
                return self.reverse()
            raise TypeError(f"无法与字符串{other!r}相乘，星号/加号/反转请用'*'/'+'/'R'")

        if type(other) is int:
            if other < 0:
                raise ValueError(f"重复次数不能为负：{other}")
            if other == 0:
                return wft.identity(self.in_charas, self.out_charas, dtype=self.dtype,
                                    q=self.q, name=f"({self.name}^0)")
            new = self
            for _ in range(other - 1):
                new = new @ self
            return new.copy(name=f"({self.name}^{other})")

        if not isinstance(other, wft):
            return NotImplemented

        first, second = self.align_with(other)

        n1, n2 = first.num_states, second.num_states
        ma, mb = first.num_in_charas + 1, first.num_out_charas + 1

        tensor = self._zeros((n1 + n2, n1 + n2, ma, mb))
        tensor[:n1, :n1, :, :] = first._work(first.trans_tensor)
        tensor[n1:, n1:, :, :] = second._work(second.trans_tensor)

        # 第一个转换器的终止状态经ε（读入ε、写出ε）连到第二个转换器的初始状态
        beta1 = first._work(first.final_tensor)
        alpha2 = second._work(second.init_tensor)
        tensor[:n1, n1:, ma - 1, mb - 1] += np.outer(beta1, alpha2).reshape(n1, n2)

        init = np.concatenate([first._work(first.init_tensor),
                               np.zeros(n2, dtype=self._work_dtype())])
        final = np.concatenate([np.zeros(n1, dtype=self._work_dtype()),
                                second._work(second.final_tensor)])

        # 若第二个接受空词对，则第一个的终止状态也仍是终止状态
        empty_pair = self._scalar(alpha2 @ second._work(second.final_tensor))
        if empty_pair != 0:
            final[:n1] = beta1 * empty_pair

        return wft(in_charas=list(first.in_charas), out_charas=list(first.out_charas),
                   states=first._combine_states(second),
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}{other.name})",
                   max_state_num=self.max_state_num)

    def kleene_star(self, star="*"):
        """Kleene闭包（要求空词对的权重为0）"""

        empty_weight = self._scalar(self._work(self.init_tensor) @ self._work(self.final_tensor))

        if empty_weight != 0:
            raise ValueError("Kleene闭包要求空词对的权重为0，否则闭包没有一般的定义")

        n = self.num_states
        ma, mb = self.num_in_charas + 1, self.num_out_charas + 1

        tensor = self._zeros((n + 1, n + 1, ma, mb))
        tensor[1:, 1:, :, :] = self._work(self.trans_tensor)

        # 终止状态经ε（读入ε、写出ε）回到初始状态
        beta = self._work(self.final_tensor)
        alpha = self._work(self.init_tensor)
        tensor[1:, 1:, ma - 1, mb - 1] += np.outer(beta, alpha).reshape(n, n)

        # "空词状态"（下标0）经ε进入原来初始状态（"+"模式下它的初始权重为0，不影响结果）
        tensor[0, 1:, ma - 1, mb - 1] += alpha

        init = np.zeros(n + 1, dtype=self._work_dtype())
        final = np.zeros(n + 1, dtype=self._work_dtype())
        final[1:] = beta

        if star == "*":
            init[0] = self.one
            final[0] = self.one
        else:
            init[1:] = alpha

        return wft(in_charas=list(self.in_charas), out_charas=list(self.out_charas),
                   states=[("eps",)] + list(self.states),
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}{star})",
                   max_state_num=self.max_state_num)

    '''↓↓运算：Hadamard积、逆、反转：↓↓'''

    def intersection(self, other):
        """Hadamard积：逐词对相乘（相当于FT的交）（用 & 运算符调用）"""

        if not isinstance(other, wft):
            return NotImplemented

        first, second = self.align_with(other)

        n1, n2 = first.num_states, second.num_states
        ma, mb = first.num_in_charas + 1, first.num_out_charas + 1

        product = (first._work(first.trans_tensor)[:, None, :, None, :, :]
                   * second._work(second.trans_tensor)[None, :, None, :, :, :])
        tensor = product.reshape(n1 * n2, n1 * n2, ma, mb)

        init = np.outer(first._work(first.init_tensor),
                        second._work(second.init_tensor)).reshape(n1 * n2)
        final = np.outer(first._work(first.final_tensor),
                         second._work(second.final_tensor)).reshape(n1 * n2)

        return wft(in_charas=list(first.in_charas), out_charas=list(first.out_charas),
                   states=[(state1, state2) for state1 in first.states
                           for state2 in second.states],
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}&{other.name})",
                   max_state_num=self.max_state_num)

    def inverse(self, name=None):
        """逆：交换输入与输出字符轴"""

        tensor = np.transpose(np.asarray(self.trans_tensor), (0, 1, 3, 2))

        return wft(in_charas=list(self.out_charas), out_charas=list(self.in_charas),
                   states=list(self.states),
                   trans_tensor=self._finish(self._work(tensor)),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=f"{self.name}^-1" if name is None else name,
                   max_state_num=self.max_state_num)

    def __invert__(self):
        """逆（与inverse相同）"""
        return self.inverse()

    def reverse(self, name=None):
        """反转：输入词与输出词都反序"""

        tensor = np.transpose(np.asarray(self.trans_tensor), (1, 0, 2, 3))

        return wft(in_charas=list(self.in_charas), out_charas=list(self.out_charas),
                   states=list(self.states),
                   trans_tensor=self._finish(self._work(tensor)),
                   init_tensor=self.final_tensor.copy(),
                   final_tensor=self.init_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=f"{self.name}^R" if name is None else name,
                   max_state_num=self.max_state_num)

    '''↓↓运算：复合：↓↓'''

    def has_middle_eps(self, side):
        """拼接处是否有ε-转移（side为"out"时看输出轴，为"in"时看输入轴）"""

        tensor = np.asarray(self.trans_tensor)

        if side == "out":
            return bool(np.any(tensor[:, :, :, self.num_out_charas] != 0))

        return bool(np.any(tensor[:, :, self.num_in_charas, :] != 0))

    def compose_ft(self, second, name=None):
        """self @ second：先施加self、再施加second。

        要求拼接处没有ε-转移（self的输出轴、second的输入轴）。
        """

        first, second = self.align_middle(second)

        if first.has_middle_eps("out") or second.has_middle_eps("in"):
            raise NotImplementedError(
                "加权转换器的复合要求拼接处没有ε-转移（self的输出、second的输入）")

        n1, n2 = first.num_states, second.num_states
        ma, mb = first.num_in_charas + 1, second.num_out_charas + 1

        T1 = first._work(first.trans_tensor)
        T2 = second._work(second.trans_tensor)

        # T[(i1,i2), (j1,j2), a, b] = Σ_m T1[i1, j1, a, m] · T2[i2, j2, m, b]
        tensor = self._zeros((n1 * n2, n1 * n2, ma, mb))

        for m in range(first.num_out_charas):
            part1 = T1[:, :, :, m]      # (n1, n1, ma)
            part2 = T2[:, :, m, :]      # (n2, n2, mb)
            part = (part1[:, None, :, None, :, None]
                    * part2[None, :, None, :, None, :])
            tensor += part.reshape(n1 * n2, n1 * n2, ma, mb)

        init = np.outer(first._work(first.init_tensor),
                        second._work(second.init_tensor)).reshape(n1 * n2)
        final = np.outer(first._work(first.final_tensor),
                         second._work(second.final_tensor)).reshape(n1 * n2)

        return wft(in_charas=list(first.in_charas), out_charas=list(second.out_charas),
                   states=[(state1, state2) for state1 in first.states
                           for state2 in second.states],
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}@{second.name})" if name is None else name,
                   max_state_num=self.max_state_num)

    def __rmatmul__(self, other):
        """other @ self"""
        if isinstance(other, wft):
            return other.compose_ft(self)

        return NotImplemented

    '''↓↓运算：不交和、取负、未实现的运算：↓↓'''

    def tag_charas(self, tag, name=None):
        """把每个字符换成(tag, 字符)（用于不交和）"""

        return wft(in_charas=[(tag, chara) for chara in self.in_charas],
                   out_charas=[(tag, chara) for chara in self.out_charas],
                   states=list(self.states),
                   trans_tensor=self.trans_tensor.copy(),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def disjoint_union(self, other):
        """不交和：字符表加上不同的标记使两者不交，再取级数和（用 + 运算符调用）"""

        if not isinstance(other, wft):
            return NotImplemented

        new = self.tag_charas("A") | other.tag_charas("B")
        new.name = f"({self.name}+{other.name})"

        return new

    def __neg__(self, name=None):
        """逐词对取负"""

        return wft(in_charas=list(self.in_charas), out_charas=list(self.out_charas),
                   states=list(self.states),
                   trans_tensor=self.trans_tensor.copy(),
                   init_tensor=self._finish(-self._work(self.init_tensor)),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=f"-{self.name}" if name is None else name,
                   max_state_num=self.max_state_num)

    def cartesian_product(self, other):
        """笛卡尔积：加权转换器上不易定义（词对是四元组），此处未实现（用 * 运算符调用）"""

        if not isinstance(other, wft):
            return NotImplemented

        raise NotImplementedError(
            "加权转换器的笛卡尔积不是加权转换器（词对会变成四元组），未实现")

    def __add__(self, other):
        """不交和"""
        return self.disjoint_union(other)

    def __mul__(self, other):
        """笛卡尔积"""
        return self.cartesian_product(other)

    def __or__(self, other):
        """级数和"""
        return self.union(other)

    def __and__(self, other):
        """Hadamard积"""
        return self.intersection(other)

    def __sub__(self, other):
        """差：加权转换器上一般不可构造，此处未实现"""

        if not isinstance(other, wft):
            return NotImplemented

        raise NotImplementedError("加权转换器的差一般不可构造（需要确定化/补），未实现")

    def __truediv__(self, other):
        """右商：转换器上不易定义，此处未实现"""

        if not isinstance(other, wft):
            return NotImplemented

        raise NotImplementedError("加权转换器的右商未实现")

    def __mod__(self, other):
        """A % B = A - ((A / B) @ B)：转换器上未实现"""

        if not isinstance(other, wft):
            return NotImplemented

        raise NotImplementedError("加权转换器的%运算未实现")

    '''↓↓加权运算：总权重、归一化、压缩、输入自动机、迭代极限：↓↓'''

    def _check_float(self, what):
        """这些运算只支持浮点数格式"""
        if self.is_integer:
            raise ValueError(f"{what}只支持浮点数格式（dtype={self.dtype}）")

    def _step_matrix(self):
        """把全部(输入字符, 输出字符)的权重加起来得到的转移矩阵（相当于只保留路径长度）"""
        tensor = np.asarray(self.trans_tensor, dtype=float)
        return tensor.sum(axis=(2, 3)) if tensor.size else np.zeros(
            (self.num_states, self.num_states))

    def total_weight(self, q=None):
        """Σ_{(x,y)} f(x,y)（对全部路径求和）；给出q时为 Σ q^(路径步数) f(x,y)"""

        self._check_float("总权重")

        matrix = self._step_matrix() * (1.0 if q is None else q)
        n = self.num_states
        alpha = np.asarray(self.init_tensor, dtype=float)
        beta = np.asarray(self.final_tensor, dtype=float)

        # 无环：按拓扑序DP；有环：解线性方程
        adjacency = {}
        for i in range(n):
            for j in range(n):
                if matrix[i, j] != 0:
                    adjacency.setdefault(i, set()).add(j)

        in_degree = [0] * n
        for i in range(n):
            for j in adjacency.get(i, ()):
                in_degree[j] += 1
        queue = deque(i for i in range(n) if in_degree[i] == 0)
        order = []
        while queue:
            index = queue.popleft()
            order.append(index)
            for next_index in adjacency.get(index, ()):
                in_degree[next_index] -= 1
                if in_degree[next_index] == 0:
                    queue.append(next_index)

        if len(order) < n:
            try:
                solution = np.linalg.solve(np.eye(n) - matrix, beta)
            except np.linalg.LinAlgError:
                raise NotImplementedError("(I - T)不可逆，总权重不收敛")
            return float(alpha @ solution)

        weight = [float(value) for value in alpha]
        for index in order:
            if weight[index] == 0:
                continue
            for next_index in range(n):
                if matrix[index, next_index] != 0:
                    weight[next_index] += weight[index] * matrix[index, next_index]

        return float(sum(weight[i] * float(beta[i]) for i in range(n)))

    def scale(self, factor, name=None):
        """把转变张量乘以factor（于是每条路径的权重乘factor^步数）"""

        return wft(in_charas=list(self.in_charas), out_charas=list(self.out_charas),
                   states=list(self.states),
                   trans_tensor=np.asarray(self.trans_tensor, dtype=float) * factor,
                   init_tensor=np.asarray(self.init_tensor, dtype=float),
                   final_tensor=np.asarray(self.final_tensor, dtype=float),
                   dtype=np.float64, name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def normalize(self, target=1.0, q=None, name=None):
        """归一化：把每条路径（词对）的权重从f调整为k·q^(步数)·f，使总权重等于target。

        q为None时自动搜索；q给定时k = target / Σ q^(步数)f，该和不可求或为0时报错。
        """

        self._check_float("归一化")

        def total_of(q_):
            try:
                return self.total_weight(q_)
            except NotImplementedError:
                return None

        if q is None:
            matrix = self._step_matrix()
            radius = float(np.max(np.abs(np.linalg.eigvals(matrix)))) if matrix.size else 0.0
            candidates = [1.0, 0.5, 0.25, 0.1, 0.01, 1e-4]
            if radius > 1:
                candidates = [0.5 / radius, 0.25 / radius, 0.1 / radius] + candidates

            chosen_q = None
            total = None
            for candidate in candidates:
                value = total_of(candidate)
                if value is not None and value != 0:
                    chosen_q, total = candidate, value
                    break
            if chosen_q is None:
                raise ValueError("找不到合适的q（所有候选q下总和都不可求或为0）")
            q = chosen_q
        else:
            total = total_of(q)
            if total is None or total == 0:
                raise ValueError(f"q={q}时总和不可求或为0，对应的k不存在")

        k = target / total

        new = wft(in_charas=list(self.in_charas), out_charas=list(self.out_charas),
                  states=list(self.states),
                  trans_tensor=np.asarray(self.trans_tensor, dtype=float) * q,
                  init_tensor=np.asarray(self.init_tensor, dtype=float) * k,
                  final_tensor=np.asarray(self.final_tensor, dtype=float),
                  dtype=np.float64,
                  name=f"norm({self.name})" if name is None else name,
                  max_state_num=self.max_state_num)
        new.norm_q = q
        new.norm_k = k

        return new

    def compress(self, num_states, name=None, tol=1e-10):
        """压缩到不超过num_states个状态（平衡截断，只作用于状态轴）"""

        self._check_float("压缩")

        n = self.num_states
        if n <= num_states:
            return self.copy(name=name)

        tensor = np.asarray(self.trans_tensor, dtype=float)
        matrix = self._step_matrix()
        alpha = np.asarray(self.init_tensor, dtype=float)
        beta = np.asarray(self.final_tensor, dtype=float)

        def generate(start_vectors, next_function):
            basis = []
            frontier = []

            def add(vector):
                v = np.array(vector, dtype=float)
                for b in basis:
                    v = v - b * float(b @ v)
                norm = float(np.linalg.norm(v))
                if norm > tol:
                    basis.append(v / norm)
                    return True
                return False

            for vector in start_vectors:
                if add(vector):
                    frontier.append(np.array(vector, dtype=float))
            for _ in range(n):
                new_frontier = []
                for vector in frontier:
                    for next_vector in next_function(vector):
                        if add(next_vector):
                            new_frontier.append(np.array(next_vector, dtype=float))
                frontier = new_frontier
                if not frontier:
                    break
            return basis

        reach = generate([alpha], lambda v: [matrix.T @ v])
        observe = generate([beta], lambda v: [matrix @ v])

        if not reach or not observe:
            raise ValueError("转换器没有有效的可达/可观测分量，无法压缩")

        R = np.array(reach, dtype=float).T
        O = np.array(observe, dtype=float).T
        U, S, Vt = np.linalg.svd(R.T @ O)

        size = min(num_states, len(S))
        size = int((S[:size] > tol).sum())
        if size == 0:
            raise ValueError("压缩后没有剩余的有效分量")

        sqrt_s = np.sqrt(S[:size])
        P = R @ (U[:, :size] / sqrt_s)
        Q = O @ (Vt[:size].T / sqrt_s)

        new_tensor = np.einsum("pi,ijab,qj->pqab", P, tensor, Q)

        return wft(in_charas=list(self.in_charas), out_charas=list(self.out_charas),
                   states=list(range(size)),
                   trans_tensor=new_tensor,
                   init_tensor=P.T @ alpha,
                   final_tensor=Q.T @ beta,
                   dtype=np.float64,
                   name=f"comp({self.name})" if name is None else name,
                   max_state_num=self.max_state_num)

    def apply(self, fa, name=None):
        """把加权自动机fa输入本转换器，得到其象上的加权自动机。

        结果的状态是(自动机状态, 转换器状态)对；转换器的输出为ε的步骤用加权ε-闭包消去。
        """

        from WFA import wfa as wfa_class

        if fa.is_integer or self.is_integer:
            raise ValueError("该运算只支持浮点数格式")

        n1, n2 = fa.num_states, self.num_states
        m_out = self.num_out_charas
        ma, mb = self.num_in_charas + 1, self.num_out_charas + 1

        pairs = [(i, j) for i in range(n1) for j in range(n2)]
        index = {pair: k for k, pair in enumerate(pairs)}
        size = len(pairs)

        epsilon = np.zeros((size, size))
        real = np.zeros((size, size, m_out))

        a_tensor = np.asarray(fa.trans_tensor, dtype=float)
        t_tensor = np.asarray(self.trans_tensor, dtype=float)

        for i in range(n1):
            for j in range(n2):
                source = index[(i, j)]

                # 转换器读入ε、写出b：自动机不动
                for b in range(mb):
                    weight = t_tensor[j, :, ma - 1, b].copy()
                    for j2 in range(n2):
                        value = float(weight[j2])
                        if value == 0:
                            continue
                        target = index[(i, j2)]
                        if b == mb - 1:
                            epsilon[source, target] += value
                        else:
                            real[source, target, b] += value

                # 自动机读入a、转换器读入a并写出b
                for a in range(fa.num_charas):
                    for i2 in range(n1):
                        a_weight = float(a_tensor[i, i2, a])
                        if a_weight == 0:
                            continue
                        for b in range(mb):
                            for j2 in range(n2):
                                value = float(t_tensor[j, j2, a, b])
                                if value == 0:
                                    continue
                                target = index[(i2, j2)]
                                if b == mb - 1:
                                    epsilon[source, target] += a_weight * value
                                else:
                                    real[source, target, b] += a_weight * value

        # ε-闭包：C = (I - E)^{-1}（要求无环）
        closure = self._epsilon_closure(epsilon)

        new_tensor = np.einsum("pi,pqb,qj->ijb", closure, real, closure) \
            if self.num_out_charas else np.zeros((size, size, 0))

        init = closure.T @ np.kron(np.asarray(fa.init_tensor, dtype=float),
                                   np.asarray(self.init_tensor, dtype=float))
        final = closure @ np.kron(np.asarray(fa.final_tensor, dtype=float),
                                  np.asarray(self.final_tensor, dtype=float))

        new = wfa_class(charas=list(self.out_charas), states=list(range(size)),
                        trans_tensor=new_tensor, init_tensor=init, final_tensor=final,
                        dtype=np.float64,
                        name=f"{self.name}({fa.name})" if name is None else name,
                        max_state_num=fa.max_state_num)

        new.remove_unreachable_states()

        return new

    def _epsilon_closure(self, epsilon, tol=1e-12):
        """加权ε-闭包C = I + E + E² + …（要求没有ε-环）"""

        size = epsilon.shape[0]

        adjacency = {}
        for i in range(size):
            for j in range(size):
                if abs(epsilon[i, j]) > tol:
                    adjacency.setdefault(i, set()).add(j)

        in_degree = [0] * size
        for i in range(size):
            for j in adjacency.get(i, ()):
                in_degree[j] += 1
        queue = deque(i for i in range(size) if in_degree[i] == 0)
        order = []
        while queue:
            current = queue.popleft()
            order.append(current)
            for next_index in adjacency.get(current, ()):
                in_degree[next_index] -= 1
                if in_degree[next_index] == 0:
                    queue.append(next_index)

        if len(order) < size:
            raise NotImplementedError("转换器有输出为ε的环，无法消去ε-转移")

        closure = np.eye(size)
        for source in order:
            for target in range(size):
                if abs(epsilon[source, target]) <= tol:
                    continue
                closure[source, :] += epsilon[source, target] * closure[target, :]

        return closure

    def iterate_limit(self, fa, q=1.0, max_state_num=None, tol=1e-6, max_iter=100,
                      show_progress=True, criterion="auto", word_len=None):
        """迭代极限：反复"输入本转换器 → 压缩 → 归一化"。

        收敛判据（criterion）：
            "inner"：|1 - A_{n+1}(A_n)| < tol（归一化后内积趋于1）
            "tv"   ：总变差 ½Σ_w |f_{n+1}(w) - f_n(w)| < tol（需要对语言枚举，仅适用于有限语言）
            "auto" ：语言有限时用tv，否则用inner
        每步检查总权重；出现非正/非有限/不可计算的情形立即停下并警告，返回上一步的结果。
        """

        import math
        import warnings

        if max_state_num is None:
            max_state_num = fa.max_state_num
        if criterion == "auto":
            criterion = "tv" if (word_len is not None or self._is_finite_series(fa)) else "inner"

        current = fa
        result = fa
        last_diff = None

        for step in range(1, max_iter + 1):
            new = self.apply(current)
            new = new.compress(max_state_num)
            new = new.normalize(target=1.0, q=q)

            try:
                total = new.total_weight()
            except NotImplementedError:
                total = float("nan")

            if not math.isfinite(total) or total <= 0:
                warnings.warn(f"第{step}步的总权重异常（{total}），停下并返回上一步的结果")
                return result

            if criterion == "tv":
                diff = self._total_variation(new, current, word_len=word_len)
            else:
                inner = new(current)
                diff = abs(1.0 - inner)

            last_diff = diff
            if show_progress:
                print(f"  [iterate] step={step:3d}, states={new.num_states:3d}, "
                      f"total={total:.6g}, {criterion}={diff:.3e}")

            result = new
            if diff < tol:
                if show_progress:
                    print(f"  [iterate] 收敛于第{step}步（{criterion}={diff:.3e} < {tol:g}）")
                return result

            current = new

        warnings.warn(f"迭代极限在{max_iter}次内没有收敛（最后一次{last_diff=:.3e}）")

        return result

    def _is_finite_series(self, fa, max_len=40):
        """自动机的语言是否有限（转移图无环即有限）"""

        adjacency = fa._nonzero_adjacency()
        n = fa.num_states

        in_degree = [0] * n
        for i in range(n):
            for j in adjacency.get(i, ()):
                in_degree[j] += 1

        queue = [i for i in range(n) if in_degree[i] == 0]
        visited = 0
        while queue:
            index = queue.pop()
            visited += 1
            for next_index in adjacency.get(index, ()):
                in_degree[next_index] -= 1
                if in_degree[next_index] == 0:
                    queue.append(next_index)

        return visited == n

    def _total_variation(self, first, second, max_len=40, word_len=None):
        """两个自动机所表示分布的总变差。

        给出word_len时只在长度不超过它的词上比较（适用于"词长有统一上界"的语言，
        例如行转移里的行格局，此时即使自动机带环也有意义）；否则要求语言有限。
        """

        if word_len is not None:
            max_len = word_len
        elif not (self._is_finite_series(first) and self._is_finite_series(second)):
            return float("inf")

        first_series = first.enum_series(max_len=max_len)
        second_series = second.enum_series(max_len=max_len)
        words = set(first_series) | set(second_series)

        diff = 0.0
        for word in words:
            diff += abs(first_series.get(word, 0.0) - second_series.get(word, 0.0))

        return 0.5 * diff

    '''↓↓基本的转换：↓↓'''

    @classmethod
    def identity(cls, charas=None, out_charas=None, dtype=float, q=None, name="T_id"):
        """恒等：每个词对(w, w)（包括空词对）的权重都是1"""

        charas = list(charas)
        if out_charas is None:
            out_charas = list(charas)
        out_charas = list(out_charas)

        new = cls(in_charas=charas, out_charas=out_charas, states=[0],
                  init={0: 1}, final={0: 1}, dtype=dtype, q=q, name=name)

        for chara in charas:
            if chara in out_charas:
                new.add_trans((0, chara, chara), 0, 1)

        return new

    def is_zero(self):
        """是否没有任何非零路径（充分条件）"""

        return (not np.any(np.asarray(self.init_tensor) != 0)
                or not np.any(np.asarray(self.final_tensor) != 0)
                or not any(True for _ in self.enum_trans()))
