"""
2026/7/19
加权有限状态自动机（weighted finite-state automaton，WFA）。

表示：
    状态表states（长度n）、字符表charas（长度m）；
    转变是3阶张量trans_tensor（形状(n, n, m)）：T[i, j, a]是"从状态i读入字符charas[a]转到状态j"的权重；
    初始与终止状态是1阶张量（向量）：init_tensor[i]是初始权重、final_tensor[i]是终止权重。
    词w = a1a2…ak的权重为
        init · T[:, :, a1] · T[:, :, a2] ⋯ T[:, :, ak] · final
    即在权重半环中对所有（标号相同的）路径求和。

权重半环与dtype（要求1）：
    dtype为浮点数（float32/float64等）时是普通的(+,×)半环；
    dtype为无符号整数（uint8/uint16/uint32/uint64）时是(Z_q, +, ×)：
        给出正整数q时，每次可能溢出的运算之后都对q取模（结果自然落在dtype范围内）；
        q为None时不取模，运算结果超出dtype范围时抛出OverflowError。
    整数模式下内部用Python整数（numpy的object数组）做乘加，保证中间结果不溢出。

运算（记法与FA、FT、WFT一致）：
    +   不交和（字符表不交化后求和）
    *   笛卡尔积（字符表取笛卡尔积）
    @   级数乘积（相当于FA的拼接）、与整数重复、与"*"/"+"求Kleene闭包、与"R"求反转
    -   逐词相减（需要能表示负数，即浮点数或给出q），-A 逐词取负
    |   级数和（相当于FA的并）
    &   Hadamard积（逐词相乘，相当于FA的交）
    /   右商（L(B)有限时），% 即 A - ((A / B) @ B)
    A(B) 复合：逐词内积 Σ_w f(w)g(w)（Hadamard积无环时可算）
    ~   交换输入与输出：FA不区分输入输出，故返回原自动机的副本
    其余：support()、to_nfa()、from_nfa()、from_dict()、identity()、is_zero()、
          evaluate()、enum_series()、astype()、convert_charas()、remove_unreachable_states()

注意：加权自动机上没有"补""差"运算（正则级数类对补不封闭），也没有一般的确定化/最小化
（只有部分级数可确定化），因此FA中的~（补）、-（差）、determinize、minimize在这里
没有对应的加权版本。
"""
from collections import deque

import numpy as np

from FA import *

MAX_STATE_NUM = 100000


def word_type_of(charas):
    """由字符表判断词的格式（str或tuple）"""
    return str if all(type(chara) is str for chara in charas) else tuple


def rename_state(state, tag="A2"):
    """给状态换个名字（用于把两个自动机的状态区分开）"""

    if type(state) is int:
        return (tag, state)
    if type(state) is tuple:
        return (tag,) + tuple(state)
    return f"{tag}·{state}"


def finite_words(fa, max_word_num=10000):
    """枚举自动机语言中的全部词（tuple格式）。

    语言无限（有环）或词数超过max_word_num时返回None。
    """

    forward = {}
    for (state, chara), next_states in fa.trans_map.items():
        forward.setdefault(state, set()).update(next_states)

    reachable = set()
    stack = list(fa.init_states)
    while stack:
        state = stack.pop()
        if state in reachable:
            continue
        reachable.add(state)
        stack.extend(forward.get(state, ()))

    backward = {}
    for state, next_states in forward.items():
        for next_state in next_states:
            backward.setdefault(next_state, set()).add(state)

    co_reachable = set()
    stack = list(fa.final_states)
    while stack:
        state = stack.pop()
        if state in co_reachable:
            continue
        co_reachable.add(state)
        stack.extend(backward.get(state, ()))

    live = reachable & co_reachable & set(fa.states)

    # 有环则语言无限（Kahn算法）
    live_list = [state for state in fa.states if state in live]
    in_degree = {state: 0 for state in live_list}
    for state in live_list:
        for next_state in forward.get(state, ()):
            if next_state in live:
                in_degree[next_state] += 1

    queue = [state for state in live_list if in_degree[state] == 0]
    visited = 0
    while queue:
        state = queue.pop()
        visited += 1
        for next_state in forward.get(state, ()):
            if next_state not in live:
                continue
            in_degree[next_state] -= 1
            if in_degree[next_state] == 0:
                queue.append(next_state)

    if visited < len(live_list):
        return None

    # 无环：枚举
    words = []
    overflow = [False]

    def walk(state, word):
        if overflow[0]:
            return
        if state in fa.final_states:
            words.append(word)
            if len(words) > max_word_num:
                overflow[0] = True
                return
        for (from_state, chara), next_states in fa.trans_map.items():
            if from_state != state:
                continue
            for next_state in next_states:
                if next_state in live:
                    walk(next_state, word + (chara,))

    for init_state in fa.init_states:
        if init_state in live:
            walk(init_state, ())

    if overflow[0]:
        return None

    return words


class weight_ops:
    """权重半环相关的公共部分：dtype、取模与溢出检查（wfa与wft共用）。

    整数模式（无符号整数dtype）下内部用Python整数（numpy的object数组）做乘加，
    每次运算后用q取模；q为None时检查是否超出dtype范围，超出则报OverflowError。
    """

    def init_weight_dtype(self, dtype, q):
        """设置dtype与q"""

        self.dtype = np.dtype(dtype)
        self.is_integer = np.issubdtype(self.dtype, np.integer)

        if self.is_integer:
            if self.dtype.kind != "u":
                raise ValueError(f"整数的dtype必须是无符号整数：{self.dtype}")
            self.dtype_max = int(np.iinfo(self.dtype).max)
            if q is not None:
                q = int(q)
                if not 1 <= q <= self.dtype_max:
                    raise ValueError(f"q应为1到{self.dtype_max}之间的正整数：{q}")
            self.q = q
        else:
            if q is not None:
                raise ValueError(f"dtype为{self.dtype}（浮点数）时不需要q")
            self.q = None
            self.dtype_max = None

    def _work_dtype(self):
        """参与运算时用的dtype（整数模式用object，以得到Python整数）"""
        return object if self.is_integer else self.dtype

    def _zeros(self, shape):
        """新建一个工作张量"""
        return np.zeros(shape, dtype=self._work_dtype())

    def _work(self, array):
        """把张量转换成参与运算的格式"""
        return np.array(array, dtype=self._work_dtype())

    @property
    def zero(self):
        """权重0"""
        return 0 if self.is_integer else 0.0

    @property
    def one(self):
        """权重1"""
        return 1 if self.is_integer else 1.0

    def _finish(self, array):
        """取模（或检查溢出）并转换成self.dtype"""

        if not self.is_integer:
            return np.array(array, dtype=self.dtype)

        values = np.array(array, dtype=object)

        if self.q is not None:
            # 0维object数组的%会退化成Python整数，这里重新包装
            values = np.array(values % self.q, dtype=object)

        elif values.size:
            if int(values.min()) < 0:
                raise OverflowError("权重出现负数（无符号整数模式下不允许）")
            if int(values.max()) > self.dtype_max:
                raise OverflowError(
                    f"权重超出{self.dtype}的范围（{int(values.max())} > {self.dtype_max}）；"
                    f"请给出q以便取模")

        return np.array(values, dtype=object).astype(self.dtype)

    def _scalar(self, value):
        """把0维结果转换成Python数"""
        value = self._finish(np.asarray(value))
        return int(value) if self.is_integer else float(value)

    def _check_scalar(self, value):
        """对单个权重取模（或检查溢出）"""
        if not self.is_integer:
            return value

        if self.q is not None:
            return value % self.q

        if value < 0 or value > self.dtype_max:
            raise OverflowError(
                f"权重超出{self.dtype}的范围（{value}）；请给出q以便取模")

        return value


class wfa(weight_ops):
    """加权有限状态自动机。

    结构：
        charas      ：字符表（list）。
        states      ：状态表（list）。
        trans_tensor：3阶张量，形状(len(states), len(states), len(charas))。
        init_tensor ：1阶张量，形状(len(states),)。
        final_tensor：1阶张量，形状(len(states),)。
        dtype       ：张量的dtype（浮点数或无符号整数）。
        q           ：整数模式下取模的正整数（None表示不取模、溢出报错）。
    """

    charas: list
    states: list
    trans_tensor: np.ndarray
    init_tensor: np.ndarray
    final_tensor: np.ndarray
    name: str

    def __init__(self, trans_map: dict | list = None, charas: str | list = None,
                 states: list = None, init=None, final=None, dtype=float, q=None,
                 name="A", trans_tensor=None, init_tensor=None, final_tensor=None,
                 max_state_num=MAX_STATE_NUM):

        # ===== dtype与q =====
        self.init_weight_dtype(dtype, q)

        self.max_state_num = max_state_num

        # ===== 字符表 =====
        if charas is None:
            charas = sorted_items({chara for state, chara in (trans_map or {})}) \
                if trans_map else []
        self.charas = list(charas)
        self.chara_index = {chara: index for index, chara in enumerate(self.charas)}

        # ===== 状态表 =====
        if states is None:
            if trans_tensor is not None:
                states = list(range(np.shape(trans_tensor)[0]))
            else:
                all_states = set()
                for key in (trans_map or {}):
                    if type(key) is tuple and len(key) == 3:
                        all_states.add(key[0])
                        all_states.add(key[1])
                    else:
                        all_states.add(key[0])
                        value = (trans_map or {})[key]
                        if type(value) is dict:
                            all_states |= set(value)
                        else:
                            all_states.add(key[1])
                for value in (init, final):
                    if type(value) is dict:
                        all_states |= set(value)
                    elif type(value) is set or type(value) is frozenset:
                        all_states |= set(value)
                states = sorted_items(all_states) if all_states else [0]
        self.states = list(states)
        self.state_index = {state: index for index, state in enumerate(self.states)}

        n, m = len(self.states), len(self.charas)

        # ===== 转变张量 =====
        if trans_tensor is not None:
            tensor = np.array(trans_tensor)
            if tensor.shape != (n, n, m):
                raise ValueError(f"trans_tensor的形状应为{(n, n, m)}：{tensor.shape}")
            self.trans_tensor = self._finish(tensor)
        else:
            tensor = self._zeros((n, n, m))
            for (state, chara), targets in self.normalize_trans_map(trans_map).items():
                i = self.state_index[state]
                a = self.chara_index[chara]
                for next_state, weight in targets.items():
                    tensor[i, self.state_index[next_state], a] += weight
            self.trans_tensor = self._finish(tensor)

        # ===== 初始与终止向量 =====
        if init_tensor is not None:
            self.init_tensor = self._finish(np.array(init_tensor))
        else:
            self.init_tensor = self._finish(self._vector(init, "init"))
        if final_tensor is not None:
            self.final_tensor = self._finish(np.array(final_tensor))
        else:
            self.final_tensor = self._finish(self._vector(final, "final"))

        self.name = name

    '''↓↓转变与向量的写法统一：↓↓'''

    @staticmethod
    def normalize_trans_map(trans_map):
        """把转变统一成{(状态, 字符): {下一状态: 权重}}。

        允许的写法：
            {(状态, 字符): {下一状态: 权重}}
            {((状态, 字符), 下一状态): 权重}
            {(状态, 下一状态, 字符): 权重}
        """

        if trans_map is None:
            return {}

        result = {}
        for key, value in trans_map.items():
            if type(key) is tuple and len(key) == 3 and type(value) is not dict:
                state, next_state, chara = key
                result.setdefault((state, chara), {})[next_state] = value
            elif type(value) is dict:
                result.setdefault(key, {}).update(value)
            else:
                (state, chara), next_state = key
                result.setdefault((state, chara), {})[next_state] = value

        return result

    def _vector(self, value, which):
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
            raise ValueError(f"{which}的长度应为{n}：{array.size}")

        return array

    '''↓↓字符与状态的下标：↓↓'''

    @property
    def word_type(self):
        """词的格式（str或tuple）"""
        return word_type_of(self.charas)

    @property
    def empty_word(self):
        """空词"""
        return "" if self.word_type is str else ()

    @property
    def num_states(self):
        """状态数"""
        return len(self.states)

    @property
    def num_charas(self):
        """字符数"""
        return len(self.charas)

    def to_local_word(self, word):
        """把词转换成该自动机的词格式"""

        if self.word_type is str:
            return word if type(word) is str else word_to_str(word)

        if type(word) is tuple:
            return word

        return segment_word(word, self.charas)

    def segment_word(self, word):
        """把词拆成字符"""
        return segment_word(word, self.charas)

    def trans_array(self, chara):
        """某个字符对应的转变矩阵T[:, :, a]（字符不存在时返回None）"""

        index = self.chara_index.get(chara)
        if index is None:
            return None

        return self.trans_tensor[:, :, index]

    '''↓↓关于结构的修改：↓↓'''

    def copy(self, name=None):
        """复制"""

        return wfa(charas=list(self.charas), states=list(self.states),
                   trans_tensor=self.trans_tensor.copy(),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def add_trans(self, trans, next_state=None, weight=None):
        """添加转变（同一条转变的权重相加）。

        允许的形式：
            add_trans((状态, 字符), 下一状态, 权重)
            add_trans(((状态, 字符), 下一状态, 权重))
        """

        if next_state is None:
            trans, next_state, weight = trans
        if weight is None:
            weight = self.one

        state, chara = trans

        if chara not in self.chara_index:
            # 新字符：扩展张量的字符轴
            self.charas.append(chara)
            self.chara_index[chara] = len(self.charas) - 1
            tensor = self._zeros((self.num_states, self.num_states, len(self.charas)))
            tensor[:, :, :-1] = self._work(self.trans_tensor)
            self.trans_tensor = self._finish(tensor)

        tensor = self._work(self.trans_tensor)
        tensor[self.state_index[state], self.state_index[next_state],
               self.chara_index[chara]] += weight
        self.trans_tensor = self._finish(tensor)

    def set_trans(self, state, chara, next_state, weight):
        """直接设置某条转变的权重"""

        tensor = self._work(self.trans_tensor)
        tensor[self.state_index[state], self.state_index[next_state],
               self.chara_index[chara]] = weight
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

    def del_states(self, deleted_states):
        """删除状态（连同相关的转变与初始/终止权重）"""

        deleted_states = to_state_set(deleted_states)
        keep = [index for index, state in enumerate(self.states)
                if state not in deleted_states]

        if not keep:
            keep = [0]
            self.states = [self.states[0]] if self.states else [0]

        self.trans_tensor = np.asarray(self.trans_tensor)[np.ix_(keep, keep,
                                                                 range(self.num_charas))]
        self.init_tensor = np.asarray(self.init_tensor)[keep]
        self.final_tensor = np.asarray(self.final_tensor)[keep]
        self.states = [self.states[index] for index in keep]
        self.state_index = {state: index for index, state in enumerate(self.states)}

    def _nonzero_adjacency(self):
        """非零转变的邻接表：{状态下标: set(下一状态下标)}"""

        adjacency = {}
        tensor = np.asarray(self.trans_tensor)

        for i in range(self.num_states):
            for j in range(self.num_states):
                if np.any(tensor[i, j, :] != 0):
                    adjacency.setdefault(i, set()).add(j)

        return adjacency

    def remove_unreachable_states(self):
        """删除既不能从非零初始状态到达、又不能以非零权重终止的状态"""

        n = self.num_states
        if n == 0:
            return

        adjacency = self._nonzero_adjacency()

        reachable = set()
        queue = deque(index for index in range(n) if self.init_tensor[index] != 0)
        while queue:
            index = queue.popleft()
            if index in reachable:
                continue
            reachable.add(index)
            queue.extend(adjacency.get(index, ()))

        backward = {}
        for i, targets in adjacency.items():
            for j in targets:
                backward.setdefault(j, set()).add(i)

        co_reachable = set()
        queue = deque(index for index in range(n) if self.final_tensor[index] != 0)
        while queue:
            index = queue.popleft()
            if index in co_reachable:
                continue
            co_reachable.add(index)
            queue.extend(backward.get(index, ()))

        live = reachable & co_reachable
        if len(live) < n:
            self.del_states({self.states[index] for index in range(n)
                             if index not in live})

    '''↓↓枚举与打印：↓↓'''

    @staticmethod
    def _to_python(weight):
        """把张量元素转换成Python数"""
        weight = np.asarray(weight)
        if weight.dtype == object or np.issubdtype(weight.dtype, np.integer):
            return int(weight)
        return float(weight)

    def enum_trans(self):
        """枚举(状态, 字符, 下一状态, 权重)"""
        tensor = np.asarray(self.trans_tensor)
        for i, state in enumerate(self.states):
            for j, next_state in enumerate(self.states):
                for a, chara in enumerate(self.charas):
                    weight = tensor[i, j, a]
                    if weight != 0:
                        yield state, chara, next_state, self._to_python(weight)

    def describe(self, max_len=None):
        """打印时的文本"""

        trans_list = list(self.enum_trans())
        if max_len is not None:
            trans_list = trans_list[:max_len]

        trans_text = ", ".join(
            f"{deblank(state)}·{chara_str(chara)}/{weight}->{deblank(next_state)}"
            for state, chara, next_state, weight in trans_list)

        init_text = ", ".join(f"{deblank(self.states[i])}:{self._to_python(self.init_tensor[i])}"
                              for i in range(self.num_states) if self.init_tensor[i] != 0)
        final_text = ", ".join(f"{deblank(self.states[i])}:{self._to_python(self.final_tensor[i])}"
                               for i in range(self.num_states) if self.final_tensor[i] != 0)

        text = f"Weighted finite state automaton {self.name}:\n"
        text += (f"  states (size={self.num_states}): "
                 f"{", ".join(deblank(state) for state in self.states[:max_len])}\n"
                 f"  charas (size={self.num_charas}): "
                 f"{", ".join(deblank(chara) for chara in self.charas[:max_len])}\n"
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

    '''↓↓级的求值：↓↓'''

    def evaluate(self, word):
        """词在该自动机中的权重"""

        word = self.to_local_word(word)
        tensor = self._work(self.trans_tensor)
        vector = self._work(self.init_tensor)

        for chara in self.segment_word(word):
            a = self.chara_index.get(chara)
            if a is None:
                return self.zero
            vector = self._work(self._finish(vector @ tensor[:, :, a]))

        return self._scalar(vector @ self._work(self.final_tensor))

    def __call__(self, words):
        """自动机被调用。

        参数为词（或有限个词的集合）时，给出相应的权重；
        参数为加权自动机时为复合运算：给出两者的逐词内积（一个权重）。
        """

        # 复合：逐词内积
        if isinstance(words, wfa):
            return self.inner_product(words)

        if is_word(words):
            return self.evaluate(words)

        return {self.to_local_word(word): self.evaluate(word) for word in to_word_set(words)}

    def inner_product(self, other, max_word_num=200000):
        """逐词内积 Σ_w f(w)·g(w)（即把两个级数逐词相乘后加起来）。

        两个自动机的语言都有限（无环）时，直接枚举全部词精确求和，不用线性方程；
        否则用Hadamard积的总权重（带收敛性与残差校验，见total_weight）。
        """

        if not isinstance(other, wfa):
            return NotImplemented

        # 只要有一方的支撑有限，就枚举那一方（精确、无需线性方程）
        if self._is_acyclic() or other._is_acyclic():
            finite = self if self._is_acyclic() else other
            infinite = other if finite is self else self

            words = set(finite.enum_series(finite.num_states))
            if len(words) > max_word_num:
                raise OverflowError(f"词太多（{len(words)}个），无法精确枚举内积")

            return sum(float(infinite.evaluate(word)) * float(finite.evaluate(word))
                       for word in words)

        return (self & other).total_weight()

    def _is_acyclic(self):
        """转移图是否无环（无环时语言有限）"""

        adjacency = self._nonzero_adjacency()
        n = self.num_states

        in_degree = [0] * n
        for i in range(n):
            for j in adjacency.get(i, ()):
                in_degree[j] += 1

        queue = deque(i for i in range(n) if in_degree[i] == 0)
        visited = 0
        while queue:
            index = queue.popleft()
            visited += 1
            for next_index in adjacency.get(index, ()):
                in_degree[next_index] -= 1
                if in_degree[next_index] == 0:
                    queue.append(next_index)

        return visited == n


    def total_weight(self, max_state_num=None):
        """Σ_w f(w)。

        自动机无环时按拓扑序精确求和；有环时对 (I - T) x = β 求解（需要能做除法：
        浮点数，或给出q且消元主元可逆），否则报NotImplementedError。
        """

        adjacency = self._nonzero_adjacency()
        n = self.num_states

        # Kahn算法：拓扑序与判环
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
            # 有环
            return self._total_weight_by_solve()

        # 无环：按拓扑序做DP
        tensor = self._work(self.trans_tensor)
        weight = [self._check_scalar(self._to_python(value))
                  for value in self.init_tensor]

        for index in order:
            if weight[index] == 0:
                continue
            for next_index in range(n):
                step = 0
                for a in range(self.num_charas):
                    step = step + self._to_python(tensor[index, next_index, a])
                if step != 0:
                    weight[next_index] = self._check_scalar(
                        weight[next_index] + weight[index] * step)

        total = 0
        for index in range(n):
            final = self._to_python(self.final_tensor[index])
            if final != 0 and weight[index] != 0:
                total = self._check_scalar(total + weight[index] * final)

        return total

    def _total_weight_by_solve(self):
        """对有环的自动机解 (I - M) x = final，再算 init·x（M = Σ_a T_a）"""

        n = self.num_states
        tensor = self._work(self.trans_tensor)

        matrix = self._zeros((n, n))
        for i in range(n):
            for j in range(n):
                value = 0
                for a in range(self.num_charas):
                    value = value + self._to_python(tensor[i, j, a])
                matrix[i, j] = value

        # 单位阵减去matrix
        for i in range(n):
            matrix[i, i] = 1 - matrix[i, i]

        vector = [self._to_python(value) for value in self.final_tensor]

        if self.is_integer:
            # 模q的高斯消元（要求主元可逆）
            q = self.q
            if q is None:
                raise NotImplementedError(
                    "自动机有环且没有给出q：Σ_w f(w)需要对无穷多个词求和，无法计算")

            augmented = [[int(matrix[i, j]) % q for j in range(n)] + [int(vector[i]) % q]
                         for i in range(n)]

            for column in range(n):
                pivot = None
                for row in range(column, n):
                    if augmented[row][column] % q != 0:
                        pivot = row
                        break
                if pivot is None:
                    raise NotImplementedError("线性方程组的主元模q不可逆，无法求和")

                augmented[column], augmented[pivot] = augmented[pivot], augmented[column]

                # 求主元的逆（扩展欧几里得）
                inverse = pow(augmented[column][column], -1, q)
                augmented[column] = [value * inverse % q for value in augmented[column]]

                for row in range(n):
                    if row == column:
                        continue
                    factor = augmented[row][column] % q
                    if factor:
                        augmented[row] = [(augmented[row][j] - factor * augmented[column][j]) % q
                                          for j in range(n + 1)]

            solution = [augmented[i][n] for i in range(n)]
        else:
            import numpy as np

            try:
                solution = np.linalg.solve(np.array(matrix, dtype=float),
                                           np.array(vector, dtype=float))
            except np.linalg.LinAlgError:
                raise NotImplementedError("(I - T)不可逆，Σ_w f(w)不收敛")

        total = 0
        for i in range(n):
            total = self._check_scalar(int(total + self._to_python(self.init_tensor[i])
                                           * solution[i]))
        return total

    def __truediv__(self, other, max_word_num=10000):
        """右商：(f/B)(u) = Σ_{v∈L(B)} f(u·v)。

        这里只支持L(B)有限的nfa；L(B)无限时抛出NotImplementedError。
        """

        if isinstance(other, wfa):
            other = other.support()

        if not isinstance(other, nfa):
            return NotImplemented

        words = finite_words(other, max_word_num=max_word_num)

        if words is None:
            raise NotImplementedError("加权右商只支持L(B)有限的情形")

        # 统一字符表
        fa1, fa2 = align_fa(self.support(), other)
        charas = list(fa1.charas)
        base = self.convert_charas(charas) if charas != list(self.charas) else self.copy()

        tensor = base._work(base.trans_tensor)
        final = base._work(base.final_tensor)

        # Σ_{v∈L(B)} T_v β
        total_final = base._zeros(base.num_states)
        for word in words:
            vector = final.copy()
            for chara in reversed(base.segment_word(base.to_local_word(word))):
                index = base.chara_index.get(chara)
                if index is None:
                    vector = base._zeros(base.num_states)
                    break
                vector = vector @ tensor[:, :, index]
            total_final = total_final + vector

        new = wfa(charas=list(base.charas), states=list(base.states),
                  trans_tensor=base.trans_tensor.copy(),
                  init_tensor=base.init_tensor.copy(),
                  final_tensor=self._finish(total_final),
                  dtype=self.dtype, q=self.q,
                  name=f"({self.name}/{other.name})",
                  max_state_num=self.max_state_num)

        new.remove_unreachable_states()

        return new

    def __mod__(self, other):
        """A % B = A - ((A / B) @ B)"""

        if not isinstance(other, wfa):
            return NotImplemented

        new = self - ((self / other) @ other)
        new.name = f"({self.name}%{other.name})"

        return new

    '''↓↓归一化、压缩、采样（只支持浮点数格式）：↓↓'''

    def _check_float(self, what):
        """这些运算只支持浮点数格式"""
        if self.is_integer:
            raise ValueError(f"{what}只支持浮点数格式（dtype={self.dtype}）")

    def scale(self, factor, name=None):
        """把每个字符上的权重都乘以factor（于是词w的权重乘factor^|w|）"""

        return wfa(charas=list(self.charas), states=list(self.states),
                   trans_tensor=np.asarray(self.trans_tensor, dtype=float) * factor,
                   init_tensor=np.asarray(self.init_tensor, dtype=float),
                   final_tensor=np.asarray(self.final_tensor, dtype=float),
                   dtype=np.float64, name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def total_weight(self, q=None):
        """Σ_w f(w)；给出q时为 Σ_w q^|w| f(w)（不可求和时抛出NotImplementedError）"""

        target = self.scale(q) if q is not None else self

        return target._total_weight_impl()

    def _total_weight_impl(self):
        """Σ_w f(w)（无环时按拓扑序求，有环时解线性方程）"""

        adjacency = self._nonzero_adjacency()
        n = self.num_states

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
            return self._total_weight_by_solve_float()

        tensor = np.asarray(self.trans_tensor, dtype=float)
        weight = [float(value) for value in self.init_tensor]

        for index in order:
            if weight[index] == 0:
                continue
            for next_index in range(n):
                step = float(tensor[index, next_index, :].sum()) if self.num_charas else 0.0
                if step != 0:
                    weight[next_index] += weight[index] * step

        total = 0.0
        for index in range(n):
            final = float(self.final_tensor[index])
            if final != 0:
                total += weight[index] * final

        return total

    def _total_weight_by_solve_float(self):
        """有环时解 (I - M)x = β（M = Σ_a T_a）。

        先检查收敛性（非负自动机要求谱半径 < 1），再解方程并校验残差；
        不收敛或残差过大时抛出NotImplementedError，绝不返回伪值。
        """

        n = self.num_states
        alpha = np.asarray(self.init_tensor, dtype=float)
        beta = np.asarray(self.final_tensor, dtype=float)
        matrix = np.asarray(self.trans_tensor, dtype=float).sum(axis=2) if self.num_charas \
            else np.zeros((n, n))

        # 收敛性：非负矩阵的谱半径必须小于1
        if matrix.size:
            radius = float(np.max(np.abs(np.linalg.eigvals(matrix))))
            if not np.isfinite(radius) or radius >= 1:
                raise NotImplementedError(
                    f"Σ_w f(w)不收敛（转移矩阵的谱半径为{radius:.6g}）")

        system = np.eye(n) - matrix

        try:
            solution = np.linalg.solve(system, beta)
        except np.linalg.LinAlgError:
            raise NotImplementedError("(I - T)不可逆，Σ_w f(w)不可计算")

        # 残差校验
        residual = float(np.max(np.abs(system @ solution - beta)))
        if not np.isfinite(residual) or residual > 1e-6 * max(1.0, float(np.max(np.abs(beta)))):
            raise NotImplementedError(f"线性方程残差过大（{residual:.3g}），Σ_w f(w)不可信")

        return float(alpha @ solution)

    def normalize(self, target=1.0, q=None, name=None):
        """归一化：把每个词的权重从f(w)调整为k·q^(词长)·f(w)，使总权重等于target。

        q为None时自动搜索合适的q（候选值逐个尝试，取第一个使总和可求且不为0的）；
        q给定时k = target / Σ_w q^|w| f(w)，若该和不可求或为0则报错。

        调整方式：转变张量乘以q、初始向量乘以k（于是词w的权重乘k·q^|w|）。
        """

        self._check_float("归一化")

        def total_of(q_):
            try:
                return self.total_weight(q_)
            except NotImplementedError:
                return None

        if q is None:
            matrix = np.asarray(self.trans_tensor, dtype=float).sum(axis=2) \
                if self.num_charas else np.zeros((self.num_states, self.num_states))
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

        new = wfa(charas=list(self.charas), states=list(self.states),
                  trans_tensor=np.asarray(self.trans_tensor, dtype=float) * q,
                  init_tensor=np.asarray(self.init_tensor, dtype=float) * k,
                  final_tensor=np.asarray(self.final_tensor, dtype=float),
                  dtype=np.float64,
                  name=f"norm({self.name})" if name is None else name,
                  max_state_num=self.max_state_num)
        new.norm_q = q
        new.norm_k = k

        return new

    def minimize(self, tol=1e-9, name=None):
        """精确极小化：返回实现同一级数、状态数最少（=Hankel矩阵的秩）的WFA。

        用Moore行选实现：枚举可达残差（行）与可观测向量（列），构造Hankel矩阵，
        取秩r、选r个线性无关的行做基，解出坐标即得最小实现。
        """

        n = self.num_states
        if n == 0:
            return self.copy(name=name)

        tensor = np.asarray(self.trans_tensor, dtype=float)
        alpha = np.asarray(self.init_tensor, dtype=float)
        beta = np.asarray(self.final_tensor, dtype=float)
        m = self.num_charas

        def zero():
            return wfa(charas=list(self.charas), states=[0],
                       init_tensor=[0.0], final_tensor=[0.0], dtype=np.float64,
                       name=f"min({self.name})" if name is None else name,
                       max_state_num=self.max_state_num)

        # 可达残差（行向量 h_u = α·T_u）
        def gen_rows():
            kept, ortho = [], []
            def try_add(v):
                w = v.astype(float).copy()
                for b in ortho:
                    w = w - b * float(b @ w)
                norm = float(np.linalg.norm(w))
                if norm > tol:
                    ortho.append(w / norm)
                    kept.append(v.copy())
                    return True
                return False
            try_add(alpha)
            frontier = [alpha.copy()]
            for _ in range(n):
                new_frontier = []
                for v in frontier:
                    for a in range(m):
                        nv = v @ tensor[:, :, a]
                        if try_add(nv):
                            new_frontier.append(nv)
                frontier = new_frontier
                if not frontier:
                    break
            return kept

        # 可观测向量（列向量 o_v = T_v·β）
        def gen_cols():
            kept, ortho = [], []
            def try_add(v):
                w = v.astype(float).copy()
                for b in ortho:
                    w = w - b * float(b @ w)
                norm = float(np.linalg.norm(w))
                if norm > tol:
                    ortho.append(w / norm)
                    kept.append(v.copy())
                    return True
                return False
            try_add(beta)
            frontier = [beta.copy()]
            for _ in range(n):
                new_frontier = []
                for v in frontier:
                    for a in range(m):
                        nv = tensor[:, :, a] @ v
                        if try_add(nv):
                            new_frontier.append(nv)
                frontier = new_frontier
                if not frontier:
                    break
            return kept

        rows = gen_rows()
        cols = gen_cols()
        if not rows or not cols:
            return zero()

        R = np.array(rows)              # rR × n
        W = np.array(cols).T            # n × eO（第0列是β）
        H = R @ W                       # rR × eO：Hankel矩阵

        # 秩
        S = np.linalg.svd(H, compute_uv=False)
        rank = int((S > tol).sum())
        if rank == 0:
            return zero()

        # 贪心选 rank 个线性无关的行
        def pivot_rows(H, rank):
            selected = []
            basis = []
            rR = H.shape[0]
            for _ in range(rank):
                best_idx, best_norm = None, 0.0
                for i in range(rR):
                    if i in selected:
                        continue
                    v = H[i].astype(float).copy()
                    for b in basis:
                        v = v - b * float(b @ v)
                    norm = float(np.linalg.norm(v))
                    if norm > best_norm:
                        best_norm, best_idx = norm, i
                selected.append(best_idx)
                v = H[best_idx].astype(float).copy()
                for b in basis:
                    v = v - b * float(b @ v)
                basis.append(v / float(np.linalg.norm(v)))
            return selected

        selected = pivot_rows(H, rank)
        B = H[selected]                 # rank × eO

        def coordinates(y):
            # 求 B^T x = y 的解（B的行独立）
            solution, *_ = np.linalg.lstsq(B.T, y, rcond=None)
            return solution

        init = coordinates(H[0])          # ε行的坐标 = α'
        final = H[selected, 0]            # 第0列是β

        new_tensor = np.zeros((rank, rank, m))
        for i, row_index in enumerate(selected):
            h = rows[row_index]           # 1×n
            for a in range(m):
                y = (h @ tensor[:, :, a]) @ W   # h_{u_i a} 的Hankel行
                new_tensor[i, :, a] = coordinates(y)

        return wfa(charas=list(self.charas), states=list(range(rank)),
                   trans_tensor=new_tensor, init_tensor=init, final_tensor=final,
                   dtype=np.float64,
                   name=f"min({self.name})" if name is None else name,
                   max_state_num=self.max_state_num)

    def compress(self, num_states, name=None, tol=1e-10):
        """压缩到不超过num_states个状态（平衡截断）。

        用可达性（从初始向量经各字符矩阵生成的空间）与可观测性
        （终止向量经各字符矩阵生成的空间）各自的规范正交基做投影，
        取两者"核"的奇异分量最大的若干个方向，状态数不超过num_states。
        """

        self._check_float("压缩")

        n = self.num_states
        if n <= num_states:
            return self.copy(name=name)

        tensor = np.asarray(self.trans_tensor, dtype=float)
        alpha = np.asarray(self.init_tensor, dtype=float)
        beta = np.asarray(self.final_tensor, dtype=float)
        m = self.num_charas

        def generate(start_vectors, next_function):
            """生成一组规范正交基"""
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

        reach = generate([alpha],
                         lambda v: [tensor[:, :, a].T @ v for a in range(m)])
        observe = generate([beta],
                           lambda v: [tensor[:, :, a] @ v for a in range(m)])

        if not reach or not observe:
            raise ValueError("自动机没有有效的可达/可观测分量，无法压缩")

        R = np.array(reach, dtype=float).T
        O = np.array(observe, dtype=float).T
        core = R.T @ O

        U, S, Vt = np.linalg.svd(core)
        size = min(num_states, len(S))
        keep = S[:size] > tol
        size = int(keep.sum())
        if size == 0:
            raise ValueError("压缩后没有剩余的有效分量")

        sqrt_s = np.sqrt(S[:size])
        P = R @ (U[:, :size] / sqrt_s)
        Q = O @ (Vt[:size].T / sqrt_s)

        new_tensor = np.zeros((size, size, m))
        for a in range(m):
            new_tensor[:, :, a] = P.T @ tensor[:, :, a] @ Q

        return wfa(charas=list(self.charas), states=list(range(size)),
                   trans_tensor=new_tensor,
                   init_tensor=P.T @ alpha,
                   final_tensor=Q.T @ beta,
                   dtype=np.float64,
                   name=f"comp({self.name})" if name is None else name,
                   max_state_num=self.max_state_num)

    def sample(self, num=None, max_len=200, rng=None):
        """以权重作为概率采一个词（返回(词, 权重)）；num为int时返回生成器，采样num次。

        假设自动机已经归一化（总权重为1）。每一步以终止权重为"停下"的概率、
        以各转变的权重为选该转变的概率。
        """

        self._check_float("采样")

        if rng is None:
            rng = np.random.default_rng()

        init = np.asarray(self.init_tensor, dtype=float)
        final = np.asarray(self.final_tensor, dtype=float)
        tensor = np.asarray(self.trans_tensor, dtype=float)

        def one():
            total = float(init.sum())
            if total <= 0:
                raise ValueError("初始权重之和不为正，无法采样")
            pick = rng.random() * total
            state = 0
            acc = 0.0
            for index in range(self.num_states):
                acc += init[index]
                if pick <= acc:
                    state = index
                    break

            word = self.empty_word
            for _ in range(max_len):
                stop = float(final[state])
                edges = []
                for a in range(self.num_charas):
                    for next_state in range(self.num_states):
                        weight = float(tensor[state, next_state, a])
                        if weight > 0:
                            edges.append((a, next_state, weight))
                total = stop + sum(edge[2] for edge in edges)
                if total <= 0:
                    break
                pick = rng.random() * total
                if pick < stop:
                    break
                pick -= stop
                for a, next_state, weight in edges:
                    pick -= weight
                    if pick < 0:
                        chara = self.charas[a]
                        word = word + chara if self.word_type is str else word + (chara,)
                        state = next_state
                        break
                else:
                    break

            return word, self.evaluate(word)

        if num is None:
            return one()

        if type(num) is not int:
            raise TypeError(f"采样次数应为int或None：{num!r}")

        def generator():
            for _ in range(num):
                yield one()

        return generator()

    '''↓↓与FA的互相转换：↓↓'''

    '''↓↓运算：级数和、级数乘积、闭包、Hadamard积、反转：↓↓'''

    def _combine_states(self, other):
        """两个自动机状态的并（把other的状态改名以免冲突）"""

        return list(self.states) + [rename_state(state, "A2") for state in other.states]

    def align_with(self, other):
        """统一两个自动机的dtype、q与字符表，返回两个副本"""

        if self.dtype != other.dtype:
            raise ValueError(f"两个自动机的dtype不同（{self.dtype}与{other.dtype}），"
                             f"请先用astype统一")
        if self.q != other.q:
            raise ValueError(f"两个自动机的q不同（{self.q}与{other.q}）")

        first, second = self.copy(), other.copy()

        if first.word_type is not second.word_type:
            second = second.convert_format(first.word_type)

        charas = list(first.charas)
        charas += [chara for chara in second.charas if chara not in charas]

        return first.convert_charas(charas), second.convert_charas(charas)

    def convert_charas(self, charas, name=None):
        """换成新的字符表（原有字符按名字对应到新下标）"""

        charas = list(charas)
        m = len(charas)
        tensor = self._zeros((self.num_states, self.num_states, m))

        for a, chara in enumerate(charas):
            old = self.chara_index.get(chara)
            if old is not None:
                tensor[:, :, a] = self._work(self.trans_tensor)[:, :, old]

        return wfa(charas=charas, states=list(self.states),
                   trans_tensor=self._finish(tensor),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def convert_format(self, to_type, name=None):
        """把字符（从而词）的格式转换成str或tuple（张量不变）"""

        if self.word_type is to_type:
            return self.copy(name=name)

        new_charas = [convert_chara(chara, to_type) for chara in self.charas]

        return wfa(charas=new_charas, states=list(self.states),
                   trans_tensor=self.trans_tensor.copy(),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def astype(self, dtype, q=None, name=None):
        """转换dtype（以及整数模式的q）"""

        dtype = np.dtype(dtype)
        integer = np.issubdtype(dtype, np.integer)

        if integer and not np.issubdtype(self.dtype, np.integer):
            values = [self._to_python(weight) for weight in
                      np.asarray(self.trans_tensor).ravel()]
            if any(float(value) != int(value) for value in values):
                raise ValueError("浮点权重不是整数，无法转换成整数dtype")

        work = object if integer else dtype

        return wfa(charas=list(self.charas), states=list(self.states),
                   trans_tensor=np.array(self.trans_tensor, dtype=work),
                   init_tensor=np.array(self.init_tensor, dtype=work),
                   final_tensor=np.array(self.final_tensor, dtype=work),
                   dtype=dtype, q=q, name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def enum_series(self, max_len=5, max_num=None):
        """枚举长度不超过max_len、权重不为0的词：{词: 权重}"""

        series = {}
        tensor = self._work(self.trans_tensor)
        final = self._work(self.final_tensor)

        def walk(vector, word):
            weight = self._scalar(vector @ final)
            if weight != 0:
                series[word] = weight
                if max_num is not None and len(series) > max_num:
                    raise OverflowError("权重非0的词过多")

            if len(word) >= max_len:
                return

            for a, chara in enumerate(self.charas):
                next_vector = self._work(self._finish(vector @ tensor[:, :, a]))
                if not np.any(np.asarray(next_vector) != 0):
                    continue
                if self.word_type is str:
                    walk(next_vector, word + chara)
                else:
                    walk(next_vector, word + (chara,))

        walk(self._work(self.init_tensor), self.empty_word)

        return series

    def union(self, other):
        """级数和：两个自动机所表示级数之和（用 | 运算符调用）"""

        if not isinstance(other, wfa):
            return NotImplemented

        first, second = self.align_with(other)

        n1, n2, m = first.num_states, second.num_states, first.num_charas

        tensor = self._zeros((n1 + n2, n1 + n2, m))
        tensor[:n1, :n1, :] = first._work(first.trans_tensor)
        tensor[n1:, n1:, :] = second._work(second.trans_tensor)

        init = np.concatenate([first._work(first.init_tensor),
                               second._work(second.init_tensor)])
        final = np.concatenate([first._work(first.final_tensor),
                                second._work(second.final_tensor)])

        return wfa(charas=list(first.charas), states=first._combine_states(second),
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}|{other.name})",
                   max_state_num=self.max_state_num)

    def __matmul__(self, other):
        """级数乘积，以及与各种算符的拼接：A @ B、A @ n、A @ "*"、A @ "+"、A @ "R"（反转）"""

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
                return wfa.identity(self.charas, dtype=self.dtype, q=self.q,
                                    name=f"({self.name}^0)")
            new = self
            for _ in range(other - 1):
                new = new @ self
            return new.copy(name=f"({self.name}^{other})")

        if not isinstance(other, wfa):
            return NotImplemented

        first, second = self.align_with(other)

        n1, n2, m = first.num_states, second.num_states, first.num_charas

        tensor = self._zeros((n1 + n2, n1 + n2, m))
        tensor[:n1, :n1, :] = first._work(first.trans_tensor)
        tensor[n1:, n1:, :] = second._work(second.trans_tensor)

        # X[j, a] = Σ_i α2[i]·T2[i, j, a]
        alpha2 = second._work(second.init_tensor)
        X = (alpha2[:, None, None] * second._work(second.trans_tensor)).sum(axis=0)

        # 第一个自动机的终止状态直接进入第二个自动机（读入一个字符）
        beta1 = first._work(first.final_tensor)
        tensor[:n1, n1:, :] += beta1[:, None, None] * X[None, :, :]

        alpha2_beta2 = (alpha2 * second._work(second.final_tensor)).sum()

        init = np.concatenate([first._work(first.init_tensor),
                               np.zeros(n2, dtype=self._work_dtype())])
        final = np.concatenate([beta1 * alpha2_beta2,
                                second._work(second.final_tensor)])

        return wfa(charas=list(first.charas), states=first._combine_states(second),
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}{other.name})",
                   max_state_num=self.max_state_num)

    def kleene_star(self, star="*"):
        """Kleene闭包（要求空词的权重为0，即proper级数）"""

        empty_weight = self._scalar(self._work(self.init_tensor) @ self._work(self.final_tensor))

        if empty_weight != 0:
            raise ValueError("Kleene闭包要求空词的权重为0（proper级数）；"
                             "否则闭包要计算1+ε+ε²+…，加权版本没有一般的定义")

        n, m = self.num_states, self.num_charas

        tensor = self._zeros((n + 1, n + 1, m))

        # Y[j, a] = Σ_i α[i]·T[i, j, a]
        alpha = self._work(self.init_tensor)
        Y = (alpha[:, None, None] * self._work(self.trans_tensor)).sum(axis=0)

        tensor[1:, 1:, :] = self._work(self.trans_tensor)

        # 终止状态回到开头（再读一个字符进入新的一个副本）
        beta = self._work(self.final_tensor)
        tensor[1:, 1:, :] += beta[:, None, None] * Y[None, :, :]

        # 从"空词状态"直接开始
        tensor[0, 1:, :] = Y

        init = np.zeros(n + 1, dtype=self._work_dtype())
        final = np.zeros(n + 1, dtype=self._work_dtype())
        final[1:] = beta

        if star == "*":
            init[0] = self.one
            final[0] = self.one
        else:
            init[1:] = alpha

        return wfa(charas=list(self.charas),
                   states=[("eps",)] + list(self.states),
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}{star})",
                   max_state_num=self.max_state_num)

    def intersection(self, other):
        """Hadamard积：逐词相乘（相当于FA的交）（用 & 运算符调用）"""

        if not isinstance(other, wfa):
            return NotImplemented

        first, second = self.align_with(other)

        n1, n2, m = first.num_states, second.num_states, first.num_charas

        product = (first._work(first.trans_tensor)[:, None, :, None, :]
                   * second._work(second.trans_tensor)[None, :, None, :, :])
        tensor = product.reshape(n1 * n2, n1 * n2, m)

        init = np.outer(first._work(first.init_tensor),
                        second._work(second.init_tensor)).reshape(n1 * n2)
        final = np.outer(first._work(first.final_tensor),
                         second._work(second.final_tensor)).reshape(n1 * n2)

        return wfa(charas=list(first.charas),
                   states=[(state1, state2) for state1 in first.states
                           for state2 in second.states],
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}&{other.name})",
                   max_state_num=self.max_state_num)

    def reverse(self, name=None):
        """反转：f'(w) = f(w的反转)"""

        tensor = np.transpose(np.asarray(self.trans_tensor), (1, 0, 2))

        return wfa(charas=list(self.charas), states=list(self.states),
                   trans_tensor=self._finish(self._work(tensor)),
                   init_tensor=self.final_tensor.copy(),
                   final_tensor=self.init_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=f"{self.name}^R" if name is None else name,
                   max_state_num=self.max_state_num)

    def __invert__(self):
        """交换输入与输出：FA不区分输入输出，故不发生改变（返回副本）"""

        return self.copy()

    def tag_charas(self, tag, name=None):
        """把每个字符换成(tag, 字符)（用于不交和）"""

        return wfa(charas=[(tag, chara) for chara in self.charas],
                   states=list(self.states),
                   trans_tensor=self.trans_tensor.copy(),
                   init_tensor=self.init_tensor.copy(),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def disjoint_union(self, other):
        """不交和：字符表加上不同的标记使两者不交，再取级数和（用 + 运算符调用）"""

        if not isinstance(other, wfa):
            return NotImplemented

        new = self.tag_charas("A") | other.tag_charas("B")
        new.name = f"({self.name}+{other.name})"

        return new

    def cartesian_product(self, other):
        """笛卡尔积：字符表取笛卡尔积，词对的权重相乘（用 * 运算符调用）"""

        if not isinstance(other, wfa):
            return NotImplemented

        first, second = self.copy(), other.copy()

        if first.word_type is not second.word_type:
            second = second.convert_format(first.word_type)

        new_charas = [(chara1, chara2) for chara1 in first.charas
                      for chara2 in second.charas]

        n1, n2 = first.num_states, second.num_states
        m1, m2 = first.num_charas, second.num_charas

        T1 = first._work(first.trans_tensor)
        T2 = second._work(second.trans_tensor)

        tensor = self._zeros((n1 * n2, n1 * n2, m1 * m2))
        for a1 in range(m1):
            for a2 in range(m2):
                part = T1[:, None, :, None, a1] * T2[None, :, None, :, a2]
                tensor[:, :, a1 * m2 + a2] = part.reshape(n1 * n2, n1 * n2)

        init = np.outer(first._work(first.init_tensor),
                        second._work(second.init_tensor)).reshape(n1 * n2)
        final = np.outer(first._work(first.final_tensor),
                         second._work(second.final_tensor)).reshape(n1 * n2)

        return wfa(charas=new_charas,
                   states=[(state1, state2) for state1 in first.states
                           for state2 in second.states],
                   trans_tensor=self._finish(tensor),
                   init_tensor=self._finish(init),
                   final_tensor=self._finish(final),
                   dtype=self.dtype, q=self.q,
                   name=f"({self.name}*{other.name})",
                   max_state_num=self.max_state_num)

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
        """逐词相减：f - g"""

        if not isinstance(other, wfa):
            return NotImplemented

        new = self | (-other)
        new.name = f"({self.name}-{other.name})"

        return new

    def __neg__(self, name=None):
        """逐词取负：-f"""

        return wfa(charas=list(self.charas), states=list(self.states),
                   trans_tensor=self.trans_tensor.copy(),
                   init_tensor=self._finish(-self._work(self.init_tensor)),
                   final_tensor=self.final_tensor.copy(),
                   dtype=self.dtype, q=self.q,
                   name=f"-{self.name}" if name is None else name,
                   max_state_num=self.max_state_num)

    def support(self, name=None):
        """支撑集（权重非0的词组成的语言）的nfa"""

        trans_map = {}
        for state, chara, next_state, weight in self.enum_trans():
            trans_map.setdefault((state, chara), set()).add(next_state)

        return nfa(trans_map=trans_map, charas=list(self.charas),
                   states=list(self.states),
                   init_states={self.states[i] for i in range(self.num_states)
                                if self.init_tensor[i] != 0},
                   final_states={self.states[i] for i in range(self.num_states)
                                 if self.final_tensor[i] != 0},
                   name=f"supp({self.name})" if name is None else name)

    def to_nfa(self, name=None):
        """支撑集的nfa（与support相同）"""
        return self.support(name)

    @classmethod
    def from_nfa(cls, fa, dtype=float, q=None, name=None):
        """由自动机构造加权自动机（每条转变、初始与终止状态的权重都是1）"""

        fa = fa.to_nfa() if hasattr(fa, "to_nfa") else fa

        trans_map = {}
        for (state, chara), next_states in fa.trans_map.items():
            for next_state in next_states:
                trans_map.setdefault((state, chara), {})[next_state] = 1

        return cls(trans_map=trans_map, charas=list(fa.charas), states=list(fa.states),
                   init={state: 1 for state in fa.init_states},
                   final={state: 1 for state in fa.final_states},
                   dtype=dtype, q=q,
                   name=(f"w({fa.name})" if name is None else name))

    @classmethod
    def identity(cls, charas=None, dtype=float, q=None, name="A_id"):
        """恒等：每个词（包括空词）的权重都是1"""

        charas = list(charas)
        m = len(charas)
        tensor = np.ones((1, 1, m), dtype=int if np.issubdtype(np.dtype(dtype), np.integer)
                         else float)

        return cls(charas=charas, states=[0], init_tensor=[1], final_tensor=[1],
                   trans_tensor=tensor, dtype=dtype, q=q, name=name)

    @classmethod
    def from_dict(cls, series, charas=None, dtype=float, q=None, name="A"):
        """由{词: 权重}（有限级数）构造加权自动机（前缀树）"""

        series = dict(series)

        if charas is None:
            symbols = set()
            for word in series:
                if type(word) is str:
                    symbols |= set(word)
                else:
                    symbols |= set(word)
            charas = sorted_items(symbols)
        charas = list(charas)

        word_type = word_type_of(charas)

        trans_map = {}
        final = {}
        states = [("eps",)]
        next_state_number = [1]

        for word, weight in series.items():
            if word_type is str:
                symbols = word if type(word) is str else word_to_str(word)
            else:
                symbols = tuple(word) if type(word) is tuple else segment_word(word, charas)

            current = ("eps",)
            for chara in symbols:
                key = (current, chara)
                if key not in trans_map:
                    next_state = ("s", next_state_number[0])
                    next_state_number[0] += 1
                    states.append(next_state)
                    trans_map[key] = {next_state: 1}
                current = next(iter(trans_map[key]))

            final[current] = final.get(current, 0) + weight

        return cls(trans_map=trans_map, charas=charas, states=states,
                   init={("eps",): 1}, final=final, dtype=dtype, q=q, name=name)

    def is_zero(self):
        """是否没有任何非零路径（充分条件）"""

        return (not np.any(np.asarray(self.init_tensor) != 0)
                or not np.any(np.asarray(self.final_tensor) != 0)
                or not any(True for _ in self.enum_trans()))
