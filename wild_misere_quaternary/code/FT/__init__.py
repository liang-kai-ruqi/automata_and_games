"""
2026/7/19
该包在FA的基础上提供有限状态转换器（finite-state transducer，FT）的结构与函数。

基本结构：
    输入/输出字符：单个字符的str，或str|int组成的元组（与FA一致）。
    输入/输出词：str或元组，格式由对应的字符表（in_charas、out_charas）决定（与FA一致）；
        输入字符表与输出字符表可以相同（指向同一个list），也可以不同。
    输入ε：输入字符表对应的空词（str格式为""，元组格式为()），即ε-转移的输入标签。
    转变：{(状态, 输入字符): {(下一状态, 输出词), ...}} 的字典；
        输入字符是单个字符（或ε），输出词是输出字符表上的词（可以为空词）。
    终止：每个终止状态带若干个输出词（final_outputs: {状态: {输出词, ...}}），
        即读了整个输入之后再追加的输出。

类：
    nft：非确定性有限状态转换器，允许输入ε-转移。
    dft：确定性有限状态转换器（nft的子类），没有ε-转移、初始状态唯一、
        每个(状态, 输入字符)最多一个转变、每个终止状态最多一个输出词。

运算（仿照FA；a@b表示先施加a再施加b）：
    |            并（两个正则转换的并）
    &            交（两个正则转换的交，借用FA的编码→交→解码）
    +            不交并（输入输出字符表不交化后的并）
    *            笛卡尔积（关系上不易定义，未实现）
    @            拼接/复合：
                    ft1 @ ft2  → 新的ft（先ft1后ft2）
                    fa @ ft    → 新的fa（fa接受的语言在ft下的象）
                    ft @ fa    → 新的ft（象与fa接受的语言之交）
    -            差、-ft 补（借用FA的运算）
    ~            逆（交换输入与输出）
    reverse()    反转（输入词与输出词都反序）
    domain()     定义域（输入语言）的fa
    image()      值域（输出语言）的fa
    restrict_domain(fa)、restrict_image(fa)
    is_empty()   正则转换是否为空
    to_standard()  转换成没有ε-转移的标准形式
    determinize()  确定化（仅对可确定化的转换有效）
    __call__     求词（或有限个词的集合）的象
    from_fa、identity  构造基本的转换

复合时统一字符表：两个转换拼接处的字符表取交集（其余字符不参与拼接），
故复合前会先删掉拼接处不可能匹配的字符（如ft1的输出在ft2的输入表中不存在时）。

说明：补、差、交等运算没有实现——正则转换类对补不封闭；关系的交虽然仍是正则转换，
但需要把转换编码成"配对字符表"上的语言再作乘积，此处从略（可用domain/image上的限制
与复合代替大部分用途）。
"""
import time
from collections import deque

from FA import *

# MAX_STATE_NUM = 50000
MAX_STATE_NUM = 100000


# ==================== 格式相关的工具 ====================

def word_type_of(charas):
    """由字符表判断词的格式（str或tuple）"""

    return str if all(type(chara) is str for chara in charas) else tuple


def empty_word_of(word_type):
    """空词"""

    return "" if word_type is str else ()


def single_word(symbol, word_type):
    """只含一个字符的词"""

    return symbol if word_type is str else (symbol,)


def append_symbol(word, symbol, word_type):
    """在词的末尾添加一个字符"""

    return word + symbol if word_type is str else word + (symbol,)


def split_word(word, charas, word_type):
    """把词拆成字符（符号）组成的元组"""

    if word_type is tuple:
        return tuple(word)

    return segment_word(word, charas)


def word_symbols_in(word, charas, word_type):
    """词中的字符是否都在字符表里"""

    return all(symbol in charas for symbol in split_word(word, charas, word_type))


def reverse_word(word, charas, word_type):
    """反转词中字符的顺序"""

    symbols = tuple(reversed(split_word(word, charas, word_type)))

    if word_type is str:
        return "".join(symbols)

    return symbols


def fa_from_graph(trans_map, charas, states, init_states, final_states, eps, name="A"):
    """由可能含ε-转移的图构造nfa（消去ε-转移）"""

    # 每个状态的ε-闭包
    eps_closure = {}
    for state in states:
        seen = {state}
        stack = [state]
        while stack:
            now = stack.pop()
            for next_state in trans_map.get((now, eps), ()):
                if next_state not in seen:
                    seen.add(next_state)
                    stack.append(next_state)
        eps_closure[state] = seen

    # 反向：哪些状态的ε-闭包含有该状态
    sources_of = {}
    for state in states:
        for start_state in eps_closure[state]:
            sources_of.setdefault(start_state, set()).add(state)

    new_trans_map = {}
    for (start_state, label), targets in trans_map.items():
        if label == eps:
            continue

        end_states = set()
        for next_state in targets:
            end_states |= eps_closure[next_state]

        for state in sources_of.get(start_state, ()):
            new_trans_map.setdefault((state, label), set()).update(end_states)

    new_final_states = {state for state in states if eps_closure[state] & set(final_states)}

    return nfa(trans_map=new_trans_map, charas=list(charas), states=list(states),
               init_states=set(init_states), final_states=new_final_states, name=name)


def fa_move(fa, states, word, charas, word_type):
    """从状态集合states读入词word后得到的fa状态集合"""

    current = set(states)

    for symbol in split_word(word, charas, word_type):
        next_states = set()
        for state in current:
            next_states.update(fa.trans_map.get((state, symbol), ()))
        current = next_states
        if not current:
            break

    return current


class nft:
    """非确定性有限状态转换器（nondeterministic finite-state transducer）。

    结构：
        in_charas    ：输入字符表（list）。
        out_charas   ：输出字符表（list），可以与in_charas相同（同一个list）。
        states       ：状态表（list）。
        init_states  ：初始状态集（set）。
        final_outputs：{终止状态: {输出词, ...}}。
        trans_map    ：{(状态, 输入字符): {(下一状态, 输出词), ...}}，输入字符可以是ε。
    """

    in_charas: list
    out_charas: list
    states: list
    init_states: set
    final_outputs: dict
    trans_map: dict
    name: str
    max_state_num: int

    def __init__(self, trans_map: dict | list = None, in_charas: str | list = None,
                 out_charas: str | list = None, states: str | list = None,
                 init_states: str | set = None, final_outputs=None, name="T",
                 max_state_num=MAX_STATE_NUM):

        self.trans_map = self.normalize_trans_map(trans_map)
        """转变映射。表示为{(状态,输入字符): {(下一状态,输出词), ...}}。"""

        # 输出字符表（未给出时由转变与终止状态的输出词推出）
        if out_charas is None:
            words = [out for targets in self.trans_map.values() for next_state, out in targets]
            if type(final_outputs) is dict:
                for value in final_outputs.values():
                    if type(value) is list or type(value) is set or type(value) is frozenset:
                        words.extend(value)
                    else:
                        words.append(value)
            out_type = str if all(type(word) is str for word in words) else tuple
            out_charas = sorted_items({chara for word in words for chara in word})
            self.out_word_type = out_type
        else:
            out_charas = list(out_charas)
            self.out_word_type = word_type_of(out_charas)
        self.out_charas = out_charas
        """输出字符表。"""

        # 输入字符表（未给出时由转变的输入字符推出，ε不算）
        if in_charas is None:
            in_charas = sorted_items({chara for state, chara in self.trans_map if len(chara) > 0})
        else:
            in_charas = list(in_charas)
        self.in_charas = in_charas
        """输入字符表。"""

        self.in_word_type = word_type_of(self.in_charas)

        self._in_chara_set = set(self.in_charas)
        self._out_chara_set = set(self.out_charas)

        # 统一输出词的格式
        for key in list(self.trans_map.keys()):
            targets = self.trans_map[key]
            self.trans_map[key] = {(next_state, self.to_local_out_word(out))
                                   for next_state, out in targets}

        # 终止状态与输出词
        self.final_outputs = self.normalize_final_outputs(final_outputs, self.empty_out)

        # 状态表
        if states is None:
            all_states = set(self.final_outputs)
            for (state, chara), targets in self.trans_map.items():
                all_states.add(state)
                for next_state, out in targets:
                    all_states.add(next_state)
            states = sorted_items(all_states)
        else:
            states = list(states)

        if len(states) == 0:
            states.append(0)
        self.states = states

        # 未给出终止状态时，默认为状态表的末个状态（输出空词），与FA一致
        if final_outputs is None:
            self.final_outputs = {self.states[-1]: {self.empty_out}}

        if init_states is None:
            self.init_states = {self.states[0]}
        else:
            self.init_states = to_state_set(init_states)

        self.name = name
        self.max_state_num = max_state_num
        self._state_set_cache = None

    '''↓↓格式相关的内部函数：↓↓'''

    @staticmethod
    def normalize_next_targets(value):
        """把(下一状态, 输出词)的集合统一成set（单个二元组视为一个转变）"""

        if type(value) is set or type(value) is frozenset or type(value) is list:
            return set(value)

        return {value}

    @classmethod
    def normalize_trans_map(cls, trans_map):
        """把转变映射统一成{(状态,输入字符): {(下一状态,输出词), ...}}"""

        if trans_map is None:
            return {}

        items = trans_map.items() if type(trans_map) is dict else trans_map

        result = {}
        for key, value in items:
            result.setdefault(key, set()).update(cls.normalize_next_targets(value))

        return result

    @staticmethod
    def normalize_final_outputs(value, empty):
        """把终止状态与输出词统一成{状态: {输出词, ...}}"""

        if value is None:
            return {}

        if type(value) is dict:
            result = {}
            for state, words in value.items():
                if type(words) is list or type(words) is set or type(words) is frozenset:
                    result[state] = set(words)
                else:
                    result[state] = {words}
            return result

        if type(value) is list or type(value) is set or type(value) is frozenset:
            return {state: {empty} for state in value}

        return {value: {empty}}

    @property
    def state_type(self):
        """状态的格式"""
        return type(self.states[0]) if self.states else int

    @property
    def empty_in(self):
        """输入的空词（即ε）"""
        return empty_word_of(self.in_word_type)

    @property
    def empty_out(self):
        """输出的空词"""
        return empty_word_of(self.out_word_type)

    @property
    def eps_in(self):
        """ε-转移的输入标签"""
        return self.empty_in

    def to_local_word(self, word):
        """把输入词转换成该转换器的输入格式"""

        if self.in_word_type is str:
            return word if type(word) is str else word_to_str(word)

        # 已经是由本字符表的字符组成的元组
        if type(word) is tuple and all(chara in self._in_chara_set for chara in word):
            return word

        return segment_word(word, self.in_charas)

    def to_local_out_word(self, word):
        """把输出词转换成该转换器的输出格式"""

        if self.out_word_type is str:
            return word if type(word) is str else word_to_str(word)

        # 已经是由本字符表的字符组成的元组
        if type(word) is tuple and all(chara in self._out_chara_set for chara in word):
            return word

        return segment_word(word, self.out_charas)

    def split_in_word(self, word):
        """把输入词拆成输入字符"""
        return split_word(word, self.in_charas, self.in_word_type)

    def split_out_word(self, word):
        """把输出词拆成输出字符"""
        return split_word(word, self.out_charas, self.out_word_type)

    def convert_in_charas(self, to_type, name=None):
        """把输入字符表与输入标签统一转换成str或tuple格式"""

        if self.in_word_type is to_type:
            return self.copy(name=name)

        new_in_charas = [convert_chara(chara, to_type) for chara in self.in_charas]

        new_trans_map = {}
        for (state, chara), targets in self.trans_map.items():
            new_chara = chara if len(chara) == 0 else convert_chara(chara, to_type)
            new_trans_map[(state, new_chara)] = set(targets)

        return type(self)(trans_map=new_trans_map,
                          in_charas=new_in_charas,
                          out_charas=list(self.out_charas),
                          states=list(self.states),
                          init_states=set(self.init_states),
                          final_outputs={state: set(words)
                                         for state, words in self.final_outputs.items()},
                          name=self.name if name is None else name,
                          max_state_num=self.max_state_num)

    def convert_out_charas(self, to_type, name=None):
        """把输出字符表与输出词统一转换成str或tuple格式"""

        if self.out_word_type is to_type:
            return self.copy(name=name)

        new_out_charas = [convert_chara(chara, to_type) for chara in self.out_charas]

        new_trans_map = {}
        for (state, chara), targets in self.trans_map.items():
            new_trans_map[(state, chara)] = {
                (next_state, convert_word(out, to_type)) for next_state, out in targets}

        new_finals = {state: {convert_word(out, to_type) for out in words}
                      for state, words in self.final_outputs.items()}

        return type(self)(trans_map=new_trans_map,
                          in_charas=list(self.in_charas),
                          out_charas=new_out_charas,
                          states=list(self.states),
                          init_states=set(self.init_states),
                          final_outputs=new_finals,
                          name=self.name if name is None else name,
                          max_state_num=self.max_state_num)

    '''↓↓终止状态：↓↓'''

    @property
    def final_states(self) -> set:
        """终止状态集（只读）"""
        return set(self.final_outputs)

    def is_final(self, state):
        """状态是否为终止状态"""
        return state in self.final_outputs

    def final_words(self, state):
        """状态的终止输出词"""
        return self.final_outputs.get(state, set())

    def add_final(self, state, word=None):
        """把状态设为终止状态，并添加一个输出词"""
        if word is None:
            word = self.empty_out
        else:
            word = self.to_local_out_word(word)
        self.final_outputs.setdefault(state, set()).add(word)

    def del_final(self, state):
        """取消状态的终止性"""
        self.final_outputs.pop(state, None)

    def is_legal_pair(self, word, out_word):
        """(输入词, 输出词)是否在该转换中"""
        return self.to_local_out_word(out_word) in self.images_of_word(word)

    def accepts_empty_pair(self):
        """(ε, ε)是否在该转换中（只经过输出为空的ε-转移）"""

        visited = set()
        stack = list(self.init_states)

        while stack:
            state = stack.pop()
            if state in visited:
                continue
            visited.add(state)

            if self.empty_out in self.final_outputs.get(state, ()):
                return True

            for next_state, out in self.trans_map.get((state, self.eps_in), ()):
                if len(out) == 0:
                    stack.append(next_state)

        return False

    '''↓↓关于结构的修改：↓↓'''

    def copy(self, name=None):
        """复制"""

        return type(self)(trans_map={key: {target for target in targets}
                                     for key, targets in self.trans_map.items()},
                          in_charas=list(self.in_charas),
                          out_charas=list(self.out_charas),
                          states=list(self.states),
                          init_states=set(self.init_states),
                          final_outputs={state: set(words)
                                         for state, words in self.final_outputs.items()},
                          name=self.name if name is None else name,
                          max_state_num=self.max_state_num)

    def to_nft(self, name=None):
        """转换成nft（返回副本，便于在此基础上修改）"""

        return nft(trans_map={key: {target for target in targets}
                              for key, targets in self.trans_map.items()},
                   in_charas=list(self.in_charas),
                   out_charas=list(self.out_charas),
                   states=list(self.states),
                   init_states=set(self.init_states),
                   final_outputs={state: set(words)
                                  for state, words in self.final_outputs.items()},
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    @property
    def _state_set(self):
        """状态集合的缓存"""
        cache = getattr(self, "_state_set_cache", None)
        if (cache is None or len(cache) != len(self.states)
                or (self.states and self.states[0] not in cache)):
            cache = set(self.states)
            self._state_set_cache = cache
        return cache

    def add_states(self, num: int | None = None, old_state=None):
        """以某个状态为基底添加新状态（num为None时返回一个，否则返回列表）"""

        state_set = self._state_set
        state_type = self.state_type
        new_state_list = []

        if state_type is int:
            hint = max((state for state in self.states if type(state) is int), default=-1) + 1
            for _ in range(1 if num is None else num):
                while hint in state_set:
                    hint += 1
                new_state = hint
                self.states.append(new_state)
                state_set.add(new_state)
                new_state_list.append(new_state)
                hint += 1
        else:
            for _ in range(1 if num is None else num):
                if old_state is not None:
                    base = old_state
                elif state_type is tuple:
                    base = (len(self.states),)
                else:
                    base = f"s{len(self.states)}"
                new_state = make_state(base, state_type, state_set)
                self.states.append(new_state)
                state_set.add(new_state)
                new_state_list.append(new_state)

        if num is None:
            return new_state_list[0]
        return new_state_list

    def add_trans(self, trans, target=None):
        """添加转变。允许的形式：
            add_trans((状态, 输入字符), (下一状态, 输出词))
            add_trans(((状态, 输入字符), (下一状态, 输出词)))
            add_trans([((状态, 输入字符), (下一状态, 输出词)), ...])
        """

        if target is not None:
            trans = (trans, target)

        if (type(trans) is tuple and len(trans) == 2
                and type(trans[0]) is tuple and type(trans[1]) is tuple):
            key, next_target = trans
            next_state, out_word = next_target
            self.trans_map.setdefault(key, set()).add((next_state,
                                                       self.to_local_out_word(out_word)))
        else:
            if type(trans) is str:
                raise ValueError(f"无法识别的转变：{trans!r}")
            for one_trans in trans:
                self.add_trans(one_trans)

    def del_states(self, deleted_states):
        """删除若干个状态，并连带删除相关的转变与终止输出"""

        deleted_states = to_state_set(deleted_states)

        self.states = [state for state in self.states if state not in deleted_states]
        self._state_set_cache = None

        self.init_states = {state for state in self.init_states if state not in deleted_states}
        self.final_outputs = {state: set(words) for state, words in self.final_outputs.items()
                              if state not in deleted_states}

        for key in list(self.trans_map.keys()):
            if key[0] in deleted_states:
                del self.trans_map[key]
            else:
                targets = {(next_state, out) for next_state, out in self.trans_map[key]
                           if next_state not in deleted_states}
                if targets:
                    self.trans_map[key] = targets
                else:
                    del self.trans_map[key]

    def remove_unreachable_states(self):
        """删除不可达的状态"""

        adjacency = self.adjacency()
        reachable = set()
        queue = deque(self.init_states)

        while queue:
            state = queue.popleft()
            if state in reachable:
                continue
            reachable.add(state)
            for next_state in adjacency.get(state, ()):
                if next_state not in reachable:
                    queue.append(next_state)

        self.del_states(set(self.states) - reachable)

    def adjacency(self):
        """邻接表：{状态: set(下一状态)}"""
        adjacency = {}
        for (state, chara), targets in self.trans_map.items():
            adjacency.setdefault(state, set()).update(next_state for next_state, out in targets)
        return adjacency

    def enum_trans(self, sort=False):
        """以((状态, 输入字符), (下一状态, 输出词))的格式枚举所有转变"""

        if sort:
            trans_list = list(self.enum_trans())
            try:
                trans_list.sort()
            except TypeError:
                trans_list.sort(key=str)
            yield from trans_list
        else:
            for (state, chara), targets in self.trans_map.items():
                for next_state, out in targets:
                    yield (state, chara), (next_state, out)

    def trans_map_str(self, max_len=None):
        """给出表示转变的字符串"""

        text = ""
        for i, ((state, chara), (next_state, out)) in enumerate(self.enum_trans()):
            if i > 0:
                text += ", "
            text += (f"{deblank(state)}·{chara_str(chara) if len(chara) else 'eps'}"
                     f"/{word_str(out) if len(out) else 'eps'}->{deblank(next_state)}")
            if max_len is not None and i + 1 == max_len:
                text += ",..."
                break

        return text

    '''↓↓打印：↓↓'''

    def describe(self, max_len=None):
        """打印时的文本"""

        final_text = ", ".join(
            f"{deblank(state)}:{word_str(out) if len(out) else 'eps'}"
            for state in self.states if state in self.final_outputs
            for out in sorted(self.final_outputs[state], key=str))

        text = f"Finite state transducer {self.name}:\n"
        text += (f"  states (size={len(self.states)}, type={self.state_type.__name__}): \n"
                 f"    {", ".join(deblank(state) for state in self.states[:max_len])}\n"
                 f"  in_charas (size={len(self.in_charas)}): "
                 f"{", ".join(deblank(chara) for chara in self.in_charas[:max_len])},\n"
                 f"  out_charas (size={len(self.out_charas)}): "
                 f"{", ".join(deblank(chara) for chara in self.out_charas[:max_len])},\n"
                 f"  trans_map (size={sum(len(targets) for targets in self.trans_map.values())}, "
                 f"{"" if self.is_deterministic() else "non-"}deterministic): \n"
                 f"    {self.trans_map_str(max_len)}\n"
                 f"  init_states (size={len(self.init_states)}): "
                 f"{", ".join(deblank(state) for state in self.states if state in self.init_states)},\n"
                 f"  final_outputs (size={len(self.final_outputs)}): {final_text},\n")

        return text

    def __str__(self):
        """默认的字符串表示"""
        return self.describe(100)

    '''↓↓关于确定性与标准形式：↓↓'''

    def is_deterministic(self, strict=False):
        """是否为确定性的（没有ε-转移、每个(状态,输入字符)最多一个转变、初始状态唯一）"""

        if len(self.init_states) > 1:
            return False

        for (state, chara), targets in self.trans_map.items():
            if len(chara) == 0:
                return False
            if len(targets) > 1:
                return False

        if strict:
            for state in self.states:
                for chara in self.in_charas:
                    if len(self.trans_map.get((state, chara), ())) != 1:
                        return False

        return True

    def has_eps(self):
        """是否有ε-转移"""

        return any(len(chara) == 0 for (state, chara) in self.trans_map)

    def eps_closure_of(self, state, max_num=MAX_STATE_NUM):
        """从一个状态出发经ε-转移可达的(状态, 输出词)：{状态: {输出词, ...}}"""

        closure = {}
        stack = [(state, self.empty_out)]
        count = 0

        while stack:
            now, out = stack.pop()

            outs = closure.setdefault(now, set())
            if out in outs:
                continue
            outs.add(out)
            count += 1

            if count > max_num:
                raise OverflowError("ε-闭包中的输出词过多（ε-转移可能产生无穷多个输出）")

            for next_state, next_out in self.trans_map.get((now, self.eps_in), ()):
                stack.append((next_state, out + next_out))

        return closure

    def eps_closures(self, max_num=MAX_STATE_NUM):
        """所有状态的ε-闭包"""
        return {state: self.eps_closure_of(state, max_num) for state in self.states}

    def to_standard(self, name=None, max_num=MAX_STATE_NUM):
        """转换成标准形式的nft（没有ε-转移）。

        ε-转移上携带的输出会被并入它前后的转变，或并入终止状态的输出。
        """

        if not self.has_eps():
            return self.copy(name=name)

        closures = self.eps_closures(max_num)

        # 非ε-转变，按状态整理
        real_trans = {}
        for (state, chara), targets in self.trans_map.items():
            if len(chara) == 0:
                continue
            for next_state, out_word in targets:
                real_trans.setdefault(state, []).append((chara, next_state, out_word))

        new_trans_map = {}
        for state in self.states:
            for (mid_state, out_pres) in closures[state].items():
                for out_pre in out_pres:
                    for chara, next_state, out_word in real_trans.get(mid_state, ()):
                        for (end_state, out_posts) in closures[next_state].items():
                            for out_post in out_posts:
                                new_trans_map.setdefault((state, chara), set()).add(
                                    (end_state, out_pre + out_word + out_post))

        new_final_outputs = {}
        for state in self.states:
            for (mid_state, out_pres) in closures[state].items():
                for out_pre in out_pres:
                    for out_word in self.final_outputs.get(mid_state, ()):
                        new_final_outputs.setdefault(state, set()).add(out_pre + out_word)

        return type(self)(trans_map=new_trans_map,
                          in_charas=list(self.in_charas),
                          out_charas=list(self.out_charas),
                          states=list(self.states),
                          init_states=set(self.init_states),
                          final_outputs=new_final_outputs,
                          name=self.name if name is None else name,
                          max_state_num=self.max_state_num)

    '''↓↓求一个输入词的象：↓↓'''

    def images_of_word(self, word, max_num=1000):
        """一个输入词的全部象（输出词的集合）。

        若该词的象有无穷多个（转换中有输出不为空的ε-环），抛出OverflowError。
        """

        word = self.to_local_word(word)
        symbols = self.split_in_word(word)

        try:
            closures = self.eps_closures(max_num)
        except OverflowError:
            raise OverflowError(
                f"输入词{word!r}的象可能有无穷多个（转换中存在输出不为空的ε-环）")

        # 初始状态经ε-闭包
        configs = []
        for init_state in self.init_states:
            for state, outs in closures.get(init_state, {}).items():
                for out in outs:
                    configs.append((state, out))

        for symbol in symbols:
            next_configs = []
            for state, out in configs:
                for next_state, out_word in self.trans_map.get((state, symbol), ()):
                    for end_state, out_posts in closures.get(next_state, {}).items():
                        for out_post in out_posts:
                            next_configs.append((end_state, out + out_word + out_post))

            if len(next_configs) > max_num:
                raise OverflowError("象的输出词过多（可能需要更大的max_num）")

            configs = next_configs

        results = set()
        for state, out in configs:
            for out_word in self.final_outputs.get(state, ()):
                results.add(out + out_word)

        if len(results) > max_num:
            raise OverflowError("象的输出词过多（可能需要更大的max_num）")

        return results

    def __call__(self, words, max_num=1000):
        """转换器被调用。

        参数为词（或有限个词的集合）时，给出相应的象；
        参数为转换器时为复合运算：先施加self再施加参数（返回新的ft）；
        参数为自动机时为"象与该语言之交"（返回新的ft）。
        """

        # 复合
        if isinstance(words, nft):
            return self.compose_ft(words)

        # 与语言相交（限制值域）
        if isinstance(words, nfa):
            return self.restrict_image(words)

        result = set()
        for word in to_word_set(words):
            result |= self.images_of_word(word, max_num=max_num)

        return result

    def images(self, words, max_num=1000):
        """给出每个输入词的象：{输入词: {输出词, ...}}"""

        return {self.to_local_word(word): self.images_of_word(word, max_num=max_num)
                for word in to_word_set(words)}

    def __contains__(self, pair):
        """(输入词, 输出词)是否在转换中"""
        word, out_word = pair
        return self.is_legal_pair(word, out_word)

    '''↓↓基本性质：↓↓'''

    def is_empty(self):
        """转换是否为空（没有任何(输入,输出)对）"""

        adjacency = self.adjacency()
        visited = set()
        queue = deque(self.init_states)

        while queue:
            state = queue.popleft()
            if state in visited:
                continue
            visited.add(state)

            if state in self.final_outputs:
                return False

            for next_state in adjacency.get(state, ()):
                if next_state not in visited:
                    queue.append(next_state)

        return True

    def domain(self):
        """定义域（输入语言）的fa：{输入词: ∃输出词}"""

        # 输入侧的ε-闭包（忽略输出）
        eps_closure = {}
        for state in self.states:
            seen = {state}
            stack = [state]
            while stack:
                now = stack.pop()
                for next_state, out in self.trans_map.get((now, self.eps_in), ()):
                    if next_state not in seen:
                        seen.add(next_state)
                        stack.append(next_state)
            eps_closure[state] = seen

        trans_map = {}
        for (state, chara), targets in self.trans_map.items():
            if len(chara) == 0:
                continue
            for next_state, out in targets:
                for end_state in eps_closure[next_state]:
                    trans_map.setdefault((state, chara), set()).add(end_state)

        final_states = {state for state in self.states
                        if eps_closure[state] & set(self.final_outputs)}

        return nfa(trans_map=trans_map, charas=list(self.in_charas), states=list(self.states),
                   init_states=set(self.init_states), final_states=final_states,
                   name=f"dom({self.name})")

    def image(self):
        """值域（输出语言）的fa：{输出词: ∃输入词}"""

        state_index = {state: i for i, state in enumerate(self.states)}
        states = list(range(len(self.states)))
        trans_map = {}
        next_index = len(states)

        def new_state():
            nonlocal next_index
            state = next_index
            next_index += 1
            states.append(state)
            return state

        for (state, chara), targets in self.trans_map.items():
            src = state_index[state]
            for next_state, out_word in targets:
                dst = state_index[next_state]
                symbols = self.split_out_word(out_word)

                if not symbols:
                    trans_map.setdefault((src, self.empty_out), set()).add(dst)
                    continue

                now = src
                for i, symbol in enumerate(symbols):
                    if i == len(symbols) - 1:
                        trans_map.setdefault((now, symbol), set()).add(dst)
                    else:
                        target = new_state()
                        trans_map.setdefault((now, symbol), set()).add(target)
                        now = target

        final_states = set()
        for state, words in self.final_outputs.items():
            for out_word in words:
                symbols = self.split_out_word(out_word)

                if not symbols:
                    final_states.add(state_index[state])
                    continue

                now = state_index[state]
                for symbol in symbols:
                    target = new_state()
                    trans_map.setdefault((now, symbol), set()).add(target)
                    now = target
                final_states.add(now)

        return fa_from_graph(trans_map, self.out_charas, states,
                              [state_index[state] for state in self.init_states],
                              final_states, self.empty_out, name=f"im({self.name})")

    '''↓↓并、拼接、重复、闭包、逆：↓↓'''

    def align_with(self, other):
        """统一两个ft的输入与输出字符表（取并集），返回两个副本"""

        first = self.copy()
        second = other.copy()

        # 输入侧
        if first.in_word_type is not second.in_word_type:
            second = second.convert_in_charas(first.in_word_type)
        in_charas = list(first.in_charas)
        in_charas += [chara for chara in second.in_charas if chara not in in_charas]
        first.in_charas = list(in_charas)
        second.in_charas = list(in_charas)

        # 输出侧
        if first.out_word_type is not second.out_word_type:
            second = second.convert_out_charas(first.out_word_type)
        out_charas = list(first.out_charas)
        out_charas += [chara for chara in second.out_charas if chara not in out_charas]
        first.out_charas = list(out_charas)
        second.out_charas = list(out_charas)

        return first, second

    def union(self, other):
        """并：两个正则转换的并（用 | 运算符调用）"""

        if not isinstance(other, nft):
            return NotImplemented

        first, second = self.align_with(other)

        new = first.to_nft(name=f"({self.name}|{other.name})")

        # 添加second的状态（重命名）与转变
        state_map = {}
        for state in second.states:
            state_map[state] = new.add_states(old_state=state)

        for (state, chara), targets in second.trans_map.items():
            for next_state, out in targets:
                new.add_trans((state_map[state], chara), (state_map[next_state], out))

        for state, words in second.final_outputs.items():
            for out in words:
                new.add_final(state_map[state], out)

        new.init_states |= {state_map[state] for state in second.init_states}

        return new.to_standard(name=f"({self.name}|{other.name})")

    def __matmul__(self, other):
        """拼接、重复与闭包。

        ft @ ft ：正则转换的拼接（先左边后右边）
        ft @ int ：重复
        ft @ "*" / "+" ：Kleene闭包；ft @ "R" ：反转
        """

        if type(other) is str:
            if other in ("*", "+"):
                return self.kleene_star(other)
            if other in ("R", "r"):
                return self.reverse()
            raise TypeError(f"无法将ft与字符串{other!r}拼接，星号/加号/反转请用'*'/'+'/'R'")

        if type(other) is int:
            if other < 0:
                raise ValueError(f"重复次数不能为负：{other}")
            if other == 0:
                # 0次重复是{(ε, ε)}
                return nft(in_charas=list(self.in_charas),
                           out_charas=list(self.out_charas),
                           states=[0], init_states={0},
                           final_outputs={0: {empty_word_of(self.out_word_type)}},
                           name=f"({self.name}^0)", max_state_num=self.max_state_num)
            if other == 1:
                return self.copy()
            new = self
            for _ in range(other - 1):
                new = new @ self
            new.name = f"({self.name}^{other})"
            return new

        if not isinstance(other, nft):
            return NotImplemented

        first, second = self.align_with(other)

        # 以first为基底（保留其状态与转变）
        new = first.to_nft(name=f"({self.name}{other.name})")

        # 重命名second的状态
        state_map = {}
        for state in second.states:
            state_map[state] = new.add_states(old_state=state)

        for (state, chara), targets in second.trans_map.items():
            for next_state, out in targets:
                new.add_trans((state_map[state], chara), (state_map[next_state], out))

        # first的每个终止状态的每种输出，都通过ε-转移接到second的初始状态
        for state, words in first.final_outputs.items():
            for out in words:
                for init_state in second.init_states:
                    new.add_trans((state, new.eps_in), (state_map[init_state], out))

        # 终止状态：second的终止状态；若second接受(ε,ε)，first的终止状态也仍是终止状态
        new.final_outputs = {state_map[state]: set(words)
                             for state, words in second.final_outputs.items()}

        if second.accepts_empty_pair():
            for state, words in first.final_outputs.items():
                for out in words:
                    new.add_final(state, out)

        return new.to_standard(name=f"({self.name}{other.name})")

    def kleene_star(self, star="*"):
        """Kleene闭包（star不为"*"时为Kleene加号）"""

        new = self.to_nft(name=f"({self.name}{star})")

        # 所有终止状态通过ε-转移（带上输出）回到初始状态
        for state, words in list(self.final_outputs.items()):
            for out in words:
                for init_state in self.init_states:
                    new.add_trans((state, new.eps_in), (init_state, out))

        # 星号需要(ε,ε)
        if star == "*" and not new.accepts_empty_pair():
            state = new.add_states()
            new.add_final(state)
            new.init_states.add(state)

        return new.to_standard(name=f"({self.name}{star})")

    def inverse(self, name=None):
        """逆转换（交换输入与输出）"""
        standard = self.to_standard()

        new = nft(in_charas=list(standard.out_charas),
                  out_charas=list(standard.in_charas),
                  name=f"{self.name}^-1" if name is None else name)

        # 状态（以原状态为基底生成）
        state_map = {}
        for state in standard.states:
            state_map[state] = new.add_states(old_state=state)
        new.init_states = {state_map[state] for state in standard.init_states}

        # 转变：原输出词成为新输入词，原输入字符成为新输出字符（写在最后一步）
        for (state, chara), targets in standard.trans_map.items():
            for next_state, out_word in targets:
                symbols = standard.split_out_word(out_word)
                src = state_map[state]

                if not symbols:
                    # 原输出为ε：逆转换读ε，写出原输入字符
                    new.add_trans((src, new.eps_in),
                                  (state_map[next_state],
                                   single_word(chara, new.out_word_type)))
                    continue

                now = src
                for i, symbol in enumerate(symbols):
                    last = (i == len(symbols) - 1)
                    target = state_map[next_state] if last else new.add_states(old_state=now)
                    out = (single_word(chara, new.out_word_type) if last
                           else new.empty_out)
                    new.add_trans((now, symbol), (target, out))
                    now = target

        # 终止输出：原终止状态的输出词成为新输入词的最后一部分
        for state, words in standard.final_outputs.items():
            src = state_map[state]
            for out_word in words:
                symbols = standard.split_out_word(out_word)

                if not symbols:
                    new.add_final(src)
                    continue

                now = src
                for symbol in symbols:
                    target = new.add_states(old_state=now)
                    new.add_trans((now, symbol), (target, new.empty_out))
                    now = target
                new.add_final(now)

        # 注意：原输入为空的转变在此处变成"读ε写若干字符"的ε-转移，
        # 一般无法消去（可能产生无穷多个象），因此这里不强制转换成标准形式
        return new

    def __invert__(self):
        """逆转换"""
        return self.inverse()

    def reverse(self, name=None):
        """反转：(输入词, 输出词) → (输入词的反转, 输出词的反转)"""

        standard = self.to_standard()

        new = nft(in_charas=list(standard.in_charas),
                  out_charas=list(standard.out_charas),
                  name=f"{self.name}^R" if name is None else name)

        state_map = {}
        for state in standard.states:
            state_map[state] = new.add_states(old_state=state)

        # 终止状态的输出改写成"读ε、写该输出"的ε-转移，反转后它成为开头的一部分
        start_states = []
        for state, words in standard.final_outputs.items():
            for out_word in words:
                target = new.add_states(old_state=state)
                new.add_trans((target, new.eps_in),
                              (state_map[state],
                               reverse_word(out_word, standard.out_charas,
                                            standard.out_word_type)))
                start_states.append(target)

        # 反转每条转变（输出词也要反转）
        for (state, chara), targets in standard.trans_map.items():
            for next_state, out_word in targets:
                new.add_trans((state_map[next_state], chara),
                              (state_map[state],
                               reverse_word(out_word, standard.out_charas,
                                            standard.out_word_type)))

        # 初始状态与终止状态互换
        new.init_states = set(start_states)
        new.final_outputs = {state_map[state]: {new.empty_out}
                             for state in standard.init_states}

        new.remove_unreachable_states()

        return new.to_standard(name=new.name)

    '''↓↓复合：↓↓'''

    def moves_on_word(self, state, word, max_num=MAX_STATE_NUM):
        """从状态state读入一个词后得到的(状态, 输出词)列表（要求没有ε-转移）"""

        symbols = self.split_in_word(word)

        results = []
        stack = [(state, self.empty_out, 0)]

        while stack:
            now, out, pos = stack.pop()

            if pos == len(symbols):
                results.append((now, out))
                if len(results) > max_num:
                    raise OverflowError("复合时状态数过多")
                continue

            symbol = symbols[pos]
            for next_state, out_word in self.trans_map.get((now, symbol), ()):
                stack.append((next_state, out + out_word, pos + 1))

        return results

    def _outgoing(self):
        """{状态: [(输入字符, 下一状态, 输出词)]}"""
        outgoing = {}
        for (state, chara), targets in self.trans_map.items():
            for next_state, out in targets:
                outgoing.setdefault(state, []).append((chara, next_state, out))
        return outgoing

    def compose_ft(self, second, name=None):
        """self @ second：先施加self，再施加second，得到新的ft。

        拼接处的字符表取交集（self的输出字符表 ∩ second的输入字符表）。
        """

        first = self.to_standard()
        second = second.to_standard()

        # 统一拼接处的字符表格式：把second的输入侧转换成first的输出格式
        if first.out_word_type is not second.in_word_type:
            second = second.convert_in_charas(first.out_word_type)

        second_in = set(second.in_charas)

        # 拼接处的字符表取交集
        joint = {chara for chara in first.out_charas if chara in second_in}

        # first中输出含拼接处以外字符的转变无法被second匹配，直接删掉
        first = first.copy()
        for key in list(first.trans_map.keys()):
            targets = {(next_state, out) for next_state, out in first.trans_map[key]
                       if word_symbols_in(out, joint, first.out_word_type)}
            if targets:
                first.trans_map[key] = targets
            else:
                del first.trans_map[key]

        both_dft = isinstance(self, dft) and isinstance(second, dft)

        new = (dft if both_dft else nft)(
            in_charas=list(first.in_charas),
            out_charas=list(second.out_charas),
            name=(f"({self.name}@{second.name})" if name is None else name))

        first_outgoing = first._outgoing()

        start_pairs = [(i1, i2) for i1 in first.init_states for i2 in second.init_states]
        state_index = {}
        queue = deque()

        for pair in start_pairs:
            if pair not in state_index:
                state_index[pair] = new.add_states(old_state=pair)
                queue.append(pair)
        new.init_states = {state_index[pair] for pair in start_pairs}

        while queue:
            pair = queue.popleft()
            state1, state2 = pair

            # 转变：first读入一个字符并输出一个词，second读入这个词
            for chara, mid_state, out_word in first_outgoing.get(state1, ()):
                for end_state, second_out in second.moves_on_word(state2, out_word):
                    next_pair = (mid_state, end_state)

                    if next_pair not in state_index:
                        if len(new.states) > new.max_state_num:
                            raise OverflowError("复合时状态数过多")
                        state_index[next_pair] = new.add_states(old_state=next_pair)
                        queue.append(next_pair)

                    new.add_trans((state_index[pair], chara),
                                  (state_index[next_pair], second_out))

            # 终止状态：first的终止输出要由second读完并终止
            for out_word in first.final_outputs.get(state1, ()):
                for end_state, second_out in second.moves_on_word(state2, out_word):
                    for final_out in second.final_outputs.get(end_state, ()):
                        new.add_final(state_index[pair], second_out + final_out)

        new.remove_unreachable_states()

        return new.to_standard(name=new.name)

    def __rmatmul__(self, other):
        """fa @ ft：把语言输入本转换器，得到其象的fa"""

        if isinstance(other, nfa):
            return self.compose_fa(other)

        return NotImplemented

    def compose_fa(self, fa, name=None):
        """fa @ self：fa接受的语言在self下的象，得到新的fa。

        拼接处的字符表取交集（fa的字符表 ∩ self的输入字符表）。
        """

        standard = self.to_standard()

        # 统一fa的字符表格式
        if standard.in_word_type is not fa.word_type:
            fa = fa.convert_charas(standard.in_word_type)

        fa_charas = set(fa.charas)

        # 只用两者共有的字符
        ft = standard.copy()
        for key in list(ft.trans_map.keys()):
            if len(key[1]) > 0 and key[1] not in fa_charas:
                del ft.trans_map[key]

        ft_outgoing = ft._outgoing()

        state_index = {}
        states = []
        trans = {}
        next_index = [0]

        def new_state():
            state = next_index[0]
            next_index[0] += 1
            states.append(state)
            return state

        def state_of(pair, queue=None):
            if pair not in state_index:
                state_index[pair] = new_state()
                if queue is not None:
                    queue.append(pair)
            return state_index[pair]

        def add_output_path(src, out_word, target):
            """从src读入输出词out_word并到达target（必要时拆成链）"""
            symbols = standard.split_out_word(out_word)
            if not symbols:
                trans.setdefault((src, standard.empty_out), set()).add(target)
                return
            now = src
            for i, symbol in enumerate(symbols):
                if i == len(symbols) - 1:
                    trans.setdefault((now, symbol), set()).add(target)
                else:
                    middle = new_state()
                    trans.setdefault((now, symbol), set()).add(middle)
                    now = middle

        init_pairs = [(i_fa, i_ft) for i_fa in fa.init_states for i_ft in ft.init_states]
        queue = deque()

        for pair in init_pairs:
            state_of(pair, queue)

        init_states = [state_index[pair] for pair in init_pairs]
        final_states = set()

        while queue:
            pair = queue.popleft()
            state_fa, state_ft = pair
            src = state_index[pair]

            # fa的ε-转移
            for next_fa in fa.trans_map.get((state_fa, fa.empty_word), ()):
                next_pair = (next_fa, state_ft)
                target = state_of(next_pair, queue)
                trans.setdefault((src, standard.empty_out), set()).add(target)

            # ft的ε-转移（在fa不读字符的情况下走）
            for chara, next_ft, out_word in ft_outgoing.get(state_ft, ()):
                if len(chara) > 0:
                    continue
                next_pair = (state_fa, next_ft)
                target = state_of(next_pair, queue)
                add_output_path(src, out_word, target)

            # fa读入字符a，ft同时读入a并输出词
            for (from_fa, chara), next_fa_states in fa.trans_map.items():
                if from_fa != state_fa or len(chara) == 0:
                    continue
                for next_fa in next_fa_states:
                    for out_chara, next_ft, out_word in ft_outgoing.get(state_ft, ()):
                        if out_chara != chara:
                            continue
                        next_pair = (next_fa, next_ft)
                        target = state_of(next_pair, queue)
                        add_output_path(src, out_word, target)

            # 终止状态：fa终止且ft终止（ft的终止输出追加在后面）
            if state_fa in fa.final_states and state_ft in ft.final_outputs:
                for final_out in ft.final_outputs[state_ft]:
                    target = new_state()
                    add_output_path(src, final_out, target)
                    final_states.add(target)

        return fa_from_graph(trans, standard.out_charas, states, init_states,
                              final_states, standard.empty_out,
                              name=(f"{self.name}({fa.name})" if name is None else name))

    def restrict_domain(self, fa, name=None):
        """把定义域限制在fa接受的语言内"""

        ft = self.to_nft()

        if ft.in_word_type is not fa.word_type:
            fa = fa.convert_charas(ft.in_word_type)

        ft_outgoing = ft._outgoing()

        init_pairs = [(i_ft, i_fa) for i_ft in ft.init_states for i_fa in fa.init_states]

        new = nft(in_charas=list(ft.in_charas),
                  out_charas=list(ft.out_charas),
                  name=f"({self.name}|{fa.name})" if name is None else name)
        index_of = {}
        queue = deque()

        for pair in init_pairs:
            index_of[pair] = new.add_states(old_state=pair[0])
            queue.append(pair)
        new.init_states = {index_of[pair] for pair in init_pairs}

        while queue:
            pair = queue.popleft()
            state_ft, state_fa = pair
            src = index_of[pair]

            for chara, next_ft, out_word in ft_outgoing.get(state_ft, ()):

                if len(chara) == 0:
                    # ε-转移：fa状态不变
                    fa_states = {state_fa}
                else:
                    fa_states = fa.trans_map.get((state_fa, chara), ())

                for next_fa in fa_states:
                    next_pair = (next_ft, next_fa)
                    if next_pair not in index_of:
                        index_of[next_pair] = new.add_states(old_state=next_ft)
                        queue.append(next_pair)
                    new.add_trans((src, chara), (index_of[next_pair], out_word))

            if state_ft in ft.final_outputs and state_fa in fa.final_states:
                for out_word in ft.final_outputs[state_ft]:
                    new.add_final(src, out_word)

        new.remove_unreachable_states()

        return new.to_standard(name=new.name)

    def restrict_image(self, fa, name=None):
        """把值域限制在fa接受的语言内"""

        ft = self.to_standard()

        if ft.out_word_type is not fa.word_type:
            fa = fa.convert_charas(ft.out_word_type)

        ft_outgoing = ft._outgoing()

        init_pairs = [(i_ft, frozenset(fa.init_states)) for i_ft in ft.init_states]

        new = nft(in_charas=list(ft.in_charas),
                  out_charas=list(ft.out_charas),
                  name=f"({self.name}|{fa.name})" if name is None else name)
        index_of = {}
        queue = deque()

        for state_ft, fa_states in init_pairs:
            index_of[(state_ft, fa_states)] = new.add_states(old_state=state_ft)
            queue.append((state_ft, fa_states))
        new.init_states = {index_of[pair] for pair in init_pairs}

        while queue:
            pair = queue.popleft()
            state_ft, fa_states = pair
            src = index_of[pair]

            for chara, next_ft, out_word in ft_outgoing.get(state_ft, ()):
                next_fa_states = frozenset(
                    fa_move(fa, fa_states, out_word, fa.charas, fa.word_type))
                if not next_fa_states:
                    continue

                next_pair = (next_ft, next_fa_states)
                if next_pair not in index_of:
                    index_of[next_pair] = new.add_states(old_state=next_ft)
                    queue.append(next_pair)
                new.add_trans((src, chara), (index_of[next_pair], out_word))

            for out_word in ft.final_outputs.get(state_ft, ()):
                final_states = fa_move(fa, fa_states, out_word, fa.charas, fa.word_type)
                if final_states & fa.final_states:
                    new.add_final(src, out_word)

        new.remove_unreachable_states()

        return new.to_standard(name=new.name)

    '''↓↓编码成FA（用于借用FA的运算）：↓↓'''

    EPS_MARK = "ε"

    def encode(self, name=None):
        """把转换器编码成字符表为(输入字符, 输出字符)对的nfa。

        每条转变按输出词的字符数拆成一条链；输出词为空时用一个(输入, ε)的对。
        编码后可以用FA的交、差、补等运算，再用decode还原。
        """

        pairs = [(chara, out) for chara in list(self.in_charas) + [self.EPS_MARK]
                 for out in list(self.out_charas) + [self.EPS_MARK]]

        trans_map = {}
        states = list(self.states)
        final_states = set()
        counter = [0]

        def new_state():
            state = ("enc", counter[0])
            counter[0] += 1
            states.append(state)
            return state

        for (state, chara), targets in self.trans_map.items():
            in_chara = self.EPS_MARK if len(chara) == 0 else chara
            for next_state, out_word in targets:
                symbols = list(self.split_out_word(out_word))
                if not symbols:
                    symbols = [self.EPS_MARK]
                current = state
                for position, symbol in enumerate(symbols):
                    label = (in_chara if position == 0 else self.EPS_MARK, symbol)
                    if position == len(symbols) - 1:
                        trans_map.setdefault((current, label), set()).add(next_state)
                    else:
                        middle = new_state()
                        trans_map.setdefault((current, label), set()).add(middle)
                        current = middle

        for state, words in self.final_outputs.items():
            for out_word in words:
                symbols = list(self.split_out_word(out_word))
                if not symbols:
                    final_states.add(state)
                    continue
                current = state
                for position, symbol in enumerate(symbols):
                    label = (self.EPS_MARK, symbol)
                    if position == len(symbols) - 1:
                        end_state = new_state()
                        final_states.add(end_state)
                        trans_map.setdefault((current, label), set()).add(end_state)
                    else:
                        middle = new_state()
                        trans_map.setdefault((current, label), set()).add(middle)
                        current = middle

        return nfa(trans_map=trans_map, charas=pairs, states=states,
                   init_states=set(self.init_states), final_states=final_states,
                   name=f"enc({self.name})" if name is None else name)

    @classmethod
    def decode(cls, fa, name=None):
        """把encode得到的nfa还原成nft"""

        in_charas = []
        out_charas = []
        for pair in fa.charas:
            chara, out = pair
            if chara != cls.EPS_MARK and chara not in in_charas:
                in_charas.append(chara)
            if out != cls.EPS_MARK and out not in out_charas:
                out_charas.append(out)

        in_type = word_type_of(in_charas)
        out_type = word_type_of(out_charas)
        eps_in = "" if in_type is str else ()
        eps_out = "" if out_type is str else ()

        trans_map = {}
        for (state, pair), next_states in fa.trans_map.items():
            chara, out = pair
            in_chara = eps_in if chara == cls.EPS_MARK else chara
            out_word = eps_out if out == cls.EPS_MARK else (
                out if out_type is str else (out,))
            for next_state in next_states:
                trans_map.setdefault((state, in_chara), set()).add((next_state, out_word))

        return cls(trans_map=trans_map, in_charas=in_charas, out_charas=out_charas,
                   states=list(fa.states), init_states=set(fa.init_states),
                   final_outputs={state: {eps_out} for state in fa.final_states},
                   name=(f"dec({fa.name})" if name is None else name))

    def tag_charas(self, tag, name=None):
        """把输入与输出字符都换成(tag, 字符)（用于不交并）"""

        new_trans_map = {}
        for (state, chara), targets in self.trans_map.items():
            new_chara = chara if len(chara) == 0 else (tag, chara)
            new_trans_map[(state, new_chara)] = {
                (next_state, convert_word(out, tuple) if len(out) else ())
                for next_state, out in targets}
        # 输出的词要整体转换成tuple格式
        new_trans_map = {}
        for (state, chara), targets in self.trans_map.items():
            new_chara = chara if len(chara) == 0 else (tag, chara)
            new_trans_map[(state, new_chara)] = {
                (next_state, tuple((tag, symbol) for symbol in self.split_out_word(out)))
                for next_state, out in targets}

        return nft(trans_map=new_trans_map,
                   in_charas=[(tag, chara) for chara in self.in_charas],
                   out_charas=[(tag, chara) for chara in self.out_charas],
                   states=list(self.states), init_states=set(self.init_states),
                   final_outputs={state: {tuple((tag, symbol) for symbol in
                                                self.split_out_word(out))
                                          for out in words}
                                  for state, words in self.final_outputs.items()},
                   name=self.name if name is None else name,
                   max_state_num=self.max_state_num)

    def disjoint_union(self, other):
        """不交并：输入与输出字符表都加上不同的标记使两者不交，再取并（用 + 运算符调用）"""

        if not isinstance(other, nft):
            return NotImplemented

        new = self.tag_charas("A") | other.tag_charas("B")
        new.name = f"({self.name}+{other.name})"

        return new

    def intersection(self, other):
        """交：两个正则转换的交（借用FA的运算：编码→交→解码）（用 & 运算符调用）"""

        if not isinstance(other, nft):
            return NotImplemented

        first, second = self.align_with(other)

        encoded = first.encode() & second.encode()
        new = nft.decode(encoded, name=f"({self.name}&{other.name})")

        return new

    def __sub__(self, other):
        """差：R1 - R2（借用FA的运算）"""

        if not isinstance(other, nft):
            return NotImplemented

        first, second = self.align_with(other)

        encoded = first.encode() - second.encode()
        new = nft.decode(encoded, name=f"({self.name}-{other.name})")

        return new

    def __neg__(self):
        """补：Σ*×Γ* - R（借用FA的运算）"""

        encoded = self.encode()
        universal = nfa.words_acceptor([])  # 空语言，下面换成全语言
        universal.charas = list(encoded.charas)
        for state in list(universal.states):
            pass

        # 全语言：单个状态、自环
        universal = nfa(trans_map={(0, pair): {0} for pair in encoded.charas},
                        charas=list(encoded.charas), states=[0],
                        init_states={0}, final_states={0},
                        name="universal")

        new = nft.decode(universal - encoded, name=f"-{self.name}")

        return new

    def cartesian_product(self, other):
        """笛卡尔积：关系上不易定义（词对会变成四元组），此处未实现（用 * 运算符调用）"""

        if not isinstance(other, nft):
            return NotImplemented

        raise NotImplementedError(
            "正则转换的笛卡尔积不是正则转换（词对会变成四元组），未实现")

    def __add__(self, other):
        """不交并"""
        return self.disjoint_union(other)

    def __mul__(self, other):
        """笛卡尔积"""
        return self.cartesian_product(other)

    def __or__(self, other):
        """并"""
        return self.union(other)

    def __and__(self, other):
        """交"""
        return self.intersection(other)

    def __truediv__(self, other):
        """右商：转换器上不易定义，此处未实现"""

        if not isinstance(other, nft):
            return NotImplemented

        raise NotImplementedError("正则转换的右商未实现")

    def __mod__(self, other):
        """A % B = A - ((A / B) @ B)：转换器上未实现"""

        if not isinstance(other, nft):
            return NotImplemented

        raise NotImplementedError("正则转换的%运算未实现")

    '''↓↓确定化：↓↓'''

    def determinize(self, max_state_num=None, name=None):
        """确定化（仅当转换可确定化时）。

        使用子集构造并推迟输出：状态是{(状态, 尚未输出的输出词)}的集合，
        对每个输入字符取所有可能输出词的最长公共前缀作为该转变的输出。
        """

        if max_state_num is None:
            max_state_num = self.max_state_num

        standard = self.to_standard()

        if standard.is_deterministic():
            # 已经是确定性的：尽量给出dft
            try:
                return dft(trans_map={key: {target for target in targets}
                                      for key, targets in standard.trans_map.items()},
                           in_charas=list(standard.in_charas),
                           out_charas=list(standard.out_charas),
                           states=list(standard.states),
                           init_states=set(standard.init_states),
                           final_outputs={state: set(words)
                                          for state, words in standard.final_outputs.items()},
                           name=f"det({self.name})" if name is None else name,
                           max_state_num=self.max_state_num)
            except ValueError:
                return standard

        start = frozenset((state, standard.empty_out) for state in standard.init_states)

        state_index = {start: 0}
        states = [0]
        queue = deque([start])
        trans_map = {}
        final_outputs = {}
        next_index = 1

        while queue:
            subset = queue.popleft()
            index = state_index[subset]

            # 终止状态：子集中所有状态都终止，且输出完全一致
            if all(state in standard.final_outputs for state, remainder in subset):
                outputs = set()
                for state, remainder in subset:
                    for final_word in standard.final_outputs[state]:
                        outputs.add(remainder + final_word)
                if len(outputs) == 1:
                    final_outputs[index] = {outputs.pop()}
                else:
                    raise NotImplementedError("该转换不能确定化（终止状态的输出不唯一）")

            # 对每个输入字符
            for chara in standard.in_charas:
                moved = []
                for state, remainder in subset:
                    for next_state, out_word in standard.trans_map.get((state, chara), ()):
                        moved.append((next_state, remainder + out_word))

                if not moved:
                    continue

                # 取所有输出词的最长公共前缀
                words = [word for state, word in moved]
                lcp = words[0]
                for word in words[1:]:
                    length = 0
                    while (length < min(len(lcp), len(word))
                           and lcp[length] == word[length]):
                        length += 1
                    lcp = lcp[:length]

                next_subset = frozenset(
                    (state, word[len(lcp):]) for state, word in moved)

                if next_subset not in state_index:
                    if next_index > max_state_num:
                        raise OverflowError("确定化时状态数过多（该转换可能不可确定化）")
                    state_index[next_subset] = next_index
                    states.append(next_index)
                    queue.append(next_subset)
                    next_index += 1

                trans_map[(index, chara)] = {(state_index[next_subset], lcp)}

        return dft(trans_map=trans_map,
                   in_charas=list(standard.in_charas),
                   out_charas=list(standard.out_charas),
                   states=states,
                   init_states={0},
                   final_outputs={state: words for state, words in final_outputs.items()},
                   name=f"det({self.name})" if name is None else name,
                   max_state_num=self.max_state_num)

    '''↓↓基本的转换：↓↓'''

    @classmethod
    def identity(cls, charas=None, in_charas=None, out_charas=None, name="id"):
        """恒等转换{(w, w)}。charas给出时输入与输出字符表相同。"""

        if charas is not None:
            in_charas = list(charas)
            out_charas = list(charas)
        else:
            in_charas = list(in_charas)
            out_charas = list(out_charas)

        in_type = word_type_of(in_charas)
        out_type = word_type_of(out_charas)

        trans_map = {}
        for chara in in_charas:
            if chara in out_charas:
                trans_map[(0, chara)] = {(0, convert_word(chara, out_type))}

        return cls(trans_map=trans_map, in_charas=in_charas, out_charas=out_charas,
                   states=[0], init_states={0},
                   final_outputs={0: {empty_word_of(out_type)}}, name=name)

    @classmethod
    def from_fa(cls, fa, in_charas=None, out_charas=None, name=None):
        """由一个fa构造恒等转换（把语言中的词原样输出）"""

        fa = fa.to_nfa() if hasattr(fa, "to_nfa") else fa

        if in_charas is None:
            in_charas = list(fa.charas)
        in_charas = list(in_charas)

        if out_charas is None:
            out_charas = list(fa.charas)
        out_charas = list(out_charas)

        in_type = word_type_of(in_charas)
        out_type = word_type_of(out_charas)

        trans_map = {}
        for (state, chara), next_states in fa.trans_map.items():
            if type(chara) is not in_type:
                chara = convert_word(chara, in_type)
            for next_state in next_states:
                trans_map.setdefault((state, chara), set()).add(
                    (next_state, convert_word(chara, out_type)))

        return cls(trans_map=trans_map, in_charas=in_charas, out_charas=out_charas,
                   states=list(fa.states), init_states=set(fa.init_states),
                   final_outputs={state: {empty_word_of(out_type)}
                                  for state in fa.final_states},
                   name=(f"id({fa.name})" if name is None else name))


class dft(nft):
    """确定性有限状态转换器（nft的子类）。

    没有ε-转移、初始状态唯一、每个(状态, 输入字符)最多一个转变、
    每个终止状态最多一个输出词。
    """

    def __init__(self, trans_map: dict | list = None, in_charas: str | list = None,
                 out_charas: str | list = None, states: str | list = None,
                 init_states: str | set = None, final_outputs=None, name="D",
                 max_state_num=MAX_STATE_NUM):

        super().__init__(trans_map, in_charas, out_charas, states, init_states,
                         final_outputs, name, max_state_num)

        for (state, chara), targets in self.trans_map.items():
            if len(chara) == 0:
                raise ValueError(f"dft不允许ε-转移：{state}·ε")
            if len(targets) > 1:
                raise ValueError(f"dft的转变{state}·{chara}有多个下一状态：{targets}")

        if len(self.init_states) > 1:
            raise ValueError(f"dft只能有一个初始状态：{self.init_states}")

        for state, words in self.final_outputs.items():
            if len(words) > 1:
                raise ValueError(f"dft的终止状态{state}只能有一个输出词：{words}")

    def next_trans(self, state, chara):
        """读取一个字符后的(下一状态, 输出词)，不存在时返回None"""

        targets = self.trans_map.get((state, chara))
        if not targets:
            return None
        return next(target for target in targets)

    def final_word(self, state):
        """终止状态的输出词（不是终止状态时返回None）"""

        words = self.final_outputs.get(state)
        if not words:
            return None
        return next(iter(words))

    def images_of_word(self, word, max_num=1000):
        """一个输入词的象（确定性转换至多一个输出词）"""

        word = self.to_local_word(word)
        symbols = self.split_in_word(word)

        state = next(iter(self.init_states))
        out = self.empty_out

        for symbol in symbols:
            now = self.next_trans(state, symbol)
            if now is None:
                return set()
            state, out_word = now
            out = out + out_word

        final_word = self.final_word(state)
        if final_word is None:
            return set()

        return {out + final_word}

    def translate(self, word):
        """一个输入词的象（不存在时返回None）"""

        images = self.images_of_word(word)
        if not images:
            return None
        return next(iter(images))

    def determinize(self, max_state_num=None, name=None):
        """dft已经是确定性的，直接返回副本"""

        return self.copy(name=name)

    def add_trans(self, trans, target=None):
        """添加转变（要求仍是确定性的）"""

        if target is not None:
            trans = (trans, target)

        if (type(trans) is tuple and len(trans) == 2
                and type(trans[0]) is tuple and type(trans[1]) is tuple):
            key, next_target = trans
            next_state, out_word = next_target
            out_word = self.to_local_out_word(out_word)

            if len(key[1]) == 0:
                raise ValueError(f"dft不允许ε-转移：{key}")

            old = self.trans_map.get(key)
            if old is not None and (next_state, out_word) not in old:
                raise ValueError(f"dft的转变冲突：{key}已有{old}")

            self.trans_map[key] = {(next_state, out_word)}
        else:
            if type(trans) is str:
                raise ValueError(f"无法识别的转变：{trans!r}")
            for one_trans in trans:
                self.add_trans(one_trans)


def compose(first, second):
    """复合运算的统一入口（与@一致）"""

    if isinstance(first, nft) and isinstance(second, nft):
        return first.compose_ft(second)
    if isinstance(first, nft) and isinstance(second, nfa):
        return first.restrict_image(second)
    if isinstance(first, nfa) and isinstance(second, nft):
        return second.compose_fa(first)
    raise TypeError(f"无法复合{type(first).__name__}与{type(second).__name__}")
