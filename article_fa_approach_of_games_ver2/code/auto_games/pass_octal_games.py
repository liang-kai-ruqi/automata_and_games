"""Octal games with a single shared pass.

A position is an ox-word body prefixed by a digit tag (the number of
remaining passes):

* ``1`` -- one pass is still available;
* ``0`` -- no pass remains.

An ordinary octal move preserves the tag.  A pass move changes ``1`` to
``0`` and leaves the heaps unchanged.  A pass is allowed only if the
current position has at least one ordinary octal move; in particular it is
forbidden at every terminal position, including non-empty terminal
positions.
"""
from FA import nfa

from auto_games.octal_games import (D_TO_HEAPNUMS, get_next_heaps,
                                    octal_game, enum_multiheap)
from auto_games import mex


class pass_octal_game(octal_game):
    """Octal game with a single shared pass (normal SG by default)."""

    def __init__(self, code="0.137", terminal_sg=0, name=None):
        self.tags = ["1", "0"]
        """1 = one pass remaining, 0 = no pass remaining."""

        self.legal_tooks = {tag: [set() for _ in range(4)]
                            for tag in self.tags}
        self.max_heap = None
        super(octal_game, self).__init__(
            charas=["1", "0", "x", "o"],
            terminal_sg=terminal_sg,
            name=name if name is None else name,
        )
        self.renew_rule(code)

    def renew_rule(self, code):
        code = self._normalize_code(code)
        self.code = code
        d_list = [c for c in code if c in D_TO_HEAPNUMS]
        for tag in self.tags:
            self.legal_tooks[tag] = [set() for _ in range(4)]
            for took, d in enumerate(d_list):
                for heap_num in D_TO_HEAPNUMS[d]:
                    self.legal_tooks[tag][heap_num].add(took)

    def describe(self):
        return (f"pass-octal {self.code} "
                f"(terminal_sg={self.terminal_sg}); "
                f"ordinary moves keep tag, 1 -> 0 is allowed only at "
                f"nonterminal positions")

    # ---------------- positions and FA-level moves ----------------

    def get_positions_body_fa(self):
        x_ = nfa.words_acceptor("x", charas=list(self.charas))
        any_ = nfa.words_acceptor(["x", "o"], charas=list(self.charas)) @ "*"
        return x_ | (x_ @ any_ @ x_)

    def get_positions_fa(self):
        tag_ = nfa.words_acceptor(self.tags, charas=list(self.charas))
        return tag_ @ self.get_positions_body_fa()

    def _ordinary_movable_body_fa(self):
        """Bodies with at least one ordinary octal move."""
        body = self.get_positions_body_fa()
        # reverse rewrites map a valid target body to its ordinary predecessors
        pre = body.comp_rewrite(self.to_rewrite("1", reverse=True))
        return body & pre

    def next_fa(self, fa):
        pieces = []
        body_all = self.get_positions_body_fa()
        movable = self._ordinary_movable_body_fa()
        for tag in self.tags:
            src = fa.left_quot([tag])
            moved = src.comp_rewrite(self.to_rewrite([tag]))
            moved = moved & body_all
            pieces.append(nfa.words_acceptor([tag], charas=list(self.charas))
                          @ moved)
        # pass: source 1 nonterminal, target 0 with the same body
        src_one = fa.left_quot(["1"])
        pass_bodies = src_one & movable
        pieces.append(nfa.words_acceptor(["0"], charas=list(self.charas))
                      @ pass_bodies)
        result = pieces[0]
        for piece in pieces[1:]:
            result = result | piece
        return result

    def prev_fa(self, fa):
        pieces = []
        body_all = self.get_positions_body_fa()
        movable = self._ordinary_movable_body_fa()
        for tag in self.tags:
            target = fa.left_quot([tag])
            pre = target.comp_rewrite(self.to_rewrite([tag], reverse=True))
            pre = pre & body_all
            pieces.append(nfa.words_acceptor([tag], charas=list(self.charas))
                          @ pre)
        # predecessor under the pass move: target is 0 with same body;
        # source is 1 and must be nonterminal.
        target_zero = fa.left_quot(["0"])
        pass_sources = target_zero & movable
        pieces.append(nfa.words_acceptor(["1"], charas=list(self.charas))
                      @ pass_sources)
        result = pieces[0]
        for piece in pieces[1:]:
            result = result | piece
        return result

    # ---------------- ox-word API ----------------

    def is_legal_word(self, word):
        if isinstance(word, tuple):
            return True
        if not word or word[0] not in self.tags:
            return False
        body = word[1:]
        return (body.startswith("x") and body.endswith("x")
                and all(c == "x" or c == "o" for c in body))

    def is_extendable_prefix(self, word):
        if isinstance(word, tuple):
            return True
        if not word:
            return True
        if word[0] not in self.tags:
            return False
        return len(word) == 1 or word[1] == "x"

    def extension_charas(self):
        return ["x", "o"]

    def seed_prefixes(self):
        return ["1", "0"]

    def standardize(self, word):
        if isinstance(word, str):
            tag = word[:1]
            body = tuple(len(o) for o in word[1:].split("x") if o)
            word = (tag, body)
        tag, body = word
        body = tuple(sorted(h for h in body if h > 0))
        return (tag, body)

    def standardize_prefix(self, prefix):
        if "x" not in prefix:
            return prefix
        tag = prefix[0]
        serie = [len(o) for o in prefix[1:].split("x")]
        tail = serie[-1]
        closed = tuple(sorted(h for h in serie[:-1] if h > 0))
        return f"{tag}{closed}|{tail}"

    def enum_standard_suffixes(self, max_size):
        seen = set()
        for multiheap in enum_multiheap(max_size, min_heap=1):
            for head in range(max_size - sum(multiheap) - len(multiheap)):
                suffix = (head * "o" + "x"
                          + "x".join("o" * heap for heap in multiheap) + "x")
                if suffix not in seen:
                    seen.add(suffix)
                    yield suffix

    # ---------------- recursive SG ----------------

    def get_next_words(self, word):
        """Yield ordinary successors and, if legal, the single pass move."""
        tag, body = word
        nxt = []
        for i, heap in enumerate(body):
            for next_heaps in get_next_heaps(heap, self.legal_tooks[tag]):
                nxt.append((tag, body[:i] + next_heaps + body[i + 1:]))
        for nw in nxt:
            yield nw
        # A pass is legal only if an ordinary move exists.
        if tag == "1" and nxt:
            yield ("0", body)

    def calcul_sg(self, word):
        tag, body = word
        if tag == "0" and self.terminal_sg == 0:
            # After the pass has been used this is the ordinary octal game.
            if len(body) == 0:
                return 0
            if len(body) >= 2:
                result = 0
                for heap in body:
                    result ^= self.get_sg(("0", (heap,)))
                return result
        next_sg_set = {self.get_sg(nw) for nw in self.get_next_words(word)}
        if not next_sg_set:
            return self.terminal_sg
        return mex(next_sg_set)

    @staticmethod
    def enum_games(return_indexes=True, reverse=False,
                   form="0.xxx|4.xx", terminal_sg=0):
        """Enumerate pass-octal games in the same code range as octal_game."""
        if form not in ("0.xxx", "0.xxx|4.xx"):
            raise NotImplementedError
        total = 8 ** 3 + (8 ** 2 if "|4.xx" in form else 0)
        indices = range(total - 1, -1, -1) if reverse else range(total)
        for index in indices:
            code = (f"0.{index // 64 % 8}{index // 8 % 8}{index % 8}"
                    if index < 8 ** 3 else f"4.{index // 8 % 8}{index % 8}")
            game = pass_octal_game(code, terminal_sg=terminal_sg)
            if return_indexes:
                yield (index % 8, index // 8), game
            else:
                yield game


__all__ = ["pass_octal_game"]
