"""
search_all_quaternary.py：搜索全部四进制 octal 游戏（4/5/6 位，归一化去重），
用修复后的 find_period（要求足够长的尾巴）检测野生性。
"""
import sys
sys.setrecursionlimit(1000000)

from gen_quaternary_images import (digits_to_rules, make_outcome,
                                   find_family_structured)


def canon(G):
    return tuple(sorted(G, reverse=True))


def normalize_code(digits):
    """去掉末尾的 0，返回规范化后的数字列表。"""
    d = list(digits)
    while d and d[-1] == 0:
        d.pop()
    return d


def enum_all():
    """枚举 d1..d6∈{0,1,2,3}，规范化去重。"""
    seen = set()
    for d1 in range(4):
        for d2 in range(4):
            for d3 in range(4):
                for d4 in range(4):
                    for d5 in range(4):
                        for d6 in range(4):
                            d = normalize_code([d1, d2, d3, d4, d5, d6])
                            if not d:      # 全 0：空游戏，跳过
                                continue
                            code = "0." + "".join(str(x) for x in d)
                            if code not in seen:
                                seen.add(code)
                                yield code


def build_witnesses(N):
    W = set()
    for k in range(1, N + 1):
        W.add((k,))
    for a in [1, 2, 3]:
        for k in range(1, N + 1):
            W.add(canon((a, k)))
    for k in range(1, N + 1):
        W.add((k, k))
    for a in [1, 2, 3]:
        for b in [1, 2, 3]:
            for k in range(1, N + 1):
                W.add(canon((a, b, k)))
    return sorted(W, key=lambda G: (len(G), sum(G), G))


def find_period(sigs, min_tail=15):
    N = len(sigs)
    for n in range(N):
        for m in range(n + 1, N):
            if sigs[n] == sigs[m]:
                p = m - n
                if N - p - n < min_tail:
                    continue
                ok = True
                for k in range(n, N - p):
                    if sigs[k] != sigs[k + p]:
                        ok = False; break
                if ok:
                    return (p, n)
    return None


def is_wild(code):
    digits = [int(ch) for ch in code[2:]]
    rm, sub = digits_to_rules(digits)
    out = make_outcome(rm, sub)
    N = 50
    witnesses = build_witnesses(N)
    sigs = [tuple(out(canon((n,) + X)) for X in witnesses) for n in range(1, N + 1)]
    if find_period(sigs) is not None:
        return False, None
    fam = find_family_structured(out)
    if fam is not None:
        return True, fam
    return None, None


def main():
    wild = []
    cand = []
    total = 0
    for code in enum_all():
        total += 1
        res, fam = is_wild(code)
        if res is True:
            wild.append((code, fam))
        elif res is None:
            cand.append(code)
        if total % 200 == 0:
            print(f"  已处理 {total}，野生 {len(wild)}，候选 {len(cand)}", flush=True)
    print(f"\n四进制游戏总数(归一化): {total}")
    print(f"确证野生: {len(wild)}")
    for code, fam in sorted(wild):
        fam_list, wit_list, p = fam
        depth = len(fam_list) if len(fam_list) > 1 else 1 + len(wit_list)
        fam_s = "(" + ",".join(str(e) for e in fam_list) + ")!=" + \
                "(" + ",".join(('h+%d' % p) if e == 'h' else str(e) for e in fam_list) + ")"
        wit_s = "(" + ",".join(str(e) for e in wit_list) + ")"
        print(f"  {code}: depth={depth}; {fam_s} via {wit_s}")
    print(f"\n候选(非周期但未找到族): {len(cand)}")
    for code in sorted(cand):
        print(f"  {code}")


if __name__ == "__main__":
    main()
