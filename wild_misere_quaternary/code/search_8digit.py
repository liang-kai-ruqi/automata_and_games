"""
search_8digit.py：把四进制 octal 游戏的野生搜索扩展到 8 位（d1..d8，归一化）。
后台运行，每 500 个游戏报告进度。
"""
import sys
sys.setrecursionlimit(1000000)
import time

from search_all_quaternary import (canon, normalize_code, build_witnesses,
                                   find_period)
from gen_quaternary_images import digits_to_rules, make_outcome, find_family_structured


def enum_all_8():
    seen = set()
    for d1 in range(4):
        for d2 in range(4):
            for d3 in range(4):
                for d4 in range(4):
                    for d5 in range(4):
                        for d6 in range(4):
                            for d7 in range(4):
                                for d8 in range(4):
                                    d = normalize_code([d1, d2, d3, d4, d5, d6, d7, d8])
                                    if not d:      # 全 0：空游戏，跳过
                                        continue
                                    code = "0." + "".join(str(x) for x in d)
                                    if code not in seen:
                                        seen.add(code)
                                        yield code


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
    t0 = time.time()
    for code in enum_all_8():
        total += 1
        res, fam = is_wild(code)
        if res is True:
            wild.append(code)
        elif res is None:
            cand.append(code)
        if total % 500 == 0:
            dt = time.time() - t0
            rate = total / dt
            print(f"[{dt:.0f}s] 已处理 {total}，野生 {len(wild)}，候选 {len(cand)}，"
                  f"速率 {rate:.1f}/s", flush=True)

    print(f"\n8 位搜索完成：总数 {total}，确证野生 {len(wild)}，候选 {len(cand)}")

    # 只保存新增的（长度 > 6 的）野生游戏
    with open("wild_quaternary_8digit_new.txt", "w", encoding="utf-8") as f:
        f.write(f"7-8 位确证野生: {sum(1 for c in wild if len(c) - 2 > 6)}\n")
        for c in sorted(wild):
            if len(c) - 2 > 6:
                f.write(c + "\n")
        f.write(f"\n7-8 位候选: {sum(1 for c in cand if len(c) - 2 > 6)}\n")
        for c in sorted(cand):
            if len(c) - 2 > 6:
                f.write(c + "\n")
    print("已保存 wild_quaternary_8digit_new.txt")


if __name__ == "__main__":
    main()
