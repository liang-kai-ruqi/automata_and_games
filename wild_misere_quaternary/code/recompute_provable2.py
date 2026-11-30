"""
recompute_provable2.py：按更正后的判据重分类 8 位 quaternary 游戏。
类别（严格证明商无限）：
  A = 0.3102 型：2 堆结局 f(|y-x| mod p)（对角周期，深度 2）。
  B = 0.331012 型：o(h,h)=P 且 o(h+p,h)=N（最大野生，深度 2）。
  C = 0.3122/0.3123 型：某切片 (c,d) 使 o(c,d,h,h) != o(c,d,h+1,h)（深度 3）。
  其余野生 = wild（仅数值）。
对每个游戏记录：类别、深度、见证（p 或切片 (c,d)）。
"""
import sys
sys.setrecursionlimit(1000000)

from gen_quaternary_images import (digits_to_rules, make_outcome,
                                   is_diagonal_periodic)


def canon(G):
    return tuple(sorted(G, reverse=True))


def load():
    wild, cand = [], []
    mode = None
    with open("wild_quaternary_8digit_new.txt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("7-8 位确证野生"):
                mode = 'wild'; continue
            if line.startswith("7-8 位候选"):
                mode = 'cand'; continue
            if not line:
                continue
            (wild if mode == 'wild' else cand).append(line)
    return wild, cand


def classify(code):
    digits = [int(ch) for ch in code[2:]]
    rm, sub = digits_to_rules(digits)
    out = make_outcome(rm, sub)
    # A：2 堆对角周期
    for p in range(1, 13):
        if is_diagonal_periodic(out, p):
            return 'A', 2, ('diag', p)
    # B：2 堆对角 P + 非对角 N
    if all(out((h, h)) == 0 for h in range(3, 40)):
        for p in sorted(sub):
            if p >= 1 and all(out((h + p, h)) == 1 for h in range(3, 40 - p)):
                return 'B', 2, ('diagP', p)
    # C：某切片 (c,d) 对角 != 超对角（任一方向）
    for c in range(1, 7):
        for d in range(1, 7):
            ok = True
            for h in range(10, 41):
                if out(canon((c, d, h, h))) == out(canon((c, d, h + 1, h))):
                    ok = False; break
            if ok:
                return 'C', 3, ('slice', (c, d))
    return 'wild', None, None


def main():
    wild, cand = load()
    print(f"加载：野生 {len(wild)}，候选 {len(cand)}")
    buckets = {'A': [], 'B': [], 'C': [], 'wild': []}
    detail = {}
    for i, code in enumerate(wild):
        cls, depth, wit = classify(code)
        buckets[cls].append(code)
        detail[code] = (cls, depth, wit)
        if (i + 1) % 2000 == 0:
            print(f"  进度 {i+1}/{len(wild)}: A={len(buckets['A'])} "
                  f"B={len(buckets['B'])} C={len(buckets['C'])} wild={len(buckets['wild'])}",
                  flush=True)
    print("\n分类汇总:")
    for k in ['A', 'B', 'C', 'wild']:
        print(f"  {k}: {len(buckets[k])}")
    print(f"  候选: {len(cand)}")

    with open("wild_quaternary_classified2.txt", "w", encoding="utf-8") as f:
        f.write("# 8 位 quaternary 游戏分类（按更正后判据）\n")
        f.write("# A = 2堆对角周期 f(|y-x| mod p)（深度2）\n")
        f.write("# B = 2堆对角P+非对角N o(h,h)=P, o(h+p,h)=N（深度2）\n")
        f.write("# C = 切片(c,d)对角!=超对角 o(c,d,h,h)!=o(c,d,h+1,h)（深度3）\n")
        f.write("# wild = 仅数值野生；cand = 候选\n\n")
        for k in ['A', 'B', 'C', 'wild']:
            f.write(f"# {k}: {len(buckets[k])}\n")
            for c in buckets[k]:
                cls, depth, wit = detail[c]
                wit_s = f"{wit[0]}{wit[1]}" if wit else "-"
                f.write(f"{c} depth={depth} {wit_s}\n")
            f.write("\n")
        f.write(f"# cand: {len(cand)}\n")
        for c in cand:
            f.write(c + "\n")
    print("已保存 wild_quaternary_classified2.txt")


if __name__ == "__main__":
    main()
