"""
recompute_provable.py：对 14805 个 7-8 位野生 quaternary 游戏重新分类，
新增"可证野生"类别：
  A = 0.3102 型：2 堆结局 f(|y-x| mod p)（对角线周期）。
  B = 0.331012 型：2 堆对角 P + 非对角 N（(h)!=(h+p)，干净归纳）。
  C = 0.3122 型：存在切片 (c,d) 使 o(c,d,h,h)=P 且 o(c,d,h+1,h)=N。
其余野生 = wild（数值野生）。
"""
import sys
sys.setrecursionlimit(1000000)

from gen_quaternary_images import (digits_to_rules, make_outcome,
                                   is_diagonal_periodic, provable_check)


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


def check_C(out, cdmax=6, hlo=10, hhi=40):
    """是否存在切片 (c,d)（c,d∈1..6）使 o(c,d,h,h)=P 且 o(c,d,h+1,h)=N。"""
    for c in range(1, cdmax + 1):
        for d in range(1, cdmax + 1):
            ok = True
            for h in range(hlo, hhi + 1):
                if out(canon((c, d, h, h))) != 0:
                    ok = False; break
                if out(canon((c, d, h + 1, h))) != 1:
                    ok = False; break
            if ok:
                return (c, d)
    return None


def classify(code):
    digits = [int(ch) for ch in code[2:]]
    rm, sub = digits_to_rules(digits)
    out = make_outcome(rm, sub)
    prov, _ = provable_check(out, sub)
    if prov:
        # 区分 A 还是 B
        for p in range(1, 13):
            if is_diagonal_periodic(out, p):
                return 'A', p
        # B
        for p in sorted(sub):
            if p >= 1 and all(out((h + p, h)) == 1 for h in range(3, 40 - p)):
                return 'B', p
        return 'A', None  # 理论不会到这里
    cd = check_C(out)
    if cd is not None:
        return 'C', cd
    return 'wild', None


def main():
    wild, cand = load()
    print(f"加载：野生 {len(wild)}，候选 {len(cand)}")
    buckets = {'A': [], 'B': [], 'C': [], 'wild': []}
    detail = {}
    for i, code in enumerate(wild):
        cls, param = classify(code)
        buckets[cls].append(code)
        detail[code] = (cls, param)
        if (i + 1) % 2000 == 0:
            print(f"  进度 {i+1}/{len(wild)}: "
                  f"A={len(buckets['A'])} B={len(buckets['B'])} "
                  f"C={len(buckets['C'])} wild={len(buckets['wild'])}", flush=True)
    print("\n分类汇总:")
    for k in ['A', 'B', 'C', 'wild']:
        print(f"  {k}: {len(buckets[k])}")
    print(f"  候选: {len(cand)}")

    with open("wild_quaternary_classified.txt", "w", encoding="utf-8") as f:
        for k in ['A', 'B', 'C', 'wild']:
            f.write(f"# {k}: {len(buckets[k])}\n")
            for c in buckets[k]:
                f.write(c + "\n")
    print("已保存 wild_quaternary_classified.txt")


if __name__ == "__main__":
    main()
