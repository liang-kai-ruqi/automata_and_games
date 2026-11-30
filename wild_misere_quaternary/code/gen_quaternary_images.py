"""
gen_quaternary_images.py：为所有野生（含存疑）四进制游戏绘制 4 维结局图像，
注释包含：野生深度与见证（元组表示）、是否可严格证明商无限（可证则写切片）。

可证判定（当前方法）：存在二维切片，其对角线结局为均匀 P（或对角周期），从而
对角线归纳闭合，不遇到弱代数周期切片。
"""
import os
import sys
sys.setrecursionlimit(1000000)

from auto_games import quaternary_game

CONFIRMED = [
    "0.102033","0.102213","0.103032","0.103033","0.103122","0.103132",
    "0.103202","0.103203","0.103212","0.103213","0.103302","0.103303",
    "0.103312","0.103313",
    "0.112033","0.112123","0.112132","0.112133","0.112213","0.112302",
    "0.112303","0.112312","0.112313","0.113213",
    "0.120221","0.120231","0.120321","0.120322","0.120331","0.120332",
    "0.121221","0.121222","0.121223","0.121232","0.121233","0.121321",
    "0.121322","0.121323","0.121332","0.122021","0.122031","0.122302",
    "0.122303","0.122312","0.122313","0.123031","0.123103","0.123112",
    "0.123131","0.123202","0.123203","0.123212","0.123213","0.123302",
    "0.123303","0.123312","0.123313",
    "0.131123","0.131231","0.132121","0.132131","0.133031","0.133121",
    "0.133131","0.133212","0.133213",
    "0.300122","0.300123","0.300132","0.300322","0.300323","0.301122",
    "0.301123","0.301132","0.301322","0.301323",
    "0.310032","0.310033","0.310132","0.310133","0.310201","0.310211",
    "0.310221","0.310222","0.310223","0.310232","0.310233","0.310311",
    "0.310321","0.310322","0.310323","0.310332","0.310333","0.311102",
    "0.311122","0.311312","0.311331","0.312013","0.312022","0.312023",
    "0.312032","0.312033","0.312112","0.312113","0.312122","0.312123",
    "0.312132","0.312133","0.312201","0.312203","0.312221","0.312231",
    "0.312301","0.312322","0.312323","0.313023","0.313033","0.313102",
    "0.313122","0.313123",
    "0.330021","0.330031","0.330121","0.330131","0.331002","0.331003",
    "0.331012","0.331022","0.331023","0.331032","0.331211","0.331212",
    "0.331311","0.333103","0.333122",
    "0.131331","0.302102","0.302112","0.302122","0.302132","0.303102",
    "0.303112","0.303122","0.303132",
]
CANDIDATES = [
    "0.113033","0.132302","0.132303","0.132312","0.132313","0.133303",
]

OUT_DIR = "oc_images"


def digits_to_rules(digits):
    rm = set(); sub = set()
    for k, d in enumerate(digits, start=1):
        if d & 1: rm.add(k)
        if d & 2: sub.add(k)
    return rm, sub


def make_outcome(rm, sub):
    memo = {(): 1}
    def outcome(G):
        G = tuple(sorted(G, reverse=True))
        if G in memo:
            return memo[G]
        res = 0
        for i, h in enumerate(G):
            rest = G[:i] + G[i+1:]
            if h in rm and outcome(rest) == 0:
                res = 1; break
            for t in sub:
                if h > t and outcome(tuple(sorted(rest + (h - t,)))) == 0:
                    res = 1; break
            if res:
                break
        memo[G] = res
        return res
    return outcome


def check_pattern(out, fam, wit, p, hlo=15, hhi=40):
    for h in range(hlo, hhi + 1):
        if out(fam(h) + wit(h)) == out(fam(h + p) + wit(h)):
            return False
    return True


def find_family_structured(out):
    """返回 (family_list, witness_list, p)。"""
    for a in range(0, 21):
        for p in range(1, 13):
            if check_pattern(out, lambda h: (h,), lambda h: (h + a,), p):
                return (['h'], [f'h+{a}'], p)
    for a in range(0, 9):
        for b in range(0, 9):
            for p in range(1, 9):
                if check_pattern(out, lambda h: (h,), lambda h: (h + a, h + b), p):
                    return (['h'], [f'h+{a}', f'h+{b}'], p)
    for a in range(0, 9):
        for c in range(1, 7):
            for p in range(1, 9):
                if check_pattern(out, lambda h: (h,), lambda h: (h + a, c), p):
                    return (['h'], [f'h+{a}', str(c)], p)
    for c in range(1, 7):
        for a in range(0, 9):
            for p in range(1, 9):
                if check_pattern(out, lambda h: (c, h), lambda h: (h + a,), p):
                    return ([str(c), 'h'], [f'h+{a}'], p)
    for c in range(1, 7):
        for d in range(1, 7):
            for a in range(0, 7):
                for p in range(1, 7):
                    if check_pattern(out, lambda h: (c, d, h), lambda h: (h + a,), p):
                        return ([str(c), str(d), 'h'], [f'h+{a}'], p)
    for c in range(1, 7):
        for d in range(1, 7):
            for p in range(1, 7):
                if check_pattern(out, lambda h: (c, d, h), lambda h: (h,), p):
                    return ([str(c), str(d), 'h'], ['h'], p)
    for c in range(1, 5):
        for d in range(1, 5):
            for e in range(1, 5):
                for a in range(0, 6):
                    for p in range(1, 6):
                        if check_pattern(out, lambda h: (c, d, e, h), lambda h: (h + a,), p):
                            return ([str(c), str(d), str(e), 'h'], [f'h+{a}'], p)
    for a in range(0, 6):
        for b in range(0, 6):
            for c in range(0, 6):
                for p in range(1, 6):
                    if check_pattern(out, lambda h: (h,), lambda h: (h + a, h + b, h + c), p):
                        return (['h'], [f'h+{a}', f'h+{b}', f'h+{c}'], p)
    return None


def is_diagonal_periodic(out, p):
    """o(x,y) 是否只依赖 |y-x| mod p（0.3102 型对角周期）。"""
    pred = {}
    for x in range(3, 40):
        for y in range(3, 40):
            v = out((x, y))
            k = abs(y - x) % p
            if k in pred and pred[k] != v:
                return False
            pred[k] = v
    return True


def provable_check(out, sub):
    """返回 (可证, 描述)。保守判据：只查 (0,0) 二堆切片（其归纳必然闭合）。

    (0,0) 二堆切片的对角线归纳只降落到二堆/单堆局面，不遇到弱代数周期切片，
    故以下两条件之一成立即可严格证明商无限。
    """
    # 1) 2 堆对角周期（0.3102 型）
    for p in range(1, 13):
        if is_diagonal_periodic(out, p):
            return True, f"(0,0) f(|y-x| mod {p})"
    # 2) 2 堆对角线均匀 P + 非对角 N（0.331012 型）
    if all(out((h, h)) == 0 for h in range(3, 40)):
        for p in sorted(sub):
            if p >= 1 and all(out((h + p, h)) == 1 for h in range(3, 40 - p)):
                return True, f"(0,0) 对角P, (h)!=(h+{p})"
    return False, None


def fmt_tuple(tup, p=None):
    parts = []
    for e in tup:
        if e == 'h' and p is not None:
            parts.append(f'h+{p}')
        else:
            parts.append(str(e))
    return "(" + ",".join(parts) + ")"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    r0, r1, r2, r3 = 30, 20, 15, 10

    for code in CONFIRMED:
        digits = [int(ch) for ch in code[2:]]
        rm, sub = digits_to_rules(digits)
        out = make_outcome(rm, sub)
        fam = find_family_structured(out)
        prov, prov_desc = provable_check(out, sub)
        prov_str = (f"可证 {prov_desc}" if prov else "不可证")

        if fam is not None:
            fam_list, wit_list, p = fam
            depth = len(fam_list) if len(fam_list) > 1 else 1 + len(wit_list)
            family_str = fmt_tuple(fam_list) + "!=" + fmt_tuple(fam_list, p)
            witness_str = fmt_tuple(wit_list)
            annotation = f"depth={depth}; {family_str} via {witness_str}; {prov_str}"
        else:
            annotation = f"候选(未找到显式族); {prov_str}"

        g = quaternary_game(code, p=2, d=4, terminal_sg=1, name=code)
        path = os.path.join(OUT_DIR, f"{code.replace('.', '_')}.png")
        g.draw_outcome_image(r0, r1, r2, r3, file_name=path, annotation=annotation)
        print(f"{code}: {annotation}", flush=True)

    for code in CANDIDATES:
        digits = [int(ch) for ch in code[2:]]
        rm, sub = digits_to_rules(digits)
        out = make_outcome(rm, sub)
        prov, prov_desc = provable_check(out, sub)
        prov_str = (f"可证 {prov_desc}" if prov else "不可证")
        annotation = f"候选(单堆类非周期); {prov_str}"

        g = quaternary_game(code, p=2, d=4, terminal_sg=1, name=code)
        path = os.path.join(OUT_DIR, f"{code.replace('.', '_')}.png")
        g.draw_outcome_image(r0, r1, r2, r3, file_name=path, annotation=annotation)
        print(f"{code}: {annotation}", flush=True)

    print(f"\n完成：{len(CONFIRMED) + len(CANDIDATES)} 张图像")


if __name__ == "__main__":
    main()
