"""
auto_games.heap_game：多重堆游戏的中间基类。

多重堆游戏（octal 游戏、多维减法游戏、四进制游戏等）的局面都是"堆的多元组
（多重集）"。本类继承 auto_game，合并它们的共同方法：

    1. 局面的两种词表示：
       - ox-词表示（octal 游戏用）：局面 = "x" + 每个堆 "o^h x"，空局面为 "x"；
       - p 进制交织表示：固定 d 个堆，逐位交织 p 进制数字（低位在前，末尾补 0）。
    2. 标准化：堆元组按降序排列、去掉 0。
    3. SG/结局计算：对后继 SG 集合取 mex（子类只需实现 get_next_words）。
    4. 结局/SG 图像绘制（<=4 维局面）。

子类只需重写 get_next_words（游戏规则）以及表示相关的 FA 方法（get_positions_fa、
next_fa、prev_fa 等）。
"""
import colorsys

from PIL import Image, ImageDraw, ImageFont

from auto_games import OUTCOME, auto_game, mex


class heap_game(auto_game):
    """多重堆游戏：局面是堆的多元组（多重集）。"""

    # ==================== 词表示 ====================

    @staticmethod
    def uniformize(heaps):
        """堆元组标准化：去掉 0，按降序排列。"""
        return tuple(sorted((h for h in heaps if h > 0), reverse=True))

    @staticmethod
    def to_ox_word(heaps):
        """堆元组 -> ox-词（每个堆 h 写成 o^h，各堆之间及两端用 x 分隔）。"""
        heaps = heap_game.uniformize(heaps)
        return "x" + "".join("o" * h + "x" for h in heaps)

    @staticmethod
    def from_ox_word(word):
        """ox-词 -> 堆元组。"""
        heaps = []
        cnt = 0
        for ch in word:
            if ch == 'o':
                cnt += 1
            else:           # 'x'
                heaps.append(cnt)
                cnt = 0
        return heap_game.uniformize(heaps)

    @staticmethod
    def to_padic_word(heaps, p):
        """堆元组 -> p 进制交织词（低位在前，末尾补 0 到整列）。"""
        heaps = list(heaps)
        d = len(heaps)
        digs = []
        for h in heaps:
            ds = []
            while h:
                ds.append(h % p)
                h //= p
            digs.append(ds)
        m = max((len(ds) for ds in digs), default=0)
        out = []
        for col in range(m):
            for k in range(d):
                out.append(str(digs[k][col]) if col < len(digs[k]) else "0")
        return "".join(out)

    @staticmethod
    def from_padic_word(word, p, d):
        """p 进制交织词 -> 堆元组（d 为堆数）。"""
        heaps = [0] * d
        for j, ch in enumerate(word):
            heaps[j % d] += int(ch) * (p ** (j // d))
        return tuple(heaps)

    # ==================== SG / 结局 ====================

    def get_next_words(self, word):
        """给定局面（标准化后的堆元组），枚举全部后继。子类重写。"""
        raise NotImplementedError

    def calcul_sg(self, word):
        next_sg = {self.get_sg(nw) for nw in self.get_next_words(word)}
        if not next_sg:
            return self.terminal_sg
        return mex(next_sg)

    # ==================== 颜色 ====================

    @staticmethod
    def sg_color(sg):
        """SG 值/结局对应的颜色。

        结局模式：P(SG=0)=黑、N(SG>0)=白；
        SG 模式：按 HSV 给不同 SG 值着不同颜色。
        """
        if OUTCOME:
            return (0, 0, 0) if sg == 0 else (255, 255, 255)
        h = ((sg + 7) % 8) / 8
        v = ((sg + 7) // 8) / (sg // 8 + 2)
        r, g, b = colorsys.hsv_to_rgb(h, 1, v)
        return (int(r * 240), int(g * 240), int(b * 240))

    # ==================== 图像 ====================

    def draw_outcome_image(self, r0, r1, r2, r3, file_name=None,
                           annotation="", cell_width=4, top_height=44,
                           background=(170, 170, 170), text_color=(0, 0, 0),
                           max_legend=6, max_sg=None):
        """绘制 <=4 维局面的结局/SG 图像。

        图像上方预留背景色空白，写游戏名（居左）、注释（居左，第二行）与图例
        （居右）。下方是 cell_width 像素宽的方格阵列，编码 4 维局面
        (x0, y0, x1, y1) 的结局/SG：第 x 列第 y 行的方格为背景色当
        x%(r0+1)==r0 或 y%(r1+1)==r1，否则为 4 维局面
        (x%(r0+1), y%(r1+1), x//(r0+1), y//(r1+1)) 的结局/SG 对应的颜色。

        参数：
            r0,r1,r2,r3  各维范围（0..r_i 共 r_i+1 个值）。
            file_name    输出文件名（None 则不保存）。
            annotation   注释（第二行，默认 ""）。
            cell_width   方格边长（像素，默认 4）。
            top_height   顶部空白高度（像素，默认 44）。
            background   背景色（分隔线、顶部空白）。
            max_legend   图例最多列出的颜色数（结局模式下只有 2 种 + 背景）。
            max_sg       SG 值上限（用于图例/颜色缓存；结局模式忽略）。
        """
        # 方格数
        grid_w = (r0 + 1) * (r2 + 1) - 1
        grid_h = (r1 + 1) * (r3 + 1) - 1
        w = grid_w * cell_width
        h = grid_h * cell_width

        img = Image.new("RGB", (w, top_height + h), background)
        draw = ImageDraw.Draw(img)

        # 字体（优先支持中文的字体）
        font = None
        for path in ("C:/Windows/Fonts/simsun.ttc",
                     "C:/Windows/Fonts/msyh.ttc",
                     "C:/Windows/Fonts/arial.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
            try:
                font = ImageFont.truetype(path, 14)
                break
            except Exception:
                continue
        if font is None:
            font = ImageFont.load_default()

        # ===== 顶部文字 =====
        draw.text((4, 2), self.name, fill=text_color, font=font)
        if annotation:
            draw.text((4, 20), annotation, fill=text_color, font=font)

        # ===== 图例（居右，不含背景色；色块大小与文字高度相当）=====
        bbox = font.getbbox("Ag")
        font_h = bbox[3] - bbox[1]
        sw = max(font_h, 8)     # 色块边长 ≈ 文字高度

        legend_items = []
        if OUTCOME:
            legend_items = [(heap_game.sg_color(0), "P"),
                            (heap_game.sg_color(1), "N")]
        else:
            m = max_sg if max_sg is not None else max_legend
            for sg in range(m):
                legend_items.append((heap_game.sg_color(sg), str(sg)))
        legend_items = legend_items[:max_legend]

        # 图例从右往左排列（最右为最后一个颜色）
        gap = 6
        tx = w - 4
        for color, label in reversed(legend_items):
            lw = draw.textlength(label, font=font)
            item_w = sw + 3 + lw + gap
            tx -= item_w
            draw.rectangle([tx, 3, tx + sw - 1, 3 + sw - 1],
                           fill=color, outline=(60, 60, 60))
            draw.text((tx + sw + 3, 2), label, fill=text_color, font=font)

        # ===== 方格阵列 =====
        # 缓存已算结局（4 维局面可能重复）
        cache = {}
        for y in range(grid_h):
            for x in range(grid_w):
                if x % (r0 + 1) == r0 or y % (r1 + 1) == r1:
                    color = background
                else:
                    pos = (x % (r0 + 1), y % (r1 + 1),
                           x // (r0 + 1), y // (r1 + 1))
                    sg = cache.get(pos)
                    if sg is None:
                        sg = self.get_sg(pos)
                        cache[pos] = sg
                    color = heap_game.sg_color(sg)
                px = x * cell_width
                py = top_height + y * cell_width
                draw.rectangle([px, py, px + cell_width - 1, py + cell_width - 1],
                               fill=color)

        if file_name is not None:
            img.save(file_name)
        return img
