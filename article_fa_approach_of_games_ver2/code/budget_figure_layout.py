#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""budget_figure_layout.py — 色块图统一版式。

run_octal.py 的 ColorTable 与 run_budget_classes.py 共用本模块，保证两者生成的
色块图在字体、行列编码、边距、图例位置与间距上完全一致。
"""
CELL_SIZE = 7
GAP = 1
LABEL_SIZE = 8
LEGEND_SIZE = 16
T_MARGIN = 30
B_MARGIN = 30
TEXT_X = 2
LABEL_GAP = 4
LEGEND_GAP = 12
SWATCH = 16
LEGEND_TEXT_GAP = 6
LEGEND_LINE_GAP = 8
LEGEND_RIGHT_PAD = 4


def load_font(size):
    """加载 Arial（或 DejaVu Sans / PIL 默认字体）。"""
    from PIL import ImageFont
    for fp in ("C:/Windows/Fonts/arial.ttf", "arial.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(fp, size)
        except Exception:
            continue
    return ImageFont.load_default()


def text_extent(font, text):
    """文本从起点向右的最大像素范围（用于留白）。"""
    return font.getbbox(text)[2]


def make_layout(codes, font, legend_labels, legend_font):
    """计算色块表版式，返回布局字典（所有坐标均为像素）。

    行 = codes（上→下），列 = codes（左→右）；行码在左、右两侧各一份，
    列码在上、下两侧各一份。右侧行码之后才是图例。
    """
    n = len(codes)
    grid = n * CELL_SIZE + (n - 1) * GAP
    label_w = max(text_extent(font, code) for code in codes)
    grid_x = TEXT_X + label_w + LABEL_GAP
    grid_y = T_MARGIN
    right_label_x = grid_x + grid + LABEL_GAP
    legend_x = right_label_x + label_w + LEGEND_GAP
    legend_text_w = max(text_extent(legend_font, s) for s in legend_labels)
    legend_w = SWATCH + LEGEND_TEXT_GAP + legend_text_w + LEGEND_RIGHT_PAD
    return {
        "n": n,
        "grid": grid,
        "grid_x": grid_x,
        "grid_y": grid_y,
        "right_label_x": right_label_x,
        "legend_x": legend_x,
        "width": legend_x + legend_w,
        "height": T_MARGIN + grid + B_MARGIN,
    }


def draw_vertical(draw, x, y, text, font):
    """紧凑竖排（每字符按字形高度累加）。"""
    sum_ch_h = 0
    for ch in text:
        bbox = font.getbbox(ch)
        ch_h = max(1, bbox[3] - bbox[1] + 1)
        draw.text((x, y + sum_ch_h), ch, font=font, fill=(0, 0, 0))
        sum_ch_h += ch_h


def draw_labels(draw, codes, font, layout):
    """左侧与右侧行码、顶部与底部列码（竖排）。"""
    grid_y = layout["grid_y"]
    grid_x = layout["grid_x"]
    n = layout["n"]
    bottom_y = grid_y + n * (CELL_SIZE + GAP) - GAP + 2
    for i, code in enumerate(codes):
        y = grid_y + i * (CELL_SIZE + GAP)
        draw.text((TEXT_X, y), code, font=font, fill=(0, 0, 0))
        draw.text((layout["right_label_x"], y), code, font=font, fill=(0, 0, 0))
        x = grid_x + i * (CELL_SIZE + GAP)
        draw_vertical(draw, x + 1, 2, code, font)
        draw_vertical(draw, x + 1, bottom_y, code, font)


def draw_legend(draw, entries, legend_font, layout):
    """entries: [(color, label), ...]，从图例区左上角向下排列。"""
    lx = layout["legend_x"]
    ly = layout["grid_y"]
    for k, (color, label) in enumerate(entries):
        y = ly + k * (LEGEND_SIZE + LEGEND_LINE_GAP)
        draw.rectangle([lx, y, lx + SWATCH, y + SWATCH],
                       fill=color, outline=(0, 0, 0))
        draw.text((lx + SWATCH + LEGEND_TEXT_GAP, y - 2), label,
                  font=legend_font, fill=(0, 0, 0))


def fill_cell(draw, i, j, color, layout):
    """填充第 i 行、第 j 列的色块。"""
    px = layout["grid_x"] + j * (CELL_SIZE + GAP)
    py = layout["grid_y"] + i * (CELL_SIZE + GAP)
    draw.rectangle([px, py, px + CELL_SIZE - 1, py + CELL_SIZE - 1], fill=color)
