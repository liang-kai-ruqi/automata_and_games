"""
gen_paper_images.py：为论文生成代表性游戏的四堆结局图像。
范围 (20, 15, 10, 10)，像素宽度 4，浅灰背景，英文标题与注释。
"""
import os

from auto_games import quaternary_game

# 代表性游戏及其英文注释
GAMES = [
    ("0.3102",   "Type A: two-heap diagonal periodicity (depth 2)"),
    ("0.3122",   "Type C: slice (2,2) (depth 3)"),
    ("0.3123",   "Type C: slice (3,3) (depth 3)"),
    ("0.3312",   "Open: aperiodic 3-heap diagonal (depth 3)"),
    ("0.331012", "Type B: maximally wild (depth 2)"),
]

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

r0, r1, r2, r3 = 20, 15, 10, 10
cell_width = 4
background = (225, 225, 225)  # 浅灰背景

for code, annotation in GAMES:
    g = quaternary_game(code, p=2, d=4, terminal_sg=1,
                        name=f"Mis\u00e8re quaternary {code}")
    path = os.path.join(OUT_DIR, f"{code.replace('.', '_')}.png")
    g.draw_outcome_image(r0, r1, r2, r3, file_name=path,
                         annotation=annotation, cell_width=cell_width,
                         background=background)
    print(f"生成 {path}")
print("完成")
