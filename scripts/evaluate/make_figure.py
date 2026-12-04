"""Dựng hình so sánh cho bài báo: đầu vào xám, màu gốc, DDColor-T và VietColorNet.

Các khung được rút ngẫu nhiên (xem ROWS), không chọn theo kết quả. ΔE2000 theo từng ảnh của cả hai
mô hình được ghi vào comparison.txt từ kết quả do ``per_film.py`` lưu.

Chạy: python scripts/evaluate/make_figure.py            (sau per_film.py)
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_checkpoints import ROOT  # noqa: E402
from per_film import load_images  # noqa: E402
from statistical_comparison import grey_input, load_engine  # noqa: E402

TILE_H = 170
# Các khung được rút ngẫu nhiên (numpy seed 2026), không chọn theo kết quả: các khung cực đoan của bản đầu là
# một tấm áp phích và một bầu trời gần đồng nhất, cho biết rất ít. Bốn trong sáu khung đầu rút từ tập test phim.
ROWS = (("vicow-test", 11, "Phim: khung ngẫu nhiên 1"),
        ("vicow-test", 77, "Phim: khung ngẫu nhiên 2"),
        ("vicow-test", 158, "Phim: khung ngẫu nhiên 3"),
        ("vicow-test", 203, "Phim: khung ngẫu nhiên 4"))
COLUMNS = ("Đầu vào xám", "Màu gốc", "DDColor-T", "VietColorNet")


def font(size):
    for name in ("arial.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(f"C:/Windows/Fonts/{name}", size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    data = np.load(ROOT / "outputs" / "reports" / "per_film.npz")
    engines = {"ddcolor": load_engine("@selection", None, None),
               "vietcolornet": load_engine("checkpoints/models/vietcolornet_historical.pth", None, None)}
    sets = {s: load_images(s) for s in {r[0] for r in ROWS}}
    tiles, notes = [], []
    for s, index, label in ROWS:
        rgb = sets[s][index]
        grey = Image.fromarray(grey_input(rgb))
        row = [grey, Image.fromarray(rgb),
               engines["ddcolor"].colorize_pil(grey, 1.0, mode=None),
               engines["vietcolornet"].colorize_pil(grey, 1.0, mode=None)]
        tiles.append((label, [im.convert("RGB").resize((int(TILE_H * im.width / im.height), TILE_H), Image.LANCZOS) for im in row]))
        notes.append(f"{label}: {s} frame {index}, dE VietColorNet {data[f'{s}|historical_s2026|delta_e2000'][index]:.2f} "
                     f"vs DDColor {data[f'{s}|ddcolor|delta_e2000'][index]:.2f}")
    tile_w = max(im.width for _, row in tiles for im in row)
    header, label_h, pad = 48, 38, 6
    width = len(COLUMNS) * (tile_w + pad) + pad
    height = header + len(tiles) * (TILE_H + label_h + pad) + pad
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    for c, name in enumerate(COLUMNS):
        draw.text((pad + c * (tile_w + pad) + 4, 6), name, fill="black", font=font(32))
    for r, (label, row) in enumerate(tiles):
        y = header + r * (TILE_H + label_h + pad)
        draw.text((pad + 2, y + 2), f"({'abcd'[r]}) {label}", fill="black", font=font(25))
        for c, im in enumerate(row):
            canvas.paste(im, (pad + c * (tile_w + pad) + (tile_w - im.width) // 2, y + label_h))
    out = ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    canvas.save(out / "comparison.png", optimize=True)
    (out / "comparison.txt").write_text("\n".join(notes), encoding="utf-8")
    print("\n".join(notes), canvas.size)


if __name__ == "__main__":
    main()
