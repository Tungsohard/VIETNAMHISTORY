"""Đo trực tiếp hiện tượng lem màu, có và không có SAM, trên các tập test giữ lại.

Ảnh đầu vào xám được từng mô hình tô màu với cùng một hậu xử lý (``--mode``), một lần không có SAM và
một lần có SAM, rồi chấm điểm so với màu gốc. Hai độ đo được xây từ gradient màu
``g = |grad a| + |grad b|`` (Scharr, theo từng điểm ảnh) để không phụ thuộc vào các biên độ sáng mà
chính quy trình sử dụng:

* ``edge_contrast``: gradient màu dự đoán trên các biên màu thật mạnh nhất (10% cao nhất của ``g`` của
  ảnh thật) chia cho gradient thật ở đó. 1 nghĩa là sự thay đổi màu qua ranh giới thật được
  giữ; dưới 1 là màu của các vùng lân cận đã trộn vào nhau (lem màu).
* ``flat_gradient``: gradient màu dự đoán trung bình trên nửa phẳng nhất của ảnh thật, nơi
  không có ranh giới màu thật. Thấp hơn là tốt hơn; giá trị cao nghĩa là có biên màu giả hoặc quầng sáng.

``edge_ab_mae`` và ``delta_e2000`` được tính lại để so với ``pipeline_refined*.json``.
Các hiệu "có SAM trừ không SAM" dùng cùng bootstrap theo khối và hoán vị theo khối như
``statistical_comparison.py``.

Chạy: python scripts/evaluate/colour_bleeding.py historical=checkpoints/models/vietcolornet_historical.pth \
        vivid=checkpoints/models/vietcolornet_vivid.pth ddcolor=@selection --set vicow-test --mode natural
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_checkpoints import ROOT, load_set  # noqa: E402
from statistical_comparison import (BLOCK, CachedSegmenter, block_bootstrap, block_permutation_p,  # noqa: E402
                                    grey_input, interval, load_engine)

METRICS = ("edge_contrast", "flat_gradient", "edge_ab_mae", "delta_e2000")
BETTER = {"edge_contrast": "higher", "flat_gradient": "lower", "edge_ab_mae": "lower", "delta_e2000": "lower"}
EDGE_SHARE = 0.10
FLAT_SHARE = 0.50


def colour_gradient(ab):
    """Độ lớn gradient màu theo từng điểm ảnh của ảnh ab cỡ (H, W, 2)."""
    total = np.zeros(ab.shape[:2], np.float32)
    for channel in range(2):
        gx = cv2.Scharr(ab[..., channel], cv2.CV_32F, 1, 0) / 32.0
        gy = cv2.Scharr(ab[..., channel], cv2.CV_32F, 0, 1) / 32.0
        total += np.hypot(gx, gy)
    return total


def bleed_metrics(rgb, result):
    truth = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    predicted = cv2.cvtColor(result.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    g_true, g_pred = colour_gradient(truth[..., 1:]), colour_gradient(predicted[..., 1:])
    edge = g_true >= np.quantile(g_true, 1.0 - EDGE_SHARE)
    flat = g_true <= np.quantile(g_true, FLAT_SHARE)
    error = np.abs(predicted[..., 1:] - truth[..., 1:]).mean(axis=-1)
    luma_edges = cv2.dilate(cv2.Canny(np.clip(truth[..., 0] * 2.55, 0, 255).astype(np.uint8), 80, 160),
                            np.ones((5, 5), np.uint8)) > 0
    return {"edge_contrast": float(g_pred[edge].sum() / max(g_true[edge].sum(), 1e-6)),
            "flat_gradient": float(g_pred[flat].mean()),
            "edge_ab_mae": float(error[luma_edges].mean()) if luma_edges.any() else float(error.mean()),
            "delta_e2000": float(deltaE_ciede2000(truth, predicted).mean())}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", help="NAME=checkpoint path, or NAME=@selection for the DDColor baseline")
    parser.add_argument("--set", dest="sets", action="append", choices=tuple(BLOCK), default=None)
    parser.add_argument("--mode", choices=("natural", "modern", "vivid"), default="natural")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "reports" / "colour_bleeding")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    sets = args.sets or list(BLOCK)
    rng = np.random.default_rng(args.seed)

    from colorization.segmentation import ObjectSegmenter
    sam = CachedSegmenter(ObjectSegmenter.try_create(device=args.device))
    if sam.segmenter is None:
        parser.error("SAM is unavailable")

    images = {name: load_set(name, args.stride, args.max_side) for name in sets}
    per_image = {s: {} for s in sets}
    for item in args.models:
        name, _, spec = item.partition("=")
        engine = load_engine(spec, args.device, None)
        for s in sets:
            rows = {"plain": [], "sam": []}
            for rgb in images[s]:
                grey = Image.fromarray(grey_input(rgb))
                for variant, segmenter in (("plain", None), ("sam", sam)):
                    engine.segmenter = segmenter
                    result = np.asarray(engine.colorize_pil(grey, 1.0, mode=args.mode))
                    rows[variant].append(bleed_metrics(rgb, result))
            for variant in rows:
                per_image[s][f"{name}|{variant}"] = {m: np.array([r[m] for r in rows[variant]]) for m in METRICS}
            print(f"{name:12s} {s}: {len(images[s])} images; edge_contrast "
                  f"{per_image[s][f'{name}|plain']['edge_contrast'].mean():.3f} -> "
                  f"{per_image[s][f'{name}|sam']['edge_contrast'].mean():.3f}", flush=True)
        del engine
        import torch
        torch.cuda.empty_cache()

    names = [item.partition("=")[0] for item in args.models]
    report = {"settings": {"mode": args.mode, "stride": args.stride, "max_side": args.max_side,
                           "edge_share": EDGE_SHARE, "flat_share": FLAT_SHARE, "block": BLOCK,
                           "resamples": args.resamples, "permutations": args.permutations, "seed": args.seed},
              "sets": {}}
    for s in sets:
        entry = {"images": len(images[s]), "models": {}}
        for name in names:
            plain, with_sam = per_image[s][f"{name}|plain"], per_image[s][f"{name}|sam"]
            stats = {}
            for m in METRICS:
                diff = with_sam[m] - plain[m]
                stats[m] = {"plain": float(plain[m].mean()), "sam": float(with_sam[m].mean()),
                            "diff_mean": float(diff.mean()), "diff_ci95": interval(diff, BLOCK[s], args.resamples, rng),
                            "block_perm_p": block_permutation_p(diff, BLOCK[s], args.permutations, rng),
                            "sam_better_share": float(((diff > 0) if BETTER[m] == "higher" else (diff < 0)).mean())}
            entry["models"][name] = stats
        report["sets"][s] = entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"),
                        **{f"{s}|{key}|{m}": per_image[s][key][m] for s in sets for key in per_image[s] for m in METRICS})
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    text = render_markdown(report, names)
    args.output.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


def render_markdown(report, names):
    labels = {"edge_contrast": "Giữ tương phản màu tại biên ↑", "flat_gradient": "Gradient màu ở vùng phẳng ↓",
              "edge_ab_mae": "Edge AB-MAE ↓", "delta_e2000": "ΔE2000 ↓"}
    lines = [f"Chế độ: {report['settings']['mode']}. Chênh lệch = (có SAM) − (không SAM); KTC 95% bootstrap theo khối; "
             "p hoán vị theo khối (chưa hiệu chỉnh đa so sánh).", ""]
    for s, entry in report["sets"].items():
        lines += [f"### {s} ({entry['images']} ảnh)", "",
                  "| Mô hình | Độ đo | Không SAM | Có SAM | Chênh lệch [KTC 95%] | p | Ảnh SAM tốt hơn |", "|---|---|---|---|---|---|---|"]
        for name in names:
            for m, label in labels.items():
                v = entry["models"][name][m]
                lines.append(f"| {name} | {label} | {v['plain']:.3f} | {v['sam']:.3f} | {v['diff_mean']:+.3f} "
                             f"[{v['diff_ci95'][0]:+.3f}, {v['diff_ci95'][1]:+.3f}] | {v['block_perm_p']:.2g} | "
                             f"{v['sam_better_share'] * 100:.0f}% |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
