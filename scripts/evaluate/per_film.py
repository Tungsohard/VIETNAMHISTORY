"""Report results per film, with every VietColorNet seed, DDColor-T and a DDColor-T fine-tuned on the same data.

Sets: ``vicow-test`` (Hà Nội 12 ngày đêm), ``vicow-val`` (Mùi cỏ cháy, the validation film: it picked the epoch,
so it is not an independent test) and ``modern-test``. Raw network output (no post-processing), greyscale input,
scored against the original colours like ``statistical_comparison.py``.

Run: python scripts/evaluate/per_film.py historical_s2026=checkpoints/models/vietcolornet_historical.pth \
        historical_s1=checkpoints/runs/seed_1/epoch_03.pth historical_s2=checkpoints/runs/seed_2/epoch_03.pth \
        vivid=checkpoints/models/vietcolornet_vivid.pth ddcolor=@selection \
        ddcolor_ft=checkpoints/runs/ddcolor_v15_vicow/<epoch>.pth
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_checkpoints import ROOT, SOURCES, load_set  # noqa: E402
from statistical_comparison import (block_permutation_p, image_metrics, interval, load_engine)  # noqa: E402

METRICS = ("delta_e2000", "ab_mae", "edge_ab_mae")
BLOCK = {"vicow-test": 12, "vicow-val": 12, "modern-test": 1}
FILM = {"vicow-test": "Hà Nội 12 ngày đêm", "vicow-val": "Mùi cỏ cháy (validation)", "modern-test": "Ảnh hiện đại"}


def load_images(name, max_side=640):
    if name != "vicow-val":
        return load_set(name, 1, max_side)
    rows = list(csv.DictReader(open(ROOT / "data/protocols/vietnam_modern_vicow_v15/val.csv", encoding="utf-8-sig")))
    images = []
    for row in rows:
        if row["source"] != "vicow_val":
            continue
        image = Image.open(SOURCES / "vicow" / row["colorPath"]).convert("RGB")
        image.thumbnail((max_side, max_side))
        images.append(np.asarray(image))
    return images


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--set", dest="sets", action="append", choices=tuple(BLOCK), default=None)
    parser.add_argument("--reference", default="historical_s2026", help="model the others are compared with")
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--permutations", type=int, default=20000)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "reports" / "per_film")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    sets = args.sets or list(BLOCK)
    rng = np.random.default_rng(0)
    images = {s: load_images(s) for s in sets}
    print({s: len(v) for s, v in images.items()}, flush=True)

    per_image = {s: {} for s in sets}
    for item in args.models:
        name, _, spec = item.partition("=")
        engine = load_engine(spec, args.device, None)
        for s in sets:
            rows = [image_metrics(engine, rgb, None) for rgb in images[s]]
            per_image[s][name] = {m: np.array([r[m] for r in rows]) for m in METRICS}
            print(f"{name:18s} {s:12s} {len(rows)} images dE={per_image[s][name]['delta_e2000'].mean():.3f}", flush=True)
        del engine
        import torch
        torch.cuda.empty_cache()

    names = [item.partition("=")[0] for item in args.models]
    report = {"sets": {}}
    for s in sets:
        entry = {"images": len(images[s]), "film": FILM[s], "models": {}, "versus": {}}
        for n in names:
            entry["models"][n] = {m: {"mean": float(per_image[s][n][m].mean()),
                                      "ci95": interval(per_image[s][n][m], BLOCK[s], args.resamples, rng)}
                                  for m in METRICS}
        ref = args.reference
        for n in names:
            if n == ref:
                continue
            stats = {}
            for m in METRICS:
                diff = per_image[s][n][m] - per_image[s][ref][m]
                stats[m] = {"diff_mean": float(diff.mean()), "diff_ci95": interval(diff, BLOCK[s], args.resamples, rng),
                            "block_perm_p": block_permutation_p(diff, BLOCK[s], args.permutations, rng),
                            "other_better_share": float((diff < 0).mean())}
            entry["versus"][n] = stats
        report["sets"][s] = entry
    seeds = [n for n in names if n.startswith("historical_s")]
    if seeds:
        report["seed_summary"] = {s: {m: {"mean": float(np.mean([report["sets"][s]["models"][n][m]["mean"] for n in seeds])),
                                          "sd": float(np.std([report["sets"][s]["models"][n][m]["mean"] for n in seeds], ddof=1))}
                                      for m in METRICS} for s in sets}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"),
                        **{f"{s}|{n}|{m}": per_image[s][n][m] for s in sets for n in names for m in METRICS})
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    text = render(report, names, args.reference)
    args.output.with_suffix(".md").write_text(text, encoding="utf-8")
    print(text)


def render(report, names, reference):
    labels = {"delta_e2000": "ΔE2000 ↓", "ab_mae": "AB-MAE ↓", "edge_ab_mae": "Sai số biên ↓"}
    lines = []
    for s, e in report["sets"].items():
        lines += [f"### {s}: {e['film']} ({e['images']} ảnh)", "",
                  "| Mô hình | " + " | ".join(labels.values()) + " |", "|---|---|---|---|"]
        for n in names:
            lines.append(f"| {n} | " + " | ".join(f"{e['models'][n][m]['mean']:.3f} [{e['models'][n][m]['ci95'][0]:.3f}, "
                                                   f"{e['models'][n][m]['ci95'][1]:.3f}]" for m in labels) + " |")
        lines += ["", f"Chênh lệch so với {reference} (mô hình − {reference}; âm = mô hình tốt hơn), KTC 95% theo khối, p hoán vị theo khối:", "",
                  "| Mô hình | Độ đo | Chênh lệch [KTC 95%] | p | Ảnh tốt hơn |", "|---|---|---|---|---|"]
        for n, stats in e["versus"].items():
            for m in labels:
                d = stats[m]
                lines.append(f"| {n} | {labels[m]} | {d['diff_mean']:+.3f} [{d['diff_ci95'][0]:+.3f}, {d['diff_ci95'][1]:+.3f}] | "
                             f"{d['block_perm_p']:.2g} | {d['other_better_share'] * 100:.0f}% |")
        lines.append("")
    if "seed_summary" in report:
        lines += ["### Trung bình ± độ lệch chuẩn qua các seed (historical_s*)", "", "| Tập | " + " | ".join(labels.values()) + " |", "|---|---|---|---|"]
        for s, v in report["seed_summary"].items():
            lines.append(f"| {s} | " + " | ".join(f"{v[m]['mean']:.2f} ± {v[m]['sd']:.2f}" for m in labels) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
