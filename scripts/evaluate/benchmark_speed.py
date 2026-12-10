"""Đo thời gian suy luận, số tham số và VRAM đỉnh của VietColorNet và DDColor-T gốc.

Đầu ra thô (mode=None), không gồm tải mô hình và SAM; mỗi mô hình chạy trong một tiến trình
riêng để VRAM đỉnh không bị lẫn. Ghi kết quả vào outputs/reports/benchmark.json.
"""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODELS = {
    "vietcolornet_historical": ROOT / "checkpoints/models/vietcolornet_historical.pth",
    "ddcolor_official": ROOT / "checkpoints/pretrained/ddcolor_paper_tiny.pth",
}


def measure(name, long_edge, warmup, runs, image_path):
    import numpy as np
    import torch
    from PIL import Image
    from colorization.inference import ColorizationEngine

    engine = ColorizationEngine(MODELS[name], device="cuda")
    params = sum(p.numel() for p in engine.model.parameters())
    img = Image.open(image_path).convert("RGB")
    scale = long_edge / max(img.size)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
    arr = np.asarray(img)

    torch.cuda.synchronize()
    for _ in range(warmup):
        engine.colorize_rgb_batch([arr], mode=None)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        engine.colorize_rgb_batch([arr], mode=None)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "model": name, "image_size_model": engine.image_size, "input": list(arr.shape[:2]),
        "params_million": round(params / 1e6, 2),
        "ms_median": round(statistics.median(times), 1), "ms_mean": round(statistics.mean(times), 1),
        "ms_sd": round(statistics.pstdev(times), 1), "runs": runs, "warmup": warmup,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20, 0),
        "gpu": torch.cuda.get_device_name(0),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--long-edge", type=int, default=640)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--image", default=str(ROOT / "examples/pho_phuong_mien_bac_1973.jpg"))
    ap.add_argument("--out", default=str(ROOT / "outputs/reports/benchmark.json"))
    a = ap.parse_args()
    if a.worker:
        print("RESULT" + json.dumps(measure(a.worker, a.long_edge, a.warmup, a.runs, a.image)))
        return
    results = []
    for name in MODELS:
        p = subprocess.run([sys.executable, __file__, "--worker", name, "--long-edge", str(a.long_edge),
                            "--warmup", str(a.warmup), "--runs", str(a.runs), "--image", a.image],
                           capture_output=True, text=True, encoding="utf-8")
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT")]
        if not line:
            raise SystemExit(p.stderr[-2000:])
        results.append(json.loads(line[0][6:]))
        print(results[-1])
    Path(a.out).write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
