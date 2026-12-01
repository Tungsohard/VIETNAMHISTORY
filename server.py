"""Web server for Sắc Việt: the site in web/ plus a small JSON API on top of the colourisation engines.

Run: python server.py --open-browser
     python server.py --share          # also open a public Cloudflare link for friends
"""
import argparse
import io
import json
import math
import os
import re
import shutil
import threading
import time
import uuid
import webbrowser
from pathlib import Path

import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

import demo as legacy_demo
import share

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
EXAMPLES = ROOT / "examples"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_SIDE = 2400
MAX_PIXELS = legacy_demo.MAX_IMAGE_PIXELS   # 40 megapixels, same limit as the Gradio demo
MODES = {"natural", "modern", "vivid"}
RESULT_TTL_SECONDS = 3600
RATINGS = {"yes", "ok", "no"}                 # đúng rồi / cũng được / chưa đúng
AREAS = ("sky", "plants", "skin", "clothes", "bleeding", "other")

# Only greyscale archive photos are listed; captions describe what is visible (no names or dates
# are asserted because the sample files carry no verified provenance).
EXAMPLE_INFO = {
    "pho_phuong_mien_bac_1973": "Phố phường miền Bắc",
    "pho_moi_nam_dinh_1963": "Dãy phố ven sông",
    "dai_tuong_vo_nguyen_giap_1968": "Đại hội “3 sẵn sàng”",
    "quan_nhan_lich_su_1970": "Cảnh sinh hoạt",
    "doan_quan_lich_su_1975": "Khung hình phim tư liệu",
}


def release_gpu():
    """Hand cached GPU memory back after a request, so a 6 GB card is not held at its peak while idle."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def create_app(engines, output_dir, feedback_dir=None, password=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    feedback_dir = feedback_dir or output_dir / "feedback"
    recent = {}       # result id -> how it was made; the server, not the browser, is the source of these facts
    default_key = "vietcolornet" if "vietcolornet" in engines else next(iter(engines))
    lock = threading.Lock()
    feedback_lock = threading.Lock()    # separate, so a rating never waits for a running colourisation
    app = FastAPI(title="Sắc Việt", docs_url=None, redoc_url=None, openapi_url=None)
    if password:
        share.require_password(app, password)

    def cleanup():
        cutoff = time.time() - RESULT_TTL_SECONDS
        for path in output_dir.glob("web_*.png"):
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
        for token, info in list(recent.items()):
            if info["created"] < cutoff:
                recent.pop(token, None)

    def run(image, mode, strength, model_key):
        item = engines[model_key] if model_key else engines[default_key]
        gray = ImageOps.grayscale(image).convert("RGB")
        started = time.perf_counter()
        with lock:
            result = item["engine"].colorize_pil(image, strength, mode=mode)
            release_gpu()
        elapsed = time.perf_counter() - started
        token = uuid.uuid4().hex[:12]
        gray.save(output_dir / f"web_{token}_gray.png", optimize=True)
        result.save(output_dir / f"web_{token}_color.png", optimize=True)
        recent[token] = {"created": time.time(), "model": model_key or default_key, "mode": mode, "strength": strength,
                         "width": image.width, "height": image.height}
        return {"id": token, "gray": f"/results/web_{token}_gray.png", "color": f"/results/web_{token}_color.png",
                "seconds": round(elapsed, 2), "width": image.width, "height": image.height,
                "model": item["label"], "mode": mode, "strength": strength}

    def prepare(raw):
        try:
            image = Image.open(io.BytesIO(raw))
            pixels = image.width * image.height      # read from the header, before the image is decoded
        except Exception:
            raise HTTPException(400, "Không đọc được ảnh. Hãy dùng JPG, PNG hoặc WebP.")
        if pixels > MAX_PIXELS:
            raise HTTPException(400, f"Ảnh vượt quá {MAX_PIXELS // 1_000_000} megapixel. Hãy giảm độ phân giải.")
        try:
            image = ImageOps.exif_transpose(image).convert("RGB")
        except Exception:
            raise HTTPException(400, "Không đọc được ảnh. Hãy dùng JPG, PNG hoặc WebP.")
        if max(image.size) > MAX_SIDE:
            image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        return image

    @app.get("/api/status")
    def status():
        primary = engines[default_key]
        examples = []
        for path in sorted(EXAMPLES.glob("*.jpg")):
            if path.stem in EXAMPLE_INFO:
                examples.append({"id": path.stem, "title": EXAMPLE_INFO[path.stem], "url": f"/examples/{path.name}"})
        return {"model": primary["label"], "device": primary["engine"].device_name,
                "sam": getattr(primary["engine"], "segmenter", None) is not None,
                "models": [{"key": k, "label": v["label"]} for k, v in engines.items()],
                "default_model": default_key, "examples": examples,
                "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024)}

    @app.post("/api/colorize")
    def colorize(file: UploadFile = File(...), mode: str = Form("modern"),
                 strength: float = Form(1.0), model: str = Form("")):
        if mode not in MODES:
            raise HTTPException(400, "Chế độ không hợp lệ.")
        if not math.isfinite(strength) or not 0.5 <= strength <= 1.5:
            raise HTTPException(400, "Cường độ màu phải nằm trong khoảng 0,5 đến 1,5.")
        if model and model not in engines:
            raise HTTPException(400, "Mô hình không tồn tại.")
        raw = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Ảnh lớn hơn {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        cleanup()
        return run(prepare(raw), mode, strength, model)

    @app.post("/api/feedback")
    def feedback(result_id: str = Form(...), rating: str = Form(...), areas: str = Form(""),
                 consent: bool = Form(False)):
        """Store one rating per result. Images are copied only with consent; sending again replaces the answer."""
        info = recent.get(result_id)
        if info is None or not re.fullmatch(r"[0-9a-f]{12}", result_id):
            raise HTTPException(404, "Kết quả này đã hết hạn. Hãy tô màu lại rồi đánh giá.")
        if rating not in RATINGS:
            raise HTTPException(400, "Câu trả lời không hợp lệ.")
        chosen = {part for part in areas.split(",") if part}
        if not chosen <= set(AREAS):
            raise HTTPException(400, "Vùng được chọn không hợp lệ.")
        records, images = feedback_dir / "records", feedback_dir / "images"
        records.mkdir(parents=True, exist_ok=True)
        names = [f"{result_id}_gray.png", f"{result_id}_color.png"]
        saved = False
        with feedback_lock:
            if consent and all((output_dir / f"web_{name}").is_file() for name in names):
                images.mkdir(exist_ok=True)
                for name in names:
                    shutil.copyfile(output_dir / f"web_{name}", images / name)
                saved = True
            elif not consent:
                for name in names:                       # consent withdrawn on a second submission
                    (images / name).unlink(missing_ok=True)
            else:
                saved = all((images / name).is_file() for name in names)
            record = {"id": result_id, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "rating": rating,
                      "areas": [] if rating == "yes" else [area for area in AREAS if area in chosen],
                      "consent": consent, "images_saved": saved,
                      **{key: value for key, value in info.items() if key != "created"}}
            (records / f"{result_id}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                                       encoding="utf-8")
        return {"ok": True, "images_saved": saved}

    @app.get("/api/example/{name}")
    def example(name: str, mode: str = "modern"):
        """Colourised example, cached so the landing page does not recompute it."""
        path = EXAMPLES / f"{name}.jpg"
        if not path.is_file() or mode not in MODES:
            raise HTTPException(404, "Không có ảnh mẫu này.")
        gray_cache = output_dir / f"cache_{name}_{mode}_gray.png"
        color_cache = output_dir / f"cache_{name}_{mode}_color.png"
        if not color_cache.is_file():
            image = prepare(path.read_bytes())
            with lock:
                result = engines[default_key]["engine"].colorize_pil(image, 1.0, mode=mode)
                release_gpu()
            ImageOps.grayscale(image).convert("RGB").save(gray_cache, optimize=True)
            result.save(color_cache, optimize=True)
        return {"gray": f"/results/{gray_cache.name}", "color": f"/results/{color_cache.name}"}

    @app.get("/results/{filename}")
    def results(filename: str):
        path = (output_dir / filename).resolve()
        if path.parent != output_dir.resolve() or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, headers={"Cache-Control": "no-store"})

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/examples", StaticFiles(directory=EXAMPLES), name="examples")
    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=ROOT / "outputs" / "reports" / "baseline_selection.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "demo_outputs")
    parser.add_argument("--feedback", type=Path, default=ROOT / "outputs" / "feedback")
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--no-sam", action="store_true")
    parser.add_argument("--share", action="store_true", help="open a public Cloudflare Quick Tunnel")
    parser.add_argument("--password", default=os.environ.get("SACVIET_PASSWORD"),
                        help="optional shared password; without it anyone who has the link can use the site")
    args = parser.parse_args()
    if args.share and not share.find_cloudflared():          # fail before the slow model loading
        parser.error("cloudflared is not installed: winget install --id Cloudflare.cloudflared")

    engines = legacy_demo.load_engines(args)
    if not engines:
        raise RuntimeError("Không tìm thấy mô hình nào hợp lệ để khởi chạy ứng dụng.")
    for key, item in engines.items():
        print(f"[{key}] {item['label']} -> {item['engine'].device_name}")
    url = f"http://{args.host}:{args.port}"
    print(f"Sắc Việt web: {url}")
    if args.open_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app = create_app(engines, args.output, args.feedback, args.password)
    tunnel = share.start_tunnel(args.port, args.password) if args.share else None
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        if tunnel:
            tunnel.terminate()


if __name__ == "__main__":
    main()
