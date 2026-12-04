import base64
import io
import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

import server
import share


class FakeEngine:
    segmenter = None
    device_name = "test"

    def colorize_pil(self, image, strength=1.0, mode=None):
        return image.convert("RGB")


def png(size=(40, 30), mode="RGB"):
    buffer = io.BytesIO()
    Image.new(mode, size, 120).save(buffer, "PNG")
    return buffer.getvalue()


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        engines = {"vietcolornet": {"engine": FakeEngine(), "label": "VietColorNet"},
                   "ddcolor": {"engine": FakeEngine(), "label": "DDColor"}}
        self.client = TestClient(server.create_app(engines, Path(self.folder.name)))

    def tearDown(self):
        self.folder.cleanup()

    def colorize(self, data=None, **fields):
        form = {"mode": "natural", "strength": "1.0", "model": "", **fields}
        return self.client.post("/api/colorize", files={"file": ("x.png", png() if data is None else data, "image/png")}, data=form)

    def test_valid_upload(self):
        reply = self.colorize()
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.json()["strength"], 1.0)

    def test_strength_must_be_finite_and_in_range(self):
        for value in ("nan", "inf", "-1", "0.1", "3"):
            with self.subTest(strength=value):
                self.assertEqual(self.colorize(strength=value).status_code, 400)

    def test_strength_limits_are_accepted(self):
        for value in ("0.5", "1.5"):
            with self.subTest(strength=value):
                self.assertEqual(self.colorize(strength=value).status_code, 200)

    def test_unknown_model_is_rejected(self):
        self.assertEqual(self.colorize(model="no_such_model").status_code, 400)
        self.assertEqual(self.colorize(model="ddcolor").status_code, 200)

    def test_invalid_mode_and_bad_files(self):
        self.assertEqual(self.colorize(mode="hack").status_code, 400)
        self.assertEqual(self.colorize(data=b"not an image").status_code, 400)
        self.assertEqual(self.colorize(data=b"").status_code, 400)

    def test_pixel_limit_checked_from_the_header(self):
        old = server.MAX_PIXELS
        server.MAX_PIXELS = 1000          # 40 x 30 = 1200 điểm ảnh bây giờ là quá lớn
        try:
            reply = self.colorize()
        finally:
            server.MAX_PIXELS = old
        self.assertEqual(reply.status_code, 400)
        self.assertIn("megapixel", reply.json()["detail"])

    def test_api_schema_is_not_published(self):
        for path in ("/openapi.json", "/docs", "/redoc"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_results_cannot_leave_the_output_folder(self):
        for path in ("/results/../README.md", "/results/..%2fREADME.md", "/results/..%5cREADME.md"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def rate(self, result_id, rating="no", areas="sky,skin", consent="false"):
        return self.client.post("/api/feedback", data={"result_id": result_id, "rating": rating,
                                                       "areas": areas, "consent": consent})

    def record(self, result_id):
        path = Path(self.folder.name) / "feedback" / "records" / f"{result_id}.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def saved_images(self):
        return sorted(p.name for p in (Path(self.folder.name) / "feedback" / "images").glob("*.png"))

    def test_feedback_without_consent_keeps_no_image(self):
        result_id = self.colorize(model="ddcolor").json()["id"]
        self.assertEqual(self.rate(result_id).json(), {"ok": True, "images_saved": False})
        record = self.record(result_id)
        self.assertEqual((record["rating"], record["areas"], record["model"], record["mode"]),
                         ("no", ["sky", "skin"], "ddcolor", "natural"))
        self.assertEqual(self.saved_images(), [])

    def test_consent_copies_images_and_can_be_withdrawn(self):
        result_id = self.colorize().json()["id"]
        self.assertTrue(self.rate(result_id, consent="true").json()["images_saved"])
        self.assertEqual(self.saved_images(), [f"{result_id}_color.png", f"{result_id}_gray.png"])
        self.assertFalse(self.rate(result_id, rating="yes", consent="false").json()["images_saved"])
        self.assertEqual(self.saved_images(), [])
        self.assertEqual(self.record(result_id)["areas"], [])          # "yes" không có vùng sai

    def test_bad_feedback_is_rejected(self):
        result_id = self.colorize().json()["id"]
        self.assertEqual(self.rate("000000000000").status_code, 404)
        self.assertEqual(self.rate("../../x").status_code, 404)
        self.assertEqual(self.rate(result_id, rating="maybe").status_code, 400)
        self.assertEqual(self.rate(result_id, areas="sky,nose").status_code, 400)
        self.assertFalse((Path(self.folder.name) / "feedback").exists())

    def test_saved_feedback_is_not_served(self):
        result_id = self.colorize().json()["id"]
        self.rate(result_id, consent="true")
        for path in (f"/results/feedback/images/{result_id}_color.png", f"/results/feedback%2frecords%2f{result_id}.json"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 404)

    def test_password_protects_every_route(self):
        engines = {"vietcolornet": {"engine": FakeEngine(), "label": "VietColorNet"}}
        locked = TestClient(server.create_app(engines, Path(self.folder.name), password="bí-mật"))
        for path in ("/", "/api/status", "/static/app.js", "/results/x.png"):
            with self.subTest(path=path):
                self.assertEqual(locked.get(path).status_code, 401)
        self.assertEqual(locked.post("/api/colorize", files={"file": ("x.png", png(), "image/png")}).status_code, 401)
        self.assertEqual(locked.get("/api/status", auth=("a", "sai")).status_code, 401)
        self.assertEqual(locked.get("/api/status", headers={"Authorization": "Basic ???"}).status_code, 401)
        token = base64.b64encode("ban:bí-mật".encode("utf-8")).decode("ascii")
        self.assertEqual(locked.get("/api/status", headers={"Authorization": f"Basic {token}"}).status_code, 200)

    def test_tunnel_address_is_recognised(self):
        line = "INF |  https://quiet-river-demo-words.trycloudflare.com  |"
        self.assertEqual(share.URL_PATTERN.search(line).group(0), "https://quiet-river-demo-words.trycloudflare.com")
        self.assertIsNone(share.URL_PATTERN.search("failed to request https://api.trycloudflare.com/tunnel"))


if __name__ == "__main__":
    unittest.main()
