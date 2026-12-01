"""Share the local web server with other people through a Cloudflare Quick Tunnel.

Used by ``python server.py --share``. Quick Tunnels need no account; the address changes on every run
and stops working when this program stops. A shared password is optional (``--password``).
"""
import base64
import hmac
import re
import shutil
import subprocess
import threading
from pathlib import Path

from fastapi.responses import Response

URL_PATTERN = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")
WINDOWS_PATHS = (r"C:\Program Files (x86)\cloudflared\cloudflared.exe", r"C:\Program Files\cloudflared\cloudflared.exe")


def require_password(app, password):
    """Ask for the shared password (HTTP Basic, any user name) on every request."""
    expected = password.encode("utf-8")

    @app.middleware("http")
    async def check(request, call_next):
        scheme, _, token = request.headers.get("authorization", "").partition(" ")
        if scheme.lower() == "basic":
            try:
                given = base64.b64decode(token, validate=True).partition(b":")[2]
            except ValueError:
                given = b""
            if hmac.compare_digest(given, expected):
                return await call_next(request)
        return Response("Password required", 401, {"WWW-Authenticate": 'Basic realm="Sac Viet", charset="UTF-8"'})


def find_cloudflared():
    return shutil.which("cloudflared") or next((p for p in WINDOWS_PATHS if Path(p).is_file()), None)


def start_tunnel(port, password, program=None):
    """Start cloudflared in the background and print the public address once it is known."""
    program = program or find_cloudflared()
    if not program:
        raise RuntimeError("Chưa cài cloudflared. Cài bằng: winget install --id Cloudflare.cloudflared")
    process = subprocess.Popen([program, "tunnel", "--url", f"http://127.0.0.1:{port}"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")

    def watch():
        announced, tail = False, []
        for line in process.stdout:              # keep reading, otherwise the pipe fills and cloudflared stalls
            tail = (tail + [line.rstrip()])[-8:]
            match = None if announced else URL_PATTERN.search(line)
            if match:
                announced = True
                lock = (f"  Mật khẩu : {password} (tên đăng nhập gõ gì cũng được)" if password
                        else "  Không có mật khẩu: ai có link đều dùng được.")
                print(f"\n{'=' * 64}\n  Link gửi cho bạn bè : {match.group(0)}\n{lock}\n"
                      f"  Đợi khoảng 30 giây rồi mở. Đóng cửa sổ này là link ngừng hoạt động.\n{'=' * 64}\n", flush=True)
        if not announced:
            print("Không tạo được link Cloudflare. Thông báo cuối:\n" + "\n".join(tail), flush=True)

    threading.Thread(target=watch, daemon=True).start()
    return process
