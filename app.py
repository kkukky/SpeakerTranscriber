"""화자별 받아쓰기: 이 PC 안에서만 도는 작은 서버와 창."""
import json
import mimetypes
import os
import secrets
import shutil
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import engine

HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
TOKEN = secrets.token_urlsafe(24)
PLAYABLE = {".mp4", ".m4v", ".mov", ".webm", ".mp3", ".wav", ".m4a", ".ogg", ".aac", ".flac"}
state = {"file": None, "play": None, "job": {"running": False}}
work = Path(tempfile.mkdtemp(prefix="speakertranscriber_"))
window = None


def run_job(count, words):
    job = state["job"]

    def progress(step, pct):
        job.update(step=step, pct=pct)

    try:
        src = state["file"]
        job["result"] = engine.analyze(src, count, words, progress)
        if src.suffix.lower() not in PLAYABLE:
            progress("재생용 음성 만드는 중", 100)
            write_wav(work / "play.wav", engine.load_audio(src))
            state["play"] = work / "play.wav"
    except Exception as e:
        job["error"] = str(e)
    job["running"] = False


def write_wav(path, audio):
    import wave
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(engine.SR)
        w.writeframes((audio.clip(-1, 1) * 32767).astype("<i2").tobytes())


def write_file(path, kind, stats, rows):
    if kind == "txt":
        top = "\r\n".join(": ".join(map(str, r)) if len(r) == 2 else " | ".join(map(str, r)) for r in stats)
        head, body = rows[0], rows[1:]
        talk = "\r\n\r\n".join(
            f"[{r[0]}] {r[1]}\r\n" + "\r\n".join(
                (f"{head[k + 2]}: " if len(head) > 3 else "") + t for k, t in enumerate(r[2:]))
            for r in body)
        Path(path).write_text(f"{top}\r\n\r\n[대화 내용]\r\n{talk}", encoding="utf-8-sig", newline="")
        return
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    book = Workbook()
    summary = book.active
    summary.title = "통계"
    talk = book.create_sheet("대화 내용")
    for sheet, data, widths in ((summary, stats, [24, 28, 14, 12, 16, 16]), (talk, rows, [10, 14, 60, 60])):
        for r, row in enumerate(data, 1):
            for c, value in enumerate(row, 1):
                cell = sheet.cell(r, c, value)
                if isinstance(value, str):
                    cell.data_type = "s"  # '='로 시작해도 수식이 되지 않게
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for i, width in enumerate(widths):
            sheet.column_dimensions["ABCDEF"[i]].width = width
    for cell in talk[1]:
        cell.font = Font(bold=True)
    book.save(path)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, kind="application/json", code=200):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        q = parse_qs(urlsplit(self.path).query)
        host = self.headers.get("Host", "").split(":")[0]
        ok = host == "127.0.0.1" and secrets.compare_digest(q.get("t", [""])[0], TOKEN)
        if not ok:
            self.reply({"error": "forbidden"}, code=403)
        return ok

    def do_GET(self):
        if not self.allowed():
            return
        route = urlsplit(self.path).path
        if route == "/":
            self.reply((HERE / "ui.html").read_bytes(), "text/html; charset=utf-8")
        elif route == "/progress":
            self.reply(state["job"])
        elif route == "/media" and state["play"]:
            self.send_media(state["play"])
        else:
            self.reply({"error": "not found"}, code=404)

    def send_media(self, path):
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            if a:
                start, end = int(a), min(int(b), size - 1) if b else size - 1
            elif b:
                start = max(0, size - int(b))
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(max(0, end - start + 1)))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    block = f.read(min(left, 1 << 18))
                    if not block:
                        break
                    self.wfile.write(block)
                    left -= len(block)
        except (BrokenPipeError, ConnectionError):
            pass

    def do_POST(self):
        if not self.allowed():
            return
        route = urlsplit(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        if state["job"].get("running"):
            self.close_connection = True
            return self.reply({"error": "분석 중입니다. 끝난 뒤에 해 주세요."}, code=409)
        if route == "/upload":
            name = Path(unquote(self.headers.get("X-Name", "file"))).name
            path = work / ("input" + Path(name).suffix.lower())
            with open(path, "wb") as f:
                left = length
                while left > 0:
                    block = self.rfile.read(min(left, 1 << 20))
                    if not block:
                        break
                    f.write(block)
                    left -= len(block)
            state.update(file=path, play=path, job={"running": False})
            return self.reply({"ok": True})
        body = json.loads(self.rfile.read(length) or b"{}")
        if route == "/analyze" and state["file"]:
            state["job"] = {"running": True, "step": "준비 중", "pct": 0}
            threading.Thread(target=run_job, args=(body.get("count", 0), body.get("words", [])), daemon=True).start()
            return self.reply({"ok": True})
        if route == "/save":
            return self.reply(self.save(body))
        self.reply({"error": "not found"}, code=404)

    def save(self, body):
        kind = "xlsx" if body.get("kind") == "xlsx" else "txt"
        name = f"{Path(body.get('name') or '받아쓰기').name}.{kind}"
        try:
            if window is None:
                path = work / name
            else:
                import webview
                path = window.create_file_dialog(webview.SAVE_DIALOG, save_filename=name)
                if not path:
                    return {"status": "cancel"}
                path = path if isinstance(path, str) else path[0]
            write_file(path, kind, body["stats"], body["rows"])
        except PermissionError:
            return {"status": "error", "message": "파일이 열려 있거나 저장할 수 없는 위치입니다."}
        except Exception as e:
            return {"status": "error", "message": str(e)}
        return {"status": "ok"}


def serve():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/?t={TOKEN}"


def selftest(src, out):
    """빌드 서버 점검용: 실제 분석과 저장까지 해 보고 결과를 파일로 남긴다."""
    try:
        result = engine.analyze(src, 0, ["지점장님"])
        rows = [["시간", "화자", "chunk-32", "chunk-64"]] + [
            [str(l["start"]), str(l["s"] + 1), l["a"], l["b"]] for l in result["lines"]]
        for kind in ("txt", "xlsx"):
            write_file(work / f"t.{kind}", kind, [["파일 이름", "selftest"]], rows)
        Path(out).write_text(json.dumps({"ok": True, **result}, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception:
        import traceback
        Path(out).write_text(traceback.format_exc(), encoding="utf-8")
        return 1


def main():
    global window
    if len(sys.argv) == 4 and sys.argv[1] == "--selftest":
        return selftest(sys.argv[2], sys.argv[3])
    import webview
    server, url = serve()
    window = webview.create_window("화자별 받아쓰기", url, width=1100, height=850, text_select=True)
    if len(sys.argv) == 3 and sys.argv[1] == "--uitest":
        def check():
            ok = window.evaluate_js("!!document.getElementById('go') && window.appReady === true")
            Path(sys.argv[2]).write_text(f"{ok} {webview.renderer}", encoding="utf-8")
            window.destroy()
        window.events.loaded += lambda: threading.Thread(target=check, daemon=True).start()
    webview.start()
    server.shutdown()
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
