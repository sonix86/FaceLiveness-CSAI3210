"""Receive a user-approved iPhone Safari camera stream over local HTTPS."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from ipaddress import IPv4Address
from pathlib import Path
import secrets
import socket
import ssl
import threading
import time

from PIL import Image

from .phone_tls import camera_credentials


FRAME_LIMIT = 1_000_000
FRAME_TIMEOUT = 1.2
PAIRING_WINDOW = 60
PAIRING_LIMIT = 25


class LatestFrame:
    def __init__(self, code: str):
        self.code = code.encode("ascii")
        self.changed = threading.Condition()
        self.number = 0
        self.frame = None
        self.received_at = 0.0
        self.closed = False
        self.failed_attempts = 0
        self.pairing_deadline = 0.0
        with BytesIO() as output:
            Image.new("RGB", (640, 480), color=(25, 25, 25)).save(output, "JPEG")
            self.blank = output.getvalue()

    def pairing_status(self, submitted: str) -> int:
        with self.changed:
            now = time.monotonic()
            if now >= self.pairing_deadline:
                self.pairing_deadline = now + PAIRING_WINDOW
                self.failed_attempts = 0
            if self.failed_attempts >= PAIRING_LIMIT:
                return 429
            if not secrets.compare_digest(submitted.encode("utf-8"), self.code):
                self.failed_attempts += 1
                return 403
            return 204

    def publish(self, frame: bytes) -> None:
        with self.changed:
            self.frame = frame
            self.received_at = time.monotonic()
            self.number += 1
            self.changed.notify_all()

    def stream(self):
        number = 0
        while True:
            with self.changed:
                updated = self.changed.wait_for(
                    lambda: self.number != number or self.closed, timeout=FRAME_TIMEOUT
                )
                if self.closed:
                    return
                number = self.number
                fresh = updated and time.monotonic() - self.received_at < FRAME_TIMEOUT
                frame = self.frame if fresh and self.frame else self.blank
            yield frame

    def close(self) -> None:
        with self.changed:
            self.frame = None
            self.closed = True
            self.changed.notify_all()


class CameraHTTPServer(ThreadingHTTPServer):
    def __init__(self, address, handler, frames: LatestFrame, page: bytes = b""):
        super().__init__(address, handler)
        self.frames = frames
        self.page = page

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(5)
        return connection, address


class QuietHandler(BaseHTTPRequestHandler):
    def respond(self, status: int, contents: bytes = b"", content_type: str = "") -> None:
        self.send_response(status)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if content_type:
            self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(contents)))
        self.end_headers()
        if contents:
            self.wfile.write(contents)

    def log_message(self, format, *args):
        pass


class PhoneHandler(QuietHandler):
    def do_GET(self):
        if self.path == "/":
            self.respond(200, self.server.page, "text/html; charset=utf-8")
        else:
            self.respond(404)

    def do_POST(self):
        if self.path != "/frame":
            self.respond(404)
            return

        status = self.server.frames.pairing_status(self.headers.get("X-Camera-Code", ""))
        if status != 204:
            self.respond(status)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= FRAME_LIMIT:
            self.respond(413)
            return
        if self.headers.get_content_type() != "image/jpeg":
            self.respond(415)
            return
        frame = self.rfile.read(length)
        if len(frame) != length or not frame.startswith(b"\xff\xd8") or not frame.endswith(b"\xff\xd9"):
            self.respond(400)
            return
        self.server.frames.publish(frame)
        self.respond(204)


class StreamHandler(QuietHandler):
    def do_GET(self):
        if self.path != "/video":
            self.respond(404)
            return
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            for frame in self.server.frames.stream():
                header = (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(frame)).encode("ascii")
                    + b"\r\n\r\n"
                )
                self.wfile.write(header + frame + b"\r\n")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return


def local_address() -> IPv4Address:
    # The UDP route lookup selects the Windows adapter without sending a packet.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
        client.connect(("192.0.2.1", 9))
        return IPv4Address(client.getsockname()[0])


def serve(args: argparse.Namespace) -> None:
    host = args.host or local_address()
    if host.is_unspecified or host.is_multicast or not (host.is_private or host.is_link_local):
        raise ValueError("Use the specific private IPv4 address of the Windows adapter connected to the iPhone.")
    cert, key, profile = camera_credentials(args.certificate_dir, host)
    code = f"{secrets.randbelow(100_000_000):08d}"
    frames = LatestFrame(code)
    page = Path(__file__).with_name("phone_camera.html").read_bytes()

    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.minimum_version = ssl.TLSVersion.TLSv1_2
    tls.load_cert_chain(certfile=cert, keyfile=key)
    with CameraHTTPServer((str(host), args.https_port), PhoneHandler, frames, page) as phone:
        phone.socket = tls.wrap_socket(phone.socket, server_side=True, do_handshake_on_connect=False)
        with CameraHTTPServer(("127.0.0.1", args.stream_port), StreamHandler, frames) as stream:
            worker = threading.Thread(target=stream.serve_forever, daemon=True)
            worker.start()
            print(f"iPhone trust profile: {profile.resolve()}", flush=True)
            print(f"Open in Safari: https://{host}:{phone.server_port}/", flush=True)
            print(f"Pairing code: {code}", flush=True)
            print(f"Use with --source: http://127.0.0.1:{stream.server_port}/video", flush=True)
            print("Press Ctrl+C to stop.", flush=True)
            try:
                phone.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                frames.close()
                stream.shutdown()
                worker.join()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", type=IPv4Address, help="Windows private IPv4 address visible to the iPhone")
    parser.add_argument("--https-port", type=int, default=8765)
    parser.add_argument("--stream-port", type=int, default=8766, help="Desktop-only MJPEG port")
    parser.add_argument("--certificate-dir", type=Path, default=Path("runs/phone-tls"))
    args = parser.parse_args()
    if not all(1 <= port <= 65535 for port in (args.https_port, args.stream_port)):
        parser.error("Both ports must be between 1 and 65535.")
    try:
        serve(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"phone: {error}\n")


if __name__ == "__main__":
    main()
