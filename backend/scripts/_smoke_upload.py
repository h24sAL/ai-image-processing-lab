"""Smoke-test image upload against API and Vite proxy."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request

from PIL import Image


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (48, 48), (12, 34, 56)).save(buf, format="PNG")
    return buf.getvalue()


def _multipart(data: bytes, filename: str = "smoke.png") -> tuple[bytes, str]:
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    parts = [
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode(),
        data,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    return b"".join(parts), boundary


def post(url: str, body: bytes, boundary: str, timeout: float = 20.0) -> None:
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            payload = json.loads(res.read().decode())
            print(f"OK {url} status={res.status} id={payload.get('image_id')} "
                  f"w={payload.get('info', {}).get('width')}")
    except urllib.error.HTTPError as exc:
        print(f"HTTP {url} {exc.code}: {exc.read()[:300]!r}")
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL {url}: {type(exc).__name__}: {exc}")


def main() -> None:
    body, boundary = _multipart(_png_bytes())
    post("http://127.0.0.1:8000/api/images/upload", body, boundary)
    post("http://127.0.0.1:5173/api/images/upload", body, boundary)


if __name__ == "__main__":
    main()
