"""Smoke-test pipeline run against API and Vite proxy."""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.error
import urllib.request

from PIL import Image


def png_bytes(w: int = 48, h: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (12, 34, 56)).save(buf, format="PNG")
    return buf.getvalue()


def multipart(data: bytes, filename: str = "smoke.png") -> tuple[bytes, str]:
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    body = (
        f"--{boundary}\r\n".encode()
        + (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode()
        + data
        + f"\r\n--{boundary}--\r\n".encode()
    )
    return body, boundary


def post_json(url: str, payload: dict, timeout: float = 120.0):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            body = res.read()
            ms = (time.perf_counter() - t0) * 1000
            return res.status, json.loads(body.decode()), ms, None
    except urllib.error.HTTPError as exc:
        ms = (time.perf_counter() - t0) * 1000
        try:
            detail = exc.read().decode()[:500]
        except Exception:  # noqa: BLE001
            detail = str(exc)
        return exc.code, None, ms, detail
    except Exception as exc:  # noqa: BLE001
        ms = (time.perf_counter() - t0) * 1000
        return None, None, ms, f"{type(exc).__name__}: {exc}"


def main() -> None:
    raw = png_bytes()
    b64 = base64.b64encode(raw).decode()
    body, boundary = multipart(raw)

    req = urllib.request.Request(
        "http://127.0.0.1:8000/api/images/upload",
        data=body,
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as res:
        up = json.loads(res.read().decode())
        up_ms = (time.perf_counter() - t0) * 1000
        print(
            f"UPLOAD_DIRECT status={res.status} ms={up_ms:.0f} "
            f"id={up.get('image_id')} {up['info']['width']}x{up['info']['height']} "
            f"preview_len={len(up.get('preview_base64') or '')}"
        )

    steps = [
        {"algorithm_id": "grayscale", "parameters": {}},
        {"algorithm_id": "gaussian", "parameters": {}},
        {"algorithm_id": "otsu", "parameters": {}},
    ]
    payload = {
        "image_base64": b64,
        "steps": steps,
        "keep_intermediates": True,
        "evaluate": True,
    }

    status, result, ms, err = post_json(
        "http://127.0.0.1:8000/api/pipeline/run", payload
    )
    has_out = bool(result and result.get("output_base64"))
    has_metrics = result is not None and result.get("metrics") is not None
    print(
        f"PIPELINE_DIRECT status={status} ms={ms:.0f} "
        f"output_base64={has_out} metrics={has_metrics} err={err}"
    )
    if result:
        print(f"  keys={sorted(result.keys())}")
        m = result.get("metrics")
        if isinstance(m, dict):
            print(f"  metrics_keys={list(m.keys())[:12]}")
        inter = result.get("intermediates")
        print(f"  intermediates={len(inter) if inter else 0}")

    status2, result2, ms2, err2 = post_json(
        "http://127.0.0.1:5173/api/pipeline/run", payload
    )
    has_out2 = bool(result2 and result2.get("output_base64"))
    has_metrics2 = result2 is not None and result2.get("metrics") is not None
    print(
        f"PIPELINE_PROXY status={status2} ms={ms2:.0f} "
        f"output_base64={has_out2} metrics={has_metrics2} err={err2}"
    )

    for algo in ("morph_tophat", "frangi"):
        p = {
            "image_base64": b64,
            "steps": [{"algorithm_id": algo, "parameters": {}}],
            "keep_intermediates": False,
            "evaluate": False,
        }
        st, r, mms, e = post_json(
            "http://127.0.0.1:8000/api/pipeline/run", p, timeout=30
        )
        ok = st == 200 and bool(r and r.get("output_base64"))
        print(f"OPTIONAL_{algo} status={st} ms={mms:.0f} ok={ok} err={e}")


if __name__ == "__main__":
    main()
