"""One-click model pack / capability bootstrap."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2


def _models_root() -> Path:
    return Path(__file__).resolve().parents[2] / "models"


@dataclass
class Capability:
    id: str
    name: str
    status: str
    detail: str
    enabled: bool = False


@dataclass
class BootstrapReport:
    models_dir: str
    capabilities: list[Capability] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    manifest: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "models_dir": self.models_dir,
            "capabilities": [asdict(c) for c in self.capabilities],
            "actions": self.actions,
            "manifest": self.manifest,
        }


class ModelPackService:
    def status(self) -> dict[str, Any]:
        root = _models_root()
        root.mkdir(parents=True, exist_ok=True)
        manifest_path = root / "manifest.json"
        manifest = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                manifest = {}

        caps = [
            self._haar_cap(),
            self._hog_cap(),
            self._contour_cap(),
            self._tesseract_cap(),
            self._onnx_cap(root),
            self._opencv_version_cap(),
        ]
        return {
            "models_dir": str(root),
            "manifest": manifest,
            "capabilities": [asdict(c) for c in caps],
        }

    def bootstrap(self) -> dict[str, Any]:
        root = _models_root()
        root.mkdir(parents=True, exist_ok=True)
        actions: list[str] = []

        haar = self._haar_cap()
        hog = self._hog_cap()
        contour = self._contour_cap()
        tesseract = self._tesseract_cap()
        onnx = self._onnx_cap(root)
        cv_cap = self._opencv_version_cap()

        if haar.enabled:
            actions.append("Haar cascades available (OpenCV 4.x data).")
        else:
            actions.append(
                "Haar unavailable on this OpenCV build. "
                "Use opencv-python-headless<5 or rely on contour/HOG fallbacks."
            )
        if hog.enabled:
            actions.append("HOG people detector available.")
        else:
            actions.append("HOG unavailable; contour_detection remains enabled.")

        actions.append("Contour object detection is always enabled.")
        if not tesseract.enabled:
            actions.append("OCR: pip install pytesseract + install Tesseract OCR binary.")
        if not onnx.enabled:
            actions.append("ONNX: pip install onnxruntime and place models/yolo.onnx.")

        readme = root / "README.md"
        readme.write_text(
            "# Model Pack\n\n"
            "- Recommended: `opencv-python-headless>=4.10,<5` for Haar/HOG\n"
            "- Always available: contour_detection\n"
            "- Optional: pytesseract, onnxruntime + yolo.onnx\n"
            f"- Detected OpenCV: {cv2.__version__}\n",
            encoding="utf-8",
        )
        actions.append("Updated models/README.md")

        manifest = {
            "version": 1,
            "opencv_version": cv2.__version__,
            "builtin": {
                "haar_cascade": haar.enabled,
                "hog_people": hog.enabled,
                "contour_detection": True,
            },
            "optional": {
                "tesseract": tesseract.enabled,
                "onnxruntime": onnx.enabled,
                "yolo_onnx_present": (root / "yolo.onnx").exists(),
            },
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        actions.append("Wrote models/manifest.json")

        return BootstrapReport(
            models_dir=str(root),
            capabilities=[cv_cap, haar, hog, contour, tesseract, onnx],
            actions=actions,
            manifest=manifest,
        ).to_dict()

    def _opencv_version_cap(self) -> Capability:
        major = int(cv2.__version__.split(".")[0])
        ok = major < 5
        return Capability(
            id="opencv",
            name="OpenCV Runtime",
            status="recommended" if ok else "limited",
            detail=f"version={cv2.__version__}"
            + ("" if ok else " (Haar/HOG removed in OpenCV 5 headless)"),
            enabled=True,
        )

    def _contour_cap(self) -> Capability:
        return Capability(
            id="contour_detection",
            name="Contour Object Detection",
            status="ready",
            detail="Built-in classical detector (always available)",
            enabled=True,
        )

    def _haar_cap(self) -> Capability:
        if not hasattr(cv2, "CascadeClassifier"):
            return Capability(
                id="haar_cascade",
                name="Haar Cascade",
                status="unsupported_build",
                detail="cv2.CascadeClassifier missing (use OpenCV 4.x)",
                enabled=False,
            )
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        ok = Path(path).exists()
        return Capability(
            id="haar_cascade",
            name="Haar Cascade (OpenCV bundled)",
            status="ready" if ok else "missing_xml",
            detail=path,
            enabled=ok,
        )

    def _hog_cap(self) -> Capability:
        if not hasattr(cv2, "HOGDescriptor"):
            return Capability(
                id="hog_people",
                name="HOG People Detector",
                status="unsupported_build",
                detail="cv2.HOGDescriptor missing (use OpenCV 4.x)",
                enabled=False,
            )
        try:
            hog = cv2.HOGDescriptor()
            hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            return Capability(
                id="hog_people",
                name="HOG People Detector (OpenCV bundled)",
                status="ready",
                detail="cv2.HOGDescriptor_getDefaultPeopleDetector",
                enabled=True,
            )
        except Exception as exc:  # noqa: BLE001
            return Capability(
                id="hog_people",
                name="HOG People Detector",
                status="error",
                detail=str(exc),
                enabled=False,
            )

    def _tesseract_cap(self) -> Capability:
        try:
            import pytesseract  # noqa: F401

            return Capability(
                id="tesseract",
                name="Tesseract OCR",
                status="python_package_present",
                detail="pytesseract import ok (system binary still required)",
                enabled=True,
            )
        except Exception:
            return Capability(
                id="tesseract",
                name="Tesseract OCR",
                status="missing",
                detail="pip install pytesseract + install Tesseract OCR",
                enabled=False,
            )

    def _onnx_cap(self, root: Path) -> Capability:
        try:
            import onnxruntime  # noqa: F401

            yolo = (root / "yolo.onnx").exists()
            return Capability(
                id="onnxruntime",
                name="ONNX Runtime",
                status="ready" if yolo else "runtime_only",
                detail="yolo.onnx found" if yolo else "runtime present; add models/yolo.onnx",
                enabled=True,
            )
        except Exception:
            return Capability(
                id="onnxruntime",
                name="ONNX Runtime",
                status="missing",
                detail="pip install onnxruntime",
                enabled=False,
            )
