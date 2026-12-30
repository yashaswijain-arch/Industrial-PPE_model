"""PPE check on a video file, webcam or RTSP stream.

    python run_ppe.py video.mp4                      # show window
    python run_ppe.py 0                              # webcam
    python run_ppe.py video.mp4 --save out.mp4       # also save the result
    python run_ppe.py video.mp4 --required "Hardhat,Safety Vest,Gloves"

Red box: something missing (worn items in green, missing in red). Green box: PPE OK.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import onnxruntime as ort

from ppe.detectors import PPE_NAMES, YoloCocoObjectDetector, YoloV8, detect_tiled
from ppe.ppe import (PPEWatch, _name, add_ppe_persons, check_falls, check_workers, enhance_low_light,
                     vest_by_color, wbf)

HERE = Path(__file__).resolve().parent


def load_models(models_dir: Path):
    prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    person = YoloCocoObjectDetector(models_dir / "person.onnx", prov)
    ppe = YoloV8(models_dir / "ppe.onnx", prov, PPE_NAMES, size=640)
    print("providers:", prov)
    return person, ppe


def draw(img, workers, falls):
    red, green = (0, 0, 255), (0, 200, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for w in workers:
        x1, y1, x2, y2 = [int(v) for v in w.box]
        miss = sorted(set(w.extra.get("missing", [])) | set(w.extra.get("unknown", [])))
        if miss:
            parts = [(_name(n), green) for n in w.extra.get("worn", []) if n not in miss] + \
                    [("NO " + _name(n), red) for n in miss]
            box_c = red
        else:
            parts, box_c = [("PPE OK", green)], green
        cv2.rectangle(img, (x1, y1), (x2, y2), box_c, 2)
        ty = y1 - 5 if y1 >= 35 else y1 + 18
        x = x1 + 2
        for i, (t, c) in enumerate(parts):
            t = t + (", " if i < len(parts) - 1 else "")
            (tw, th), _ = cv2.getTextSize(t, font, 0.5, 2)
            cv2.rectangle(img, (x - 1, ty - th - 3), (x + tw + 1, ty + 4), (0, 0, 0), -1)
            cv2.putText(img, t, (x, ty), font, 0.5, c, 2, cv2.LINE_AA)
            x += tw
    for f in falls:
        x1, y1, x2, y2 = [int(v) for v in f.box]
        cv2.rectangle(img, (x1, y1), (x2, y2), red, 3)
        cv2.putText(img, f"FALL {f.score:.2f}", (x1 + 2, max(15, y1 - 5)), font, 0.6, red, 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="video file, webcam index (0) or rtsp:// url")
    ap.add_argument("--required", default="Hardhat,Safety Vest", help="items every worker must wear")
    ap.add_argument("--save", default="", help="save the annotated video here (.mp4)")
    ap.add_argument("--no-show", action="store_true", help="do not open a window")
    ap.add_argument("--models", default=str(HERE / "models"))
    a = ap.parse_args()

    th = {"ppe_site": "custom", "ppe_required": a.required, "ppe_conf": 0.40, "ppe_worn_conf": 0.30,
          "ppe_weak_conf": 0.20, "ppe_missing_if_unseen": True, "ppe_hold_s": 8.0, "ppe_display_s": 1.5,
          "fall_conf": 0.55}
    person_m, ppe_m = load_models(Path(a.models))
    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.source}")
    writer, watch, next_zoom = None, PPEWatch(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        pframe = enhance_low_light(frame, 60)                       # dark footage only
        persons = person_m(frame, conf=0.4, keep=("person",))
        gear = [d for d in ppe_m(pframe, conf=0.20)]
        small = any((p.box[3] - p.box[1]) < 120 for p in persons)
        if small and now >= next_zoom:                              # far workers: 2x2 zoom once a second
            next_zoom = now + 1.0
            gear += detect_tiled(ppe_m, pframe, conf=0.40)
        gear = wbf(gear, 0.55)
        base, _ = add_ppe_persons(persons, gear, 0.5)
        workers, _ = check_workers(base, gear, th, frame.shape[:2])
        workers = vest_by_color(workers, frame, 0.15)
        events = watch.update(workers, th, now)
        falls, _ = check_falls(gear, th)
        for e in events:
            print(time.strftime("%H:%M:%S"), "PPE violation:", ", ".join(e.get("missing", [])))
        out = draw(frame, workers, falls)
        if a.save:
            if writer is None:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out.shape[1], out.shape[0]))
            writer.write(out)
        if not a.no_show:
            cv2.imshow("PPE", out)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    cap.release()
    if writer is not None:
        writer.release()
    if not a.no_show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
