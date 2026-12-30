"""ONNX model wrappers used by the PPE checker (taken from SmartCCTV detectors.py)."""

from __future__ import annotations

import ast
import collections
import copy
import math
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Det:
    label: str
    score: float
    box: tuple  # x1, y1, x2, y2 in frame pixels (int)
    extra: dict = field(default_factory=dict)


def _is_valid_model(path: Path) -> bool:
    """Return True if `path` exists and is a real model binary (not a Git LFS pointer)."""
    if not path.is_file():
        return False
    try:
        if path.stat().st_size < 1024:
            with open(path, "rb") as f:
                if f.read(32).startswith(b"version https://git-lfs"):
                    return False
            return path.stat().st_size > 0
        return True
    except OSError:
        return False


def _providers(pref: str = "auto"):
    avail = ort.get_available_providers()
    if pref == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in avail and hasattr(ort, "preload_dlls"):
        try:   # load CUDA/cuDNN DLLs from the nvidia-* pip packages (onnxruntime-gpu[cuda,cudnn])
            ort.preload_dlls()
        except Exception as e:
            print(f"[models] could not preload CUDA libraries: {e}")
    order = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    return [p for p in order if p in avail] or ["CPUExecutionProvider"]


def _session(path, providers):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        # Prevent idle ONNX Runtime threads from spinning across multiple loaded models on CPU.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    except Exception:
        pass
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


def _clip_box(x1, y1, x2, y2, w, h):
    return (int(max(0, min(w - 1, x1))), int(max(0, min(h - 1, y1))),
            int(max(0, min(w - 1, x2))), int(max(0, min(h - 1, y2))))


def letterbox(img, size, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), color, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = resized
    return out, r, left, top


# --------------------------------------------------------------------------- RF-DETR
COCO91 = {1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck",
          62: "chair", 67: "dining table", 73: "laptop", 77: "cell phone"}


DENSE_GRID = (3, 3)        # tiles across x, y  (Mall unseen test: count acc 50.2% -> 79.8%)
DENSE_GRID_HEADS = (2, 2)  # enough when the head model also runs (92.1% vs 92.6% with 3x3, about half the time)


class ObjectDetector:
    """RF-DETR (COCO). Returns persons and vehicles only (others are ignored)."""

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, path, providers, size=384):
        self.sess = _session(path, providers)
        self.inp = self.sess.get_inputs()[0].name
        self.size = size

    def __call__(self, frame, conf=0.4, keep=("person", "car", "motorcycle", "bus", "truck", "bicycle")):
        h, w = frame.shape[:2]
        x = cv2.resize(frame, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((x - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        boxes, logits = self.sess.run(None, {self.inp: x})
        boxes, logits = boxes[0], logits[0]                     # [300,4] cxcywh norm, [300,91]
        scores = 1.0 / (1.0 + np.exp(-logits))
        flat = scores.ravel()
        top = np.argsort(-flat)[:300]
        out = []
        for idx in top:
            s = float(flat[idx])
            if s < conf:
                break
            q, c = divmod(int(idx), scores.shape[1])
            name = COCO91.get(c)
            if name is None or name not in keep:
                continue
            cx, cy, bw, bh = boxes[q]
            out.append(Det(name, s, _clip_box((cx - bw / 2) * w, (cy - bh / 2) * h,
                                              (cx + bw / 2) * w, (cy + bh / 2) * h, w, h)))
        return _nms_per_class(out, 0.6)
    
    def detect_dense_persons(self, frame, conf=0.30, zone=None, grid=DENSE_GRID):
        """Fallback dense person scan using zoomed zone crop or 2x1 horizontal overlap halves."""
        return _detect_dense_persons(self, self.size, frame, conf=conf, zone=zone, grid=grid)


DENSE_OVERLAP = 0.25


def _detect_dense_persons(detector, base_size: int, frame, conf=0.30, zone=None,
                          grid=DENSE_GRID, overlap=DENSE_OVERLAP):
    """Overlapping grid-tile scan (zone bbox or full frame) so small/occluded people get enough pixels.
    Boxes cut by an interior tile edge are dropped (the full-frame pass or a neighbour tile covers them)."""
    fh, fw = frame.shape[:2]
    rx1, ry1, rx2, ry2 = 0, 0, fw, fh
    if zone and len(zone) >= 3:
        pts = [[int(p[0] * fw) if p[0] <= 1.0 else int(p[0]),
                int(p[1] * fh) if p[1] <= 1.0 else int(p[1])] for p in zone]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        zx1, zy1, zx2, zy2 = min(xs), min(ys), max(xs), max(ys)
        zw, zh = max(1, zx2 - zx1), max(1, zy2 - zy1)
        rx1, ry1 = max(0, zx1 - int(0.10 * zw)), max(0, zy1 - int(0.12 * zh))
        rx2, ry2 = min(fw, zx2 + int(0.10 * zw)), min(fh, zy2 + int(0.08 * zh))
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw <= 0 or rh <= 0:
        return []
    gx, gy = grid
    if min(rw, rh) < 160:                      # region already small -> one zoomed crop is enough
        gx = gy = 1
    tw = int(rw / (gx - (gx - 1) * overlap)) if gx > 1 else rw
    th = int(rh / (gy - (gy - 1) * overlap)) if gy > 1 else rh
    xs = np.linspace(rx1, rx2 - tw, gx).astype(int) if gx > 1 else [rx1]
    ys = np.linspace(ry1, ry2 - th, gy).astype(int) if gy > 1 else [ry1]
    e = 3
    raw = []
    for x0 in xs:
        for y0 in ys:
            sub = frame[y0:y0 + th, x0:x0 + tw]
            if sub.size == 0:
                continue
            for d in detector(sub, conf=conf, keep=("person",)):
                b = d.box
                if ((b[0] <= e and x0 > rx1) or (b[2] >= tw - e and x0 + tw < rx2) or
                        (b[1] <= e and y0 > ry1) or (b[3] >= th - e and y0 + th < ry2)):
                    continue
                raw.append(Det("person", d.score, (b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0)))
    return merge_persons(raw)


def detect_tiled(detector, frame, grid=(2, 2), overlap=DENSE_OVERLAP, **kw):
    """Any-label grid zoom scan (used for small parked vehicles). Boxes cut by an inner tile edge are dropped."""
    fh, fw = frame.shape[:2]
    gx, gy = grid
    tw, th = int(fw / (gx - (gx - 1) * overlap)), int(fh / (gy - (gy - 1) * overlap))
    out, e = [], 3
    for x0 in np.linspace(0, fw - tw, gx).astype(int):
        for y0 in np.linspace(0, fh - th, gy).astype(int):
            x0, y0 = int(x0), int(y0)
            for d in detector(frame[y0:y0 + th, x0:x0 + tw], **kw):
                b = d.box
                if ((b[0] <= e and x0 > 0) or (b[1] <= e and y0 > 0) or
                        (b[2] >= tw - e and x0 + tw < fw) or (b[3] >= th - e and y0 + th < fh)):
                    continue
                out.append(Det(d.label, d.score, (b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0)))
    return out


def merge_persons(dets, iou=0.45, contain=0.70):
    """Score-ordered NMS that also removes a box mostly contained in a kept one (tile duplicates / partial bodies)."""
    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    keep = []
    for d in sorted(dets, key=lambda x: -x.score):
        ok = True
        for k in keep:
            ix = max(0, min(d.box[2], k.box[2]) - max(d.box[0], k.box[0]))
            iy = max(0, min(d.box[3], k.box[3]) - max(d.box[1], k.box[1]))
            inter = ix * iy
            a, b = area(d.box), area(k.box)
            if inter / max(1, a + b - inter) > iou or inter / max(1, min(a, b)) > contain:
                ok = False
                break
        if ok:
            keep.append(d)
    return keep


def _nms_per_class(dets, iou):
    res = []
    for lbl in {d.label for d in dets}:
        group = [d for d in dets if d.label == lbl]
        rects = [[d.box[0], d.box[1], d.box[2] - d.box[0], d.box[3] - d.box[1]] for d in group]
        idx = cv2.dnn.NMSBoxes(rects, [d.score for d in group], 0.0, iou)
        res += [group[i] for i in np.array(idx).ravel()]
    return res


COCO80 = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck",
          56: "chair", 60: "dining table", 63: "laptop", 67: "cell phone"}
PPE_NAMES = ["Fall-Detected", "Gloves", "Goggles", "Hardhat", "Ladder", "Mask", "NO-Gloves", "NO-Goggles",
             "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person", "Safety Cone", "Safety Vest"]
COCO80_NAMES = [COCO80.get(i, f"coco_{i}") for i in range(80)]


# --------------------------------------------------------------------------- YOLOv8
class YoloV8:
    """Ultralytics YOLOv8 ONNX export (no NMS in graph). Output [1, 4+nc, N]."""

    def __init__(self, path, providers, names, size=640):
        self.sess = _session(path, providers)
        self.inp = self.sess.get_inputs()[0].name
        self.out = self.sess.get_outputs()[0].name
        self.names = names
        self.size = size
        self.feed = {}                                   # extra model inputs

    def __call__(self, frame, conf=0.4, iou=0.45, keep=None, agnostic=False):
        h, w = frame.shape[:2]
        img, r, px, py = letterbox(frame, self.size)
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        pred = self.sess.run([self.out], {self.inp: x, **self.feed})[0][0].T    # [N, 4+nc]
        cls_scores = pred[:, 4:]
        cls = cls_scores.argmax(1)
        sc = cls_scores[np.arange(len(cls)), cls]
        m = sc >= conf
        if keep is not None:
            keep_ids = [i for i, nm in enumerate(self.names) if nm in keep]
            if not keep_ids:
                return []
            m = m & np.isin(cls, keep_ids)
        if not m.any():
            return []
        b, cls, sc = pred[m, :4], cls[m], sc[m]
        x1 = (b[:, 0] - b[:, 2] / 2 - px) / r
        y1 = (b[:, 1] - b[:, 3] / 2 - py) / r
        bw, bh = b[:, 2] / r, b[:, 3] / r
        rects = np.stack([x1, y1, bw, bh], 1).tolist()
        if agnostic:
            idx = cv2.dnn.NMSBoxes(rects, sc.tolist(), conf, iou)
        else:
            idx = cv2.dnn.NMSBoxesBatched(rects, sc.tolist(), cls.tolist(), conf, iou)
        out = []
        for i in np.array(idx).ravel():
            out.append(Det(self.names[int(cls[i])], float(sc[i]),
                           _clip_box(x1[i], y1[i], x1[i] + bw[i], y1[i] + bh[i], w, h)))
        return out


class YoloCocoObjectDetector(YoloV8):
    """YOLO COCO-80 ONNX detector (e.g. person.onnx) matching ObjectDetector's `keep` interface."""

    def __init__(self, path, providers, size=640):
        super().__init__(path, providers, COCO80_NAMES, size=size)

    def __call__(self, frame, conf=0.4, keep=("person", "car", "motorcycle", "bus", "truck", "bicycle"), iou=0.45):
        return super().__call__(frame, conf=conf, iou=iou, keep=keep)

    def far_view(self):
        """The far-view person model stored in the same file (tools/merge_person_models.py), or None."""
        if "far" not in [i.name for i in self.sess.get_overridable_initializers()]:
            return None
        m = copy.copy(self)                              # same session, only the switch differs
        m.feed, m.names = {"far": np.array(True)}, ["person"]
        return m

    def detect_dense_persons(self, frame, conf=0.30, zone=None, grid=DENSE_GRID):
        """Fallback dense person scan using zoomed zone crop or 2x1 horizontal overlap halves."""
        return _detect_dense_persons(self, self.size, frame, conf=conf, zone=zone, grid=grid)

