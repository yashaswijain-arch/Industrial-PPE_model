"""PPE compliance: match ppe.onnx gear boxes to the people found by person.onnx.

ppe.onnx classes (Combined PPE dataset): Fall-Detected, Gloves, Goggles, Hardhat, Ladder, Mask, NO-Gloves,
NO-Goggles, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Cone, Safety Vest.
The dataset has few Person labels, so worker boxes come from person.onnx; ppe.onnx only gives the gear.
A worker breaks the rules for an item only when the model sees the "NO-" box for it. Gear that is not seen at all
(too small, turned away) gives "unknown", not a violation, unless ppe_missing_if_unseen is on.
"""
from __future__ import annotations

from .detectors import Det

GEAR = ("Hardhat", "Safety Vest", "Gloves", "Goggles", "Mask")
# part of the body (top..bottom, as share of person height) where each item's centre may lie
BODY_BAND = {"Hardhat": (-0.15, 0.30), "Goggles": (-0.05, 0.30), "Mask": (-0.05, 0.35),
             "Safety Vest": (0.10, 0.80), "Gloves": (0.15, 1.05)}
DEFAULT_REQUIRED = ("Hardhat", "Safety Vest")
WEAK_OK = ("Hardhat",)      # items that may pass on a weak score (vest has its own colour check)


def _gear_of(label: str):
    """('Hardhat', True) for Hardhat, ('Hardhat', False) for NO-Hardhat, None for other classes."""
    neg = label.startswith("NO-")
    name = label[3:] if neg else label
    return (name, not neg) if name in GEAR else None


def hivis_share(frame, box) -> float:
    """Share of fluorescent orange / yellow-green pixels on the torso (chest area of the person box)."""
    import cv2
    import numpy as np
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    if h < 20 or w < 8:
        return 0.0
    crop = frame[max(0, int(y1 + 0.2 * h)):int(y1 + 0.55 * h), max(0, int(x1 + 0.2 * w)):int(x2 - 0.2 * w)]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((H >= 3) & (H <= 22) & (S >= 150) & (V >= 170)) | ((H >= 25) & (H <= 45) & (S >= 120) & (V >= 160))
    return float(np.mean(m))


def vest_by_color(workers, frame, min_share=0.15):
    """Vest not found by the model (e.g. seen from the back) but the torso is hi-vis orange/yellow -> worn.
    Not used when the model really saw NO-Safety Vest on that worker."""
    if min_share <= 0:
        return workers
    for w in workers:
        e = w.extra
        if "Safety Vest" in e.get("no_seen", []):
            continue
        if ("Safety Vest" in e.get("missing", []) or "Safety Vest" in e.get("unknown", [])) \
                and hivis_share(frame, w.box) >= min_share:
            e["missing"] = [m for m in e["missing"] if m != "Safety Vest"]
            e["unknown"] = [m for m in e.get("unknown", []) if m != "Safety Vest"]
            e["worn"] = sorted(set(e.get("worn", [])) | {"Safety Vest"})
    return workers


# what each kind of site needs; ppe_site picks one, "custom" (or unset) uses ppe_required
SITE_REQUIRED = {
    "construction": ("Hardhat", "Safety Vest"),
    "industrial": ("Gloves", "Goggles"),
    "warehouse": ("Safety Vest", "Gloves"),
}


def required_items(th) -> tuple:
    site = str(th.get("ppe_site", "custom")).strip().lower()
    if site in SITE_REQUIRED:
        return SITE_REQUIRED[site]
    req = th.get("ppe_required", DEFAULT_REQUIRED)
    if isinstance(req, str):
        req = [r.strip() for r in req.split(",")]
    return tuple(r for r in req if r in GEAR) or DEFAULT_REQUIRED


def _fits(person_box, item_box, name) -> float:
    """How well an item belongs to a person: 0 = not at all, otherwise share of the item inside the person (+ band)."""
    px1, py1, px2, py2 = person_box
    ix1, iy1, ix2, iy2 = item_box
    ph, pw = max(1.0, py2 - py1), max(1.0, px2 - px1)
    cx, cy = (ix1 + ix2) / 2.0, (iy1 + iy2) / 2.0
    if not (px1 - 0.15 * pw <= cx <= px2 + 0.15 * pw):
        return 0.0
    lo, hi = BODY_BAND[name]
    rel = (cy - py1) / ph
    if not (lo <= rel <= hi):
        return 0.0
    ex1, ey1, ex2, ey2 = px1 - 0.15 * pw, py1 - 0.15 * ph, px2 + 0.15 * pw, py2 + 0.05 * ph
    iw = max(0.0, min(ix2, ex2) - max(ix1, ex1))
    ih = max(0.0, min(iy2, ey2) - max(iy1, ey1))
    area = max(1.0, (ix2 - ix1) * (iy2 - iy1))
    return iw * ih / area


HEAD_ITEMS = ("Hardhat", "Goggles", "Mask")


SMALL_GEAR = ("Gloves", "Goggles", "Mask")


def visible_items(box, frame_shape, small_min_px=200.0):
    """Items whose body part can be in view. Head cut by the top edge -> no head items; a wide, short box
    (only arms / hands in view, e.g. close-up of a machine) -> only Gloves; a far / small worker (shorter than
    small_min_px) -> no small gear (gloves, goggles, mask are a few pixels there). Without frame_shape: all items."""
    items = set(GEAR)
    if frame_shape is None:
        return items
    x1, y1, x2, y2 = box
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    if h / w < 0.9:
        items = {"Gloves"}
    else:
        if y1 <= 3:
            items -= set(HEAD_ITEMS)
        if h / w < 1.8:  # only upper body in view (legs hidden by machines etc.): hands are usually hidden too
            items.discard("Gloves")
    if h < small_min_px:
        items -= set(SMALL_GEAR)
    return items


def check_workers(persons, ppe_dets, th, frame_shape=None):
    """Returns (worker_dets, events). worker_dets are 'ppe_worker' boxes with extra['missing'/'worn'/'unknown'].
    With frame_shape, items whose body part is out of view are not reported as unknown, and a worker with
    nothing to say (no gear seen, nothing checkable) gets no box at all."""
    req = required_items(th)
    conf = float(th.get("ppe_conf", 0.40))
    per_cls = th.get("ppe_class_conf") or {}           # e.g. {"NO-Gloves": 0.6}: tuned per class for few false alerts
    min_h = float(th.get("ppe_min_person_px", 40))
    unseen_bad = bool(th.get("ppe_missing_if_unseen", False))
    workers = [p for p in persons if p.label == "person" and (p.box[3] - p.box[1]) >= min_h]
    state = [dict(worn=set(), missing=set(), weak=set(), no_weak=set()) for _ in workers]

    # "worn" gear may pass at a lower score than "NO-x": a missed helmet makes a false alert, a weak helmet does not
    worn_conf = float(th.get("ppe_worn_conf", 0.30))
    weak_conf = float(th.get("ppe_weak_conf", 0.20))   # weaker still: counts only if the model saw no "NO-x" for it
    for d in ppe_dets:
        g = _gear_of(d.label)
        if g is None:
            continue
        name, worn = g
        if worn and name in WEAK_OK and weak_conf <= d.score < float(per_cls.get(d.label, worn_conf)):
            kind = "weak"
        elif not worn and weak_conf <= d.score < float(per_cls.get(d.label, conf)):
            kind = "no_weak"                          # a soft "NO-x": not an alert, but it blocks a weak x
        elif d.score < float(per_cls.get(d.label, worn_conf if worn else conf)):
            continue
        else:
            kind = "worn" if worn else "missing"
        best, best_fit = None, 0.5
        for i, p in enumerate(workers):
            f = _fits(p.box, d.box, name)
            if f > best_fit:
                best, best_fit = i, f
        if best is not None:
            state[best][kind].add(name)

    out, events = [], []
    for p, s in zip(workers, state):
        s["worn"] |= s["weak"] - s["missing"] - s["no_weak"]       # weak helmet / vest with no "NO-" against it -> worn
        worn = {n for n in s["worn"] if n in req}
        missing = {n for n in s["missing"] if n in req and n not in worn}     # a seen item beats a "NO-" guess
        unknown = (set(req) - worn - missing) & visible_items(p.box, frame_shape,
                                                              float(th.get("ppe_small_gear_min_px", 200)))
        if frame_shape is not None and (p.box[3] - p.box[1]) < float(th.get("ppe_unseen_min_px", 150)):
            unknown = set()          # small / far worker (drone, wide shot): only say NO when the model really sees "NO-x"
        if frame_shape is not None and not (worn or missing or unknown):
            continue
        if unseen_bad:
            missing |= unknown
            unknown = set()
        no_seen = sorted(n for n in s["missing"] if n in req and n not in worn)   # the model really saw "NO-x"
        w = Det("ppe_worker", p.score, p.box, {"missing": sorted(missing), "worn": sorted(worn), "unknown": sorted(unknown),
                                               "no_seen": no_seen,
                                               "no_soft": sorted((s["missing"] | s["no_weak"]) - worn)})
        out.append(w)
        if missing:
            events.append({"type": "ppe_violation", "missing": sorted(missing), "_key": "ppe_" + "_".join(sorted(missing))})
    return out, events


def zoom_workers(model, frame, workers, conf, max_n=4, start=0):
    """Run the PPE model on each worker's own crop (padded), so small gear (gloves, goggles, mask) gets more pixels.
    Up to max_n workers per call, taken in turn from `start` (biggest first). Boxes come back in frame pixels."""
    fh, fw = frame.shape[:2]
    ws = sorted((p for p in workers if p.label == "person"), key=lambda p: -(p.box[3] - p.box[1]))
    if not ws:
        return [], 0
    pick = [ws[(start + i) % len(ws)] for i in range(min(max_n, len(ws)))]
    out = []
    for p in pick:
        x1, y1, x2, y2 = p.box
        pw, ph = x2 - x1, y2 - y1
        cx1, cy1 = max(0, int(x1 - 0.15 * pw)), max(0, int(y1 - 0.15 * ph))
        cx2, cy2 = min(fw, int(x2 + 0.15 * pw)), min(fh, int(y2 + 0.05 * ph))
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            continue
        for d in model(frame[cy1:cy2, cx1:cx2], conf=conf):
            b = d.box
            out.append(Det(d.label, d.score, (b[0] + cx1, b[1] + cy1, b[2] + cx1, b[3] + cy1)))
    return out, (start + len(pick)) % len(ws)


def add_ppe_persons(persons, gear, min_conf=0.5, max_iou=0.3):
    """Workers that person.onnx missed (seated, masked, half behind a machine) but the PPE model sees as 'Person'.
    Returns (all workers, the added ones)."""
    base = [p for p in persons if p.label == "person"]
    extra = []
    for d in sorted((d for d in gear if d.label == "Person" and d.score >= min_conf), key=lambda d: -d.score):
        if all(_iou(d.box, p.box) < max_iou for p in base + extra):
            extra.append(Det("person", d.score, d.box, {"from": "ppe"}))
    return list(persons) + extra, extra


def collect_reasons(gear, added_persons, conf, low=0.25):
    """Why this frame is worth keeping for the next training round (active learning):
    gear the model is unsure about (low <= score < conf), or workers person.onnx missed."""
    r = sorted({f"unsure:{d.label}" for d in gear if d.label != "Person" and low <= d.score < conf})
    if added_persons:
        r.append(f"person_missed:{len(added_persons)}")
    return r


def flip_tta(model, frame, conf):
    """Test-time augmentation: the PPE model on the mirrored frame, boxes mapped back. One extra model run."""
    w = frame.shape[1]
    out = []
    for d in model(frame[:, ::-1].copy(), conf=conf):
        x1, y1, x2, y2 = d.box
        out.append(Det(d.label, d.score, (w - x2, y1, w - x1, y2)))
    return out


def wbf(dets, iou_thr=0.55):
    """Weighted Boxes Fusion per class: boxes of one class that overlap (IoU >= iou_thr) become one box, the
    score-weighted mean of them; score = mean score, a little higher when several views agree.
    Used to merge full frame + tiles + worker zoom + flip, instead of keeping just the top box (NMS)."""
    out = []
    for lbl in {d.label for d in dets}:
        groups = []                                    # [ [sum_w, sum_box(4), scores] ]
        for d in sorted((d for d in dets if d.label == lbl), key=lambda d: -d.score):
            for g in groups:
                fb = [v / g[0] for v in g[1]]
                if _iou(fb, d.box) >= iou_thr:
                    g[0] += d.score; g[1] = [a + d.score * b for a, b in zip(g[1], d.box)]; g[2].append(d.score)
                    break
            else:
                groups.append([d.score, [d.score * v for v in d.box], [d.score]])
        for sw, sb, sc in groups:
            s = sum(sc) / len(sc)
            s = min(1.0, s * (1.0 + 0.1 * (len(sc) - 1)))
            out.append(Det(lbl, s, tuple(v / sw for v in sb)))
    return out


def enhance_low_light(frame, dark_below=90.0, clip=2.5):
    """Dark frame (mean brightness < dark_below, 0..255): CLAHE on the L channel, so gear in foundries / dim
    warehouses gets contrast. Bright frames come back unchanged (no cost). dark_below <= 0 turns it off."""
    import cv2
    if frame is None or dark_below <= 0:
        return frame
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    if float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) >= dark_below:
        return frame
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def check_falls(ppe_dets, th):
    fall_conf = float(th.get("fall_conf", 0.55))
    max_hw = float(th.get("fall_max_hw", 0.7))   # a lying person is wide; a seated / bent worker is not
    falls = [Det("fall", d.score, d.box) for d in ppe_dets if d.label == "Fall-Detected" and d.score >= fall_conf
             and (d.box[3] - d.box[1]) <= max_hw * (d.box[2] - d.box[0])]
    events = [{"type": "fall", "score": round(max(f.score for f in falls), 3)}] if falls else []
    return falls, events


def worker_text(d) -> tuple[str, tuple]:
    """Label and BGR colour for a ppe_worker box."""
    """Simple on purpose: red 'NO ...' at once for every item not worn (worn items listed too), green 'PPE OK'
    when everything is worn. Alerts / clips still wait for the steady check in PPEWatch."""
    miss = list(d.extra.get("missing", [])) + list(d.extra.get("unknown", []))
    worn = list(d.extra.get("worn", []))
    if not miss:
        return "PPE OK", (0, 200, 0)
    txt = "NO " + ", ".join(_name(n) for n in sorted(set(miss)))
    if worn:
        txt = "Has " + ", ".join(_name(n) for n in worn) + " | " + txt
    return txt, (0, 0, 255)


def _name(n):
    return "Vest" if n == "Safety Vest" else n


class PPEWatch:
    """Alerts only when a worker misses an item steadily: at least ppe_confirm_s seconds and most of the looks.
    One wrong frame (hand over the helmet, motion blur) does not alert."""

    def __init__(self):
        self.tracks = []          # {"box", "t", "hist": {item: [(t, missing_bool)]}}

    def update(self, workers, th, now):
        win = float(th.get("ppe_confirm_s", 2.5))
        share = float(th.get("ppe_confirm_share", 0.7))
        self.tracks = [tr for tr in self.tracks if now - tr["t"] <= max(3.0, 2 * win)]
        used, events = set(), []
        for w in workers:
            best, bi = None, 0.3
            for k, tr in enumerate(self.tracks):
                if k in used:
                    continue
                o = _iou(w.box, tr["box"])
                if o >= bi:
                    best, bi = k, o
            if best is None:
                self.tracks.append({"box": w.box, "t": now, "t0": now, "hist": {}})
                best = len(self.tracks) - 1
            used.add(best)
            tr = self.tracks[best]
            tr["box"], tr["t"] = w.box, now
            # Hold: an item seen worn in the last ppe_hold_s seconds stays worn when one or two frames miss it
            # (dark gloves in motion, hand turned away) -> no "NO Gloves" / "PPE OK" flicker.
            seen = tr.setdefault("seen", {})
            for item in w.extra["worn"]:
                seen[item] = now
            # Held items stay worn for ppe_hold_s after the last real sighting, unless the model now really sees
            # "NO-x" for that worker (helmet taken off -> bare head is seen -> the hold ends at once).
            hold = float(th.get("ppe_hold_s", 8.0))
            no_seen = set(w.extra.get("no_seen", [])) | set(w.extra.get("no_soft", []))   # even a soft NO ends the hold
            held = [m for m in w.extra["missing"] + w.extra.get("unknown", [])
                    if m not in no_seen and now - seen.get(m, -1e9) <= hold]
            if held:
                w.extra["missing"] = [m for m in w.extra["missing"] if m not in held]
                w.extra["unknown"] = [m for m in w.extra.get("unknown", []) if m not in held]
                w.extra["worn"] = sorted(set(w.extra["worn"]) | set(held))
            for item in set(w.extra["missing"]) | set(w.extra["worn"]):
                tr["hist"].setdefault(item, []).append((now, item in w.extra["missing"]))
            # Display smoothing: show "NO x" only when x was missing in most looks of the last ppe_display_s seconds
            # (one bad frame no longer flips the label). New tracks (< 3 looks) show the raw result.
            disp = float(th.get("ppe_display_s", 1.5))
            flip = []
            for m in w.extra["missing"]:
                rec = [x for x in tr["hist"].get(m, []) if now - x[0] <= disp]
                if len(rec) >= 3 and sum(x[1] for x in rec) < 0.5 * len(rec):
                    flip.append(m)
            if flip:
                w.extra["missing"] = [m for m in w.extra["missing"] if m not in flip]
                w.extra["worn"] = sorted(set(w.extra["worn"]) | set(flip))
            steady = []
            for item, h in tr["hist"].items():
                h[:] = [x for x in h if now - x[0] <= win]
                if (len(h) >= 3 and now - h[0][0] >= 0.8 * win
                        and sum(m for _, m in h) >= share * len(h) and item in w.extra["missing"]):
                    steady.append(item)
            w.extra["confirmed"] = sorted(steady)
            if steady:
                events.append({"type": "ppe_violation", "missing": sorted(steady), "_key": "ppe_" + "_".join(sorted(steady))})
        return events


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)
