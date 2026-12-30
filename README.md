# SmartCCTV PPE

Checks if workers wear their safety gear (PPE) in CCTV video.

- **Red box**: something is missing. Worn items are written in green, missing items in red (`Vest, NO Hardhat`).
- **Green box**: `PPE OK`, everything required is worn.

## Models (`models/`, stored with Git LFS)

| File | What it finds |
|---|---|
| `ppe.onnx` | YOLO26l, 14 classes: Hardhat, Safety Vest, Gloves, Goggles, Mask, NO-Hardhat, NO-Safety Vest, NO-Gloves, NO-Goggles, NO-Mask, Person, Fall-Detected, Ladder, Safety Cone |
| `person.onnx` | YOLO26m (COCO), gives the worker boxes |

## Run

```
pip install -r requirements.txt
python run_ppe.py video.mp4
python run_ppe.py 0                                   # webcam
python run_ppe.py rtsp://...                          # IP camera
python run_ppe.py video.mp4 --required "Hardhat,Safety Vest,Gloves" --save out.mp4
```

Press `q` or `Esc` to quit.

## How it decides

1. `person.onnx` finds the workers; `ppe.onnx` finds the gear (and "NO-" gear).
2. Each gear box is matched to the worker whose body part fits (helmet on the head, vest on the torso, ...).
3. A vest seen from the back is accepted when the torso is mostly hi-vis orange / yellow.
4. A seen item is held for 8 s so labels do not flicker; a "NO-" box ends the hold at once.
5. Far workers get a 2x2 zoom once a second; very dark footage gets a contrast boost.

Code: `ppe/ppe.py` (rules), `ppe/detectors.py` (ONNX model wrappers).

## Training data credits

`ppe.onnx` was trained on public PPE datasets (CC BY 4.0) from Roboflow Universe. Add the list of
dataset names, authors and links here before publishing.

## Licence

The models were trained with Ultralytics YOLO (AGPL-3.0). Use in a closed commercial product needs an
Ultralytics Enterprise licence. Keep this repository private unless that is settled.
