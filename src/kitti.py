"""kitti.py — load KITTI Tracking labels, calib, and frames (BUILD_SPEC Section 4).

This module is the single source of truth for *what counts as ground truth*. Every
accuracy number later depends on the choices made here, so they are explicit and
documented.

Per (sequence, frame) it gives you:
    - image_path   : the left-color image on disk
    - gt_boxes     : 2D boxes (x1,y1,x2,y2) of vehicles we evaluate against
    - gt_ranges    : ground-truth range sqrt(x^2 + z^2) in meters (camera frame)
    - gt_classes   : "Car" / "Van"
    - ignore_boxes : regions that are neither true nor false positives

Ground-truth rules (Section 4):
    - Evaluated GT  = classes Car, Van, with occlusion <= 1 (visible / partly).
    - Ignore        = Truck and DontCare boxes. Detections overlapping these are
                      neither TP nor FP.
    - Occlusion 2/3 (heavily / fully hidden) Car & Van are NOT evaluated. We put
      them in the *ignore* set rather than deleting them, so a detector is not
      punished with a false positive for correctly seeing a real but occluded car.
      (Flip `occluded_as_ignore=False` to drop them entirely instead.)

KITTI Tracking label_02 format — one line per object per frame, space separated:
    frame track_id type truncated occluded alpha  x1 y1 x2 y2  h w l  x y z  ry
     0     1       2    3         4        5      6  7  8  9    10 11 12 13 14 15 16
In the camera frame x is right, y is down, z is forward, so the ground-plane
range to an object is sqrt(x^2 + z^2).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# --- Classification rules (Section 4) ---------------------------------------
GT_CLASSES = ("Car", "Van")
IGNORE_CLASSES = ("Truck", "DontCare")
MAX_OCCLUSION = 1  # keep occlusion 0 (visible) and 1 (partly); skip 2 and 3


# --- Data containers --------------------------------------------------------
@dataclass
class GTObject:
    track_id: int
    cls: str
    occluded: int
    truncated: float
    bbox: np.ndarray            # (4,) x1,y1,x2,y2
    location: np.ndarray        # (3,) x,y,z in camera frame (m)
    rng: float                  # sqrt(x^2 + z^2), meters


@dataclass
class FrameData:
    seq: str
    frame: int
    image_path: str
    gt_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    gt_ranges: np.ndarray = field(default_factory=lambda: np.zeros((0,)))
    gt_classes: List[str] = field(default_factory=list)
    gt_track_ids: List[int] = field(default_factory=list)
    ignore_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))


# --- Path helpers -----------------------------------------------------------
# Standard KITTI Tracking layout under `data_root`:
#   data_tracking_image_2/training/image_02/<seq>/<frame>.png
#   data_tracking_label_2/training/label_02/<seq>.txt
#   data_tracking_calib/training/calib/<seq>.txt
#   data_tracking_oxts/training/oxts/<seq>.txt
# If your copy is flattened, override these with the *_subdir arguments.

def _seq_str(seq) -> str:
    return seq if isinstance(seq, str) else f"{int(seq):04d}"


def _first_existing(*candidates: str) -> Optional[str]:
    for c in candidates:
        if c and os.path.exists(c):
            return c
    return None


def image_dir(data_root: str, seq, split: str = "training") -> str:
    s = _seq_str(seq)
    return _first_existing(
        os.path.join(data_root, "data_tracking_image_2", split, "image_02", s),
        os.path.join(data_root, split, "image_02", s),
        os.path.join(data_root, "image_02", s),
    ) or os.path.join(data_root, "data_tracking_image_2", split, "image_02", s)


def label_file(data_root: str, seq, split: str = "training") -> str:
    s = _seq_str(seq)
    return _first_existing(
        os.path.join(data_root, "data_tracking_label_2", split, "label_02", f"{s}.txt"),
        os.path.join(data_root, split, "label_02", f"{s}.txt"),
        os.path.join(data_root, "label_02", f"{s}.txt"),
    ) or os.path.join(data_root, "data_tracking_label_2", split, "label_02", f"{s}.txt")


def calib_file(data_root: str, seq, split: str = "training") -> str:
    s = _seq_str(seq)
    return _first_existing(
        os.path.join(data_root, "data_tracking_calib", split, "calib", f"{s}.txt"),
        os.path.join(data_root, split, "calib", f"{s}.txt"),
        os.path.join(data_root, "calib", f"{s}.txt"),
    ) or os.path.join(data_root, "data_tracking_calib", split, "calib", f"{s}.txt")


def oxts_file(data_root: str, seq, split: str = "training") -> str:
    s = _seq_str(seq)
    return _first_existing(
        os.path.join(data_root, "data_tracking_oxts", split, "oxts", f"{s}.txt"),
        os.path.join(data_root, split, "oxts", f"{s}.txt"),
        os.path.join(data_root, "oxts", f"{s}.txt"),
    ) or os.path.join(data_root, "data_tracking_oxts", split, "oxts", f"{s}.txt")


def frame_image_path(data_root: str, seq, frame: int, split: str = "training") -> str:
    return os.path.join(image_dir(data_root, seq, split), f"{int(frame):06d}.png")


# --- Label parsing ----------------------------------------------------------
def load_labels(
    data_root: str,
    seq,
    split: str = "training",
    occluded_as_ignore: bool = True,
) -> Dict[int, Dict[str, list]]:
    """Parse one sequence's label file into {frame: {"gt": [...], "ignore": [...]}}.

    "gt" is a list of GTObject (Car/Van, occlusion <= 1).
    "ignore" is a list of bbox arrays (Truck, DontCare, and optionally occluded
    Car/Van) — only the 2D box matters for ignore handling.
    """
    path = label_file(data_root, seq, split)
    frames: Dict[int, Dict[str, list]] = {}
    if not os.path.exists(path):
        raise FileNotFoundError(f"KITTI label file not found: {path}")

    with open(path, "r") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 17:
                continue
            frame = int(parts[0])
            track_id = int(parts[1])
            cls = parts[2]
            truncated = float(parts[3])
            occluded = int(float(parts[4]))
            bbox = np.array([float(parts[6]), float(parts[7]),
                             float(parts[8]), float(parts[9])], dtype=float)
            loc = np.array([float(parts[13]), float(parts[14]),
                            float(parts[15])], dtype=float)

            slot = frames.setdefault(frame, {"gt": [], "ignore": []})

            if cls in IGNORE_CLASSES:
                slot["ignore"].append(bbox)
            elif cls in GT_CLASSES:
                if occluded <= MAX_OCCLUSION:
                    rng = float(np.sqrt(loc[0] ** 2 + loc[2] ** 2))
                    slot["gt"].append(GTObject(track_id, cls, occluded, truncated,
                                               bbox, loc, rng))
                elif occluded_as_ignore:
                    slot["ignore"].append(bbox)
                # else: drop entirely
            # all other classes (Pedestrian, Cyclist, Tram, Misc, ...) are not
            # vehicles and are simply ignored for this project.
    return frames


def load_calib(data_root: str, seq, split: str = "training") -> Dict[str, np.ndarray]:
    """Return calibration matrices. P2 is the left-color 3x4 projection matrix.

    Convenience scalars fx, fy, cx, cy are pulled from P2 for the monocular
    range estimates used later (demo.py, range_routes.py).
    """
    path = calib_file(data_root, seq, split)
    if not os.path.exists(path):
        raise FileNotFoundError(f"KITTI calib file not found: {path}")
    calib: Dict[str, np.ndarray] = {}
    with open(path, "r") as fh:
        for line in fh:
            if ":" not in line:
                continue
            key, vals = line.split(":", 1)
            nums = [float(x) for x in vals.split()]
            calib[key.strip()] = np.array(nums, dtype=float)
    P2 = calib.get("P2")
    if P2 is not None and P2.size == 12:
        P2 = P2.reshape(3, 4)
        calib["P2"] = P2
        calib["fx"] = np.array(P2[0, 0])
        calib["fy"] = np.array(P2[1, 1])
        calib["cx"] = np.array(P2[0, 2])
        calib["cy"] = np.array(P2[1, 2])
    return calib


def load_frame(data_root: str, seq, frame: int, split: str = "training",
               labels: Optional[Dict[int, Dict[str, list]]] = None) -> FrameData:
    """Build a FrameData for one (seq, frame). Pass preloaded `labels` to avoid
    re-reading the label file per frame."""
    if labels is None:
        labels = load_labels(data_root, seq, split)
    slot = labels.get(int(frame), {"gt": [], "ignore": []})
    gts: List[GTObject] = slot["gt"]
    gt_boxes = np.array([g.bbox for g in gts], dtype=float) if gts else np.zeros((0, 4))
    gt_ranges = np.array([g.rng for g in gts], dtype=float) if gts else np.zeros((0,))
    ignore = slot["ignore"]
    ignore_boxes = np.array(ignore, dtype=float) if ignore else np.zeros((0, 4))
    return FrameData(
        seq=_seq_str(seq),
        frame=int(frame),
        image_path=frame_image_path(data_root, seq, frame, split),
        gt_boxes=gt_boxes,
        gt_ranges=gt_ranges,
        gt_classes=[g.cls for g in gts],
        gt_track_ids=[g.track_id for g in gts],
        ignore_boxes=ignore_boxes,
    )


def iter_frames(data_root: str, seq, split: str = "training"):
    """Yield FrameData for every image present in a sequence's image folder."""
    img_dir = image_dir(data_root, seq, split)
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"KITTI image dir not found: {img_dir}")
    labels = load_labels(data_root, seq, split)
    names = sorted(n for n in os.listdir(img_dir) if n.endswith((".png", ".jpg")))
    for name in names:
        frame = int(os.path.splitext(name)[0])
        yield load_frame(data_root, seq, frame, split, labels=labels)


def list_sequences(data_root: str, split: str = "training") -> List[str]:
    """List available sequence ids by scanning the image_02 directory."""
    for base in (
        os.path.join(data_root, "data_tracking_image_2", split, "image_02"),
        os.path.join(data_root, split, "image_02"),
        os.path.join(data_root, "image_02"),
    ):
        if os.path.isdir(base):
            return sorted(d for d in os.listdir(base)
                          if os.path.isdir(os.path.join(base, d)))
    return []


# --- Counts and visualization (Step 2 "done when") --------------------------
def sequence_counts(data_root: str, seq, split: str = "training") -> dict:
    """Per-sequence tallies: frames, GT boxes (by class), ignore boxes."""
    n_frames = n_gt = n_ignore = n_car = n_van = 0
    for fr in iter_frames(data_root, seq, split):
        n_frames += 1
        n_gt += len(fr.gt_classes)
        n_ignore += len(fr.ignore_boxes)
        n_car += fr.gt_classes.count("Car")
        n_van += fr.gt_classes.count("Van")
    return {"seq": _seq_str(seq), "frames": n_frames, "gt": n_gt,
            "car": n_car, "van": n_van, "ignore": n_ignore}


def draw_frame(frame: FrameData, out_path: str, image_path: Optional[str] = None) -> str:
    """Draw GT boxes (green, with range label) and ignore boxes (gray dashed)
    over the frame image, save a 300-dpi PNG. Used for the Step 2 sanity check.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    img_path = image_path or frame.image_path
    fig, ax = plt.subplots(figsize=(12, 4))
    try:
        img = plt.imread(img_path)
        ax.imshow(img)
    except (FileNotFoundError, OSError):
        ax.set_xlim(0, 1242); ax.set_ylim(375, 0)
        ax.text(0.5, 0.5, f"[image missing]\n{img_path}", ha="center",
                va="center", transform=ax.transAxes)

    for box, cls, rng in zip(frame.gt_boxes, frame.gt_classes, frame.gt_ranges):
        x1, y1, x2, y2 = box
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                     fill=False, edgecolor="lime", linewidth=1.5))
        ax.text(x1, max(0, y1 - 4), f"{cls} {rng:.0f}m", color="black",
                fontsize=7, bbox=dict(facecolor="lime", edgecolor="none", pad=1))
    for box in frame.ignore_boxes:
        x1, y1, x2, y2 = box
        ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                     edgecolor="gray", linewidth=1.0, linestyle="--"))

    ax.set_title(f"seq {frame.seq} frame {frame.frame}  "
                 f"({len(frame.gt_classes)} GT, {len(frame.ignore_boxes)} ignore)")
    ax.axis("off")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _cli():
    import argparse
    ap = argparse.ArgumentParser(description="KITTI loader sanity check (Step 2).")
    ap.add_argument("--data-root", required=True, help="KITTI tracking root")
    ap.add_argument("--split", default="training")
    ap.add_argument("--samples", type=int, default=3,
                    help="number of sample frames to draw to figures/")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()

    seqs = list_sequences(args.data_root, args.split)
    if not seqs:
        raise SystemExit(f"No sequences found under {args.data_root}")

    print(f"{'seq':>5} {'frames':>7} {'gt':>7} {'car':>7} {'van':>7} {'ignore':>7}")
    totals = {"frames": 0, "gt": 0, "car": 0, "van": 0, "ignore": 0}
    for seq in seqs:
        c = sequence_counts(args.data_root, seq, args.split)
        for k in totals:
            totals[k] += c[k]
        print(f"{c['seq']:>5} {c['frames']:>7} {c['gt']:>7} {c['car']:>7} "
              f"{c['van']:>7} {c['ignore']:>7}")
    print(f"{'ALL':>5} {totals['frames']:>7} {totals['gt']:>7} {totals['car']:>7} "
          f"{totals['van']:>7} {totals['ignore']:>7}")

    # Draw a few sample frames that actually contain cars, across sequences.
    drawn = 0
    for seq in seqs:
        for fr in iter_frames(args.data_root, seq, args.split):
            if len(fr.gt_classes) >= 3:
                out = os.path.join(args.figures, f"check_gt_{fr.seq}_{fr.frame:06d}.png")
                draw_frame(fr, out)
                print("wrote", out)
                drawn += 1
                break
        if drawn >= args.samples:
            break


if __name__ == "__main__":
    _cli()
