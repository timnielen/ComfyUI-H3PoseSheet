"""Render character-sheet pose skeletons (SDPose / DWPose style) for H3 Fun ControlNet.

Each pose is a 3D stick figure rotated about the vertical axis and projected
orthographically into a 768x1024 (3:4) canvas, then drawn with ComfyUI's own
KeypointDraw so the style matches what the ControlNet saw in training.
Keypoints that fall outside the frame get score 0 (like a real detector), so no
limbs are drawn towards off-screen joints.
"""
import json, math, os, sys
import numpy as np
from PIL import Image
from keypoint_draw import KeypointDraw

W, H = 768, 1024
OUT = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/out/poses"

# OpenPose-18 index order
NOSE, NECK, RSHO, RELB, RWRI, LSHO, LELB, LWRI, RHIP, RKNE, RANK, LHIP, LKNE, LANK, REYE, LEYE, REAR, LEAR = range(18)

# x: person's left = +x (so the person's right side lands on screen-left when facing camera)
# y: up, feet at 0, top of head ~1.0 ; z: towards camera
BODIES = {
    "male": dict(
        neck=(0, 0.835, 0), sho=(0.118, 0.815, 0), elb=(0.142, 0.635, -0.01), wri=(0.158, 0.470, 0.02),
        hip=(0.058, 0.520, 0), kne=(0.058, 0.285, 0.01), ank=(0.062, 0.045, -0.01),
        head_c=(0, 0.925, 0), head_s=1.0,
    ),
    "female": dict(
        neck=(0, 0.840, 0), sho=(0.100, 0.822, 0), elb=(0.124, 0.640, -0.01), wri=(0.136, 0.480, 0.02),
        hip=(0.068, 0.530, 0), kne=(0.050, 0.290, 0.01), ank=(0.052, 0.045, -0.01),
        head_c=(0, 0.928, 0), head_s=0.94,
    ),
}
# offsets from head centre (person-left = +x)
HEAD = {NOSE: (0, -0.005, 0.075), REYE: (-0.030, 0.018, 0.060), LEYE: (0.030, 0.018, 0.060),
        REAR: (-0.068, 0.005, -0.010), LEAR: (0.068, 0.005, -0.010)}
# foot offsets from the ankle (x given for the LEFT foot; mirrored for right)
FOOT = {"big": (0.008, -0.040, 0.105), "small": (0.040, -0.040, 0.085), "heel": (0.0, -0.045, -0.030)}


def rot(p, yaw_deg):
    t = math.radians(yaw_deg)
    x, y, z = p
    return (x * math.cos(t) + z * math.sin(t), y, -x * math.sin(t) + z * math.cos(t))


def skeleton(gender, body_yaw, head_yaw):
    b = BODIES[gender]
    pts = np.zeros((24, 3)); vis = np.ones(24)
    def side(v, s):  # s=-1 right, +1 left
        return (v[0] * s, v[1], v[2])
    pts[NECK] = b["neck"]
    for s, (sho, elb, wri, hip, kne, ank) in ((-1, (RSHO, RELB, RWRI, RHIP, RKNE, RANK)), (1, (LSHO, LELB, LWRI, LHIP, LKNE, LANK))):
        for idx, key in ((sho, "sho"), (elb, "elb"), (wri, "wri"), (hip, "hip"), (kne, "kne"), (ank, "ank")):
            pts[idx] = side(b[key], s)
    # feet: 18 L big, 19 L small, 20 L heel, 21 R big, 22 R small, 23 R heel
    for base, ank, s in ((18, LANK, 1), (21, RANK, -1)):
        for j, k in enumerate(("big", "small", "heel")):
            o = FOOT[k]
            pts[base + j] = pts[ank] + np.array((o[0] * s, o[1], o[2]))
    body = [tuple(rot(p, body_yaw)) for p in pts]
    # head: rotate offsets by head yaw around the head centre (which follows the body)
    hc = np.array(rot(b["head_c"], body_yaw))
    for idx, off in HEAD.items():
        o = np.array(off) * b["head_s"]
        r = rot(o, body_yaw + head_yaw)
        body[idx] = tuple(hc + np.array(r))
        thresh = 0.0 if idx == NOSE else -0.015
        vis[idx] = 1.0 if r[2] > thresh else 0.0
    return np.array(body), vis


def project(pts, vis, y_lo, y_hi, x_center=0.0):
    scale = H / (y_hi - y_lo)
    kp = np.zeros((24, 2)); sc = vis.copy()
    for i, (x, y, _z) in enumerate(pts):
        px = W / 2 + (x - x_center) * scale
        py = (y_hi - y) * scale
        kp[i] = (px, py)
        if not (-2 <= px < W + 2 and -2 <= py < H + 2):
            sc[i] = 0.0
    return kp, sc

# framings: vertical range (body units) mapped to the full canvas height
FRAMES = {
    "face":   (0.655, 1.015),
    "medium": (0.420, 1.030),
    "full":   (-0.045, 1.040),
    "lower":  (-0.060, 0.610),
    "feet":   (-0.065, 0.305),
}

# name, framing, body_yaw, head_yaw, description (used for the prompt / legend)
POSES = [
    ("face_front",      "face",   0,   0,   "close-up head and shoulders, frontal, neutral"),
    ("face_3q_left",    "face",   0,  -45,  "close-up, head turned 45 deg toward screen-left, neutral"),
    ("face_3q_right",   "face",   0,   45,  "close-up, head turned 45 deg toward screen-right, neutral"),
    ("face_smile",      "face",   0,   0,   "close-up, frontal, warm open smile"),
    ("face_angry",      "face",   0,   0,   "close-up, frontal, angry frown"),
    ("full_front",      "full",   0,   0,   "full body, front"),
    ("full_side",       "full",   90,  0,   "full body, side profile facing screen-right"),
    ("full_back",       "full",   180, 0,   "full body, back view"),
    ("medium_front",    "medium", 0,   0,   "medium shot waist-up, front"),
    ("medium_3q",       "medium", 40,  0,   "medium shot waist-up, three-quarter toward screen-right"),
    ("medium_back",     "medium", 180, 0,   "medium shot waist-up, from behind"),
    ("lower_front",     "lower",  0,   0,   "lower body, waist to feet, front"),
    ("feet_front",      "feet",   0,   0,   "shoes close-up, front"),
    ("feet_side",       "feet",   90,  0,   "shoes close-up, side profile facing screen-right"),
]


def render(gender, pose):
    name, frame, by, hy, _ = pose
    pts, vis = skeleton(gender, by, hy)
    kp, sc = project(pts, vis, *FRAMES[frame])
    full = np.zeros((134, 2)); fsc = np.zeros(134)
    full[:24] = kp; fsc[:24] = sc
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas = KeypointDraw().draw_wholebody_keypoints(canvas, full, fsc, threshold=0.5, draw_body=True, draw_head=True,
                                                     draw_feet=True, draw_face=False, draw_hands=False, stick_width=4)
    return Image.fromarray(canvas)


if __name__ == "__main__":
    meta = {}
    for g in BODIES:
        d = os.path.join(OUT, g); os.makedirs(d, exist_ok=True)
        files = []
        for i, p in enumerate(POSES, 1):
            fn = f"{g}_{i:02d}_{p[0]}.png"
            render(g, p).save(os.path.join(d, fn)); files.append(fn)
        meta[g] = files
    json.dump({"poses": [p[0] for p in POSES], "files": meta}, open(os.path.join(OUT, "poses.json"), "w"), indent=1)
    print("done", OUT)
