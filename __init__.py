"""ComfyUI-H3PoseSheet: pose-driven character sheets with MiniMax H3 ref2va + Fun ControlNet.

H3 Pose Sheet Plan  -> control video (selected pose skeletons, each held N frames), length, prompt, plan
H3 Pose Sheet Save  -> takes the decoded H3 video, saves one still per pose + a combined sheet
"""
import math, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import folder_paths

HERE = os.path.dirname(__file__)
FPS = 24

# name, framing, sheet row, shot text ({s} she/he, {p} her/his, {n} woman/man)
POSES = [
    ("face_front",    "face",   0, "close-up portrait, head and shoulders, frontal; {s} looks straight into the lens with a neutral, relaxed expression, mouth closed."),
    ("face_3q_left",  "face",   0, "close-up portrait, head and shoulders; {p} head is turned 45 degrees toward screen-left (three-quarter view) while the shoulders stay square to the camera; neutral expression, mouth closed."),
    ("face_3q_right", "face",   0, "close-up portrait, head and shoulders; {p} head is turned 45 degrees toward screen-right (three-quarter view) while the shoulders stay square to the camera; neutral expression, mouth closed."),
    ("face_smile",    "face",   1, "close-up portrait, head and shoulders, frontal, looking into the lens; facial expression: {expression_1}"),
    ("face_angry",    "face",   1, "close-up portrait, head and shoulders, frontal, looking into the lens; facial expression: {expression_2}"),
    ("full_front",    "full",   2, "full-body shot, front view, head to feet fully visible including both shoes and some floor below them; {s} stands upright in a relaxed neutral pose, arms hanging slightly away from the body, feet hip-width apart, neutral expression."),
    ("full_side",     "full",   2, "full-body shot, exact side profile, {s} faces screen-right, head to feet fully visible, arms relaxed at the sides."),
    ("full_back",     "full",   2, "full-body shot from directly behind, {s} faces away from the camera; the back of {p} head, {p} hair and the back of the complete outfit are visible, head to feet fully visible."),
    ("medium_front",  "medium", 1, "medium shot from the waist up, front view, arms relaxed at the sides, neutral expression; the upper garment and all its details (fabric, closures, seams, prints) are clearly visible."),
    ("medium_3q",     "medium", 1, "medium shot from the waist up, body and head turned about 40 degrees toward screen-right (three-quarter view), neutral expression."),
    ("medium_back",   "medium", 1, "medium shot from the waist up, seen from directly behind; the back of {p} hair and the back of the upper garment are clearly visible."),
    ("lower_front",   "lower",  2, "lower-body shot from the waist down to the floor, front view, legs straight, hip-width apart; the legwear and shoes are clearly visible; the face is not in frame."),
    ("feet_front",    "feet",   2, "close-up of {p} feet and shoes from the front, framed from just below the knees down to the studio floor, both shoes fully visible and sharp, with every shoe detail, sole and material visible."),
    ("feet_side",     "feet",   2, "close-up of {p} shoes in exact side profile, toes pointing to screen-right, framed from just below the knees down to the floor, the full sole and heel visible."),
]
# sheet row order (faces first); within a row, poses keep this order
ROW_ORDER = [["face_3q_left", "face_front", "face_3q_right"],
             ["face_smile", "face_angry", "medium_front", "medium_3q", "medium_back"],
             ["full_front", "full_side", "full_back", "lower_front", "feet_front", "feet_side"]]
# default text for the two expression shots (04 and 05); editable on the node
EXPRESSIONS = [
    ("expression_1", "a warm, open, genuine smile showing the upper teeth, cheeks lifted, eyes slightly narrowed by the smile."),
    ("expression_2", "angry: eyebrows lowered and drawn together, a deep frown, narrowed eyes, lips pressed together, tense jaw."),
]
WORDS = {"female": dict(s="she", p="her", n="woman"), "male": dict(s="he", p="his", n="man")}
# sheet cell: everything scaled to 1152x1536 (3:4), then cropped to this width (full height)
CELL_W, CELL_H = 1152, 1536
CROP_W = {"face": 1152, "full": 680, "medium": 1088, "lower": 880, "feet": 1036}
GAP = 16

INTRO = ("A character reference reel of {count} shots of one single {n}, edited with hard cuts and no transitions. "
         "Every shot is a separate static studio reference shot: locked-off camera with no camera movement, seamless plain light-grey studio backdrop, "
         "soft even front lighting without hard shadows, identical lighting, colors and white balance in every shot. "
         "Between shots there is an instant hard cut on a single frame: no morphing, no dissolve, no motion blur and no movement from one pose into the next. "
         "Each shot starts already in its final pose, and {s} stays completely still for the whole shot. "
         "Exactly one person in frame, no props, no added text, no logos, no frames or panels.")
# reference slots: (input name, role sentence). <Picture n> numbers are assigned from the connected slots only.
REF_SLOTS = [  # (input name, default text). The prompt gets "<Picture n> <text>" for every connected slot.
    ("ref_1", "is the identity reference for the face."),
    ("ref_2", "shows the same face from another angle."),
    ("ref_3", "shows the complete outfit only; if a person wears it in this picture, that is a different person: ignore their face, hair, skin and body."),
    ("ref_4", "shows the shoes and accessories."),
    ("ref_5", "shows the hairstyle in detail."),
    ("ref_6", "shows a tattoo and where it is placed on the body."),
]
REF_INTRO = "Identity and outfit: the character is the person shown in the face reference."
REF_OUTRO = ("Use the pictures only as identity and outfit references, not their backgrounds, lighting or framing. "
             "Facial identity, hairstyle, hair color, skin tone, body type and the complete outfit, shoes and accessories stay exactly identical in every shot.")


def build_roles(present, texts):
    """present/texts: per REF_SLOTS entry, in H3 input order. Numbers count connected slots only."""
    lines, k = [], 0
    for ok, text in zip(present, texts):
        if ok:
            k += 1
            lines.append(f"<Picture {k}> " + (text.strip() or "is an additional reference for the character."))
    if not lines:
        return ""
    face = ("The character's face, hair and skin come only from <Picture 1> and stay identical in every shot, "
            "including the full-body and back shots.") if present[0] else ""
    return " ".join(x for x in [REF_INTRO] + lines + [face, REF_OUTRO] if x)


def _load_pose(gender, idx, name):
    path = os.path.join(HERE, "poses", gender, f"{gender}_{idx + 1:02d}_{name}.png")
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(img)[None]


def _resize_cover(img, w, h, mode="bilinear"):
    """Scale (B,H,W,C) to cover w x h, then center-crop."""
    _, ih, iw, _ = img.shape
    s = max(w / iw, h / ih)
    nw, nh = max(w, round(iw * s)), max(h, round(ih * s))
    x = F.interpolate(img.movedim(-1, 1), size=(nh, nw), mode=mode, antialias=mode in ("bilinear", "bicubic"))
    x = x.movedim(1, -1).clamp(0, 1)
    top, left = (nh - h) // 2, (nw - w) // 2
    return x[:, top:top + h, left:left + w]


def _fmt(t):
    return f"{t:.2f}".rstrip("0").rstrip(".") + "s"


def _parse_overrides(text):
    out = {}
    for line in (text or "").splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            if k in {p[0] for p in POSES} and v.strip():
                out[k] = v.strip()
    return out


class H3PoseSheetPlan:
    @classmethod
    def INPUT_TYPES(cls):
        req = {
            "gender": (["female", "male"], {"tooltip": "Selects the skeleton set (proportions) and pronouns in the prompt."}),
            "width": ("INT", {"default": 672, "min": 64, "max": 4096, "step": 32}),
            "height": ("INT", {"default": 928, "min": 64, "max": 4096, "step": 32}),
            "frames_per_pose": ("INT", {"default": 12, "min": 1, "max": 4096, "step": 1,
                                        "tooltip": "How long each pose is held (24 = 1 s). H3's VAE compresses time 4x."}),
        }
        for i, p in enumerate(POSES):
            req[f"{i + 1:02d}_{p[0]}"] = ("BOOLEAN", {"default": True})
        for name, default in REF_SLOTS:
            req[f"{name}_text"] = ("STRING", {"multiline": True, "default": default,
                                              "tooltip": f"What the picture on {name} shows. Used only when {name} is connected; '<Picture n>' is put in front automatically."})
        req["character_notes"] = ("STRING", {"multiline": True, "default": "",
                                             "tooltip": "Anything the photos don't show (age, things to leave out, ...)."})
        req["shot_overrides"] = ("STRING", {"multiline": True, "default": "",
                                            "tooltip": "Optional. One line per pose to replace its shot text, e.g.\nface_angry: close-up, frontal, furious shouting expression, mouth open."})
        opt = {name: ("IMAGE", {"tooltip": "Optional reference photo. Bypass/mute or disconnect it and the <Picture n> numbering in the prompt adapts."})
               for name, _ in REF_SLOTS}
        # optional widgets go last, so workflows saved before this change keep their widget values
        for name, default in EXPRESSIONS:
            opt[name] = ("STRING", {"multiline": True, "default": default,
                                    "tooltip": f"Expression for shot {'04' if name.endswith('1') else '05'} (face_smile / face_angry slot). Pronouns {{s}} / {{p}} work."})
        return {"required": req, "optional": opt}

    RETURN_TYPES = ("IMAGE", "INT", "STRING", "H3_POSE_PLAN", "STRING") + ("IMAGE",) * len(REF_SLOTS)
    RETURN_NAMES = ("control_video", "length", "prompt", "plan", "shot_list") + tuple(n for n, _ in REF_SLOTS)
    FUNCTION = "plan"
    CATEGORY = "H3 Pose Sheet"

    def plan(self, gender, width, height, frames_per_pose, character_notes, shot_overrides, **kwargs):
        exprs = {name: (kwargs.pop(name, None) or default).strip() for name, default in EXPRESSIONS}
        refs = [kwargs.pop(name, None) for name, _ in REF_SLOTS]
        ref_texts = [kwargs.pop(f"{name}_text", d) for name, d in REF_SLOTS]
        toggles = kwargs
        chosen = [(i, p) for i, p in enumerate(POSES) if toggles.get(f"{i + 1:02d}_{p[0]}", True)]
        if not chosen:
            raise ValueError("H3 Pose Sheet Plan: select at least one pose.")
        n = len(chosen)
        fpp = frames_per_pose
        total = n * fpp
        length = max(5, total + (5 - total % 17) % 17)  # H3 frame grid 17n+5

        frames = []
        for i, p in chosen:
            pose = _resize_cover(_load_pose(gender, i, p[0]), width, height)
            frames.append(pose.repeat(fpp, 1, 1, 1))
        control = torch.cat(frames, 0)

        w = WORDS[gender]
        over = _parse_overrides(shot_overrides)
        lines = []
        for k, (i, p) in enumerate(chosen):
            text = over.get(p[0], p[3]).format(**w, **{k: v.format(**w) for k, v in exprs.items()})
            cut = "Hard cut. " if k else ""
            lines.append(f"[Shot {k + 1}] {_fmt(k * fpp / FPS)}-{_fmt((k + 1) * fpp / FPS)}: {cut}{text}")
        if length > total:
            lines.append(f"From {_fmt(total / FPS)} to the end: shot {n} continues unchanged.")
        lines.append("Audio: complete silence. No dialogue, no music, no sound effects.")
        shot_list = "\n".join(lines)
        parts = [INTRO.format(count=n, **w), build_roles([r is not None for r in refs], ref_texts), character_notes.strip(), shot_list]
        prompt = "\n\n".join(x for x in parts if x)

        plan = {"gender": gender, "fpp": fpp, "poses": [(i, p[0], p[1]) for i, p in chosen], "length": length}
        print(f"[H3PoseSheet] {n} poses x {fpp} frames = {total} -> length {length} ({length / FPS:.1f}s)")
        return (control, length, prompt, plan, shot_list, *refs)


class H3PoseSheetSave:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "Decoded H3 video frames."}),
            "plan": ("H3_POSE_PLAN",),
            "folder": ("STRING", {"default": "CharacterPoses", "tooltip": "Saved to output/<folder>/<gender>/poses/ and output/<folder>/<gender>/sheet"}),
            "spacing_color": (["white", "light_grey", "black"],),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("sheet", "pose_frames")
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "H3 Pose Sheet"

    def _save(self, img, prefix):
        out_dir = folder_paths.get_output_directory()
        full, fname, counter, sub, _ = folder_paths.get_save_image_path(prefix, out_dir, img.shape[1], img.shape[0])
        file = f"{fname}_{counter:05}_.png"
        Image.fromarray((img.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)).save(os.path.join(full, file), compress_level=4)
        return {"filename": file, "subfolder": sub, "type": "output"}

    def save(self, images, plan, folder, spacing_color):
        fpp, gender = plan["fpp"], plan["gender"]
        base = f"{folder.strip('/')}/{gender}"
        picked, by_name = [], {}
        for k, (i, name, framing) in enumerate(plan["poses"]):
            idx = min(k * fpp + fpp // 2, images.shape[0] - 1)  # middle of the shot
            frame = images[idx]
            picked.append(frame)
            by_name[name] = (frame, framing)
            self._save(frame, f"{base}/poses/{i + 1:02d}_{name}")

        bg = {"white": 1.0, "light_grey": 0.85, "black": 0.0}[spacing_color]
        rows = []
        for row in ROW_ORDER:
            cells = []
            for name in row:
                if name in by_name:
                    frame, framing = by_name[name]
                    c = _resize_cover(frame[None], CELL_W, CELL_H, "bicubic")[0]
                    cw = CROP_W[framing]
                    x0 = (CELL_W - cw) // 2
                    cells.append(c[:, x0:x0 + cw])
            if cells:
                gap = torch.full((CELL_H, GAP, 3), bg)
                parts = []
                for j, c in enumerate(cells):
                    if j: parts.append(gap)
                    parts.append(c)
                rows.append(torch.cat(parts, 1))
        # every row is scaled to the width of a 3-face row (or the widest row if narrower), never taller than one cell
        target_w = min(max(r.shape[1] for r in rows), 3 * CELL_W + 2 * GAP)
        fitted = []
        for r in rows:
            h, w = r.shape[:2]
            s = min(1.0, target_w / w)
            nh, nw = max(1, round(h * s)), max(1, round(w * s))
            r = F.interpolate(r[None].movedim(-1, 1), size=(nh, nw), mode="bicubic", antialias=True).movedim(1, -1)[0].clamp(0, 1)
            canvas = torch.full((nh, target_w, 3), bg)
            x0 = (target_w - nw) // 2
            canvas[:, x0:x0 + nw] = r
            fitted.append(canvas)
        hgap = torch.full((GAP, target_w, 3), bg)
        stack = []
        for j, r in enumerate(fitted):
            if j: stack.append(hgap)
            stack.append(r)
        sheet = torch.cat(stack, 0)
        res = self._save(sheet, f"{base}/sheet")
        return {"ui": {"images": [res]}, "result": (sheet[None], torch.stack(picked, 0))}


NODE_CLASS_MAPPINGS = {"H3PoseSheetPlan": H3PoseSheetPlan, "H3PoseSheetSave": H3PoseSheetSave}
NODE_DISPLAY_NAME_MAPPINGS = {"H3PoseSheetPlan": "H3 Pose Sheet Plan (select poses)", "H3PoseSheetSave": "H3 Pose Sheet Save (stills + sheet)"}