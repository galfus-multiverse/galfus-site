#!/usr/bin/env python3
"""
Unified Motion Asset Builder: reads src/assets/models/character.glb ONCE and exports:
  1. src/assets/neural/motion-db.json + motion-db.bin   (10 looping locomotion clips for train-motion-nn.py)
  2. src/assets/neural/action-clips.json + action-clips.bin (7 airborne/landing clips for runtime ActionClipLibrary)

Both packs share the exact same 65-joint order and canonical quaternion hemisphere (Standing Idle frame 0).

Usage:
  python3 scripts/build-motion-assets.py
"""

import json
import math
import struct
from pathlib import Path

import numpy as np

GLB_PATH = Path("raw-assets/character-source.glb")
if not GLB_PATH.is_file():
    GLB_PATH = Path("src/assets/models/character.glb")
OUT_DIR = Path("src/assets/neural")
FPS = 30.0
DT = 1.0 / FPS

# Canonical humanoid bone names (engine- & rig-agnostic, zero 'mixamorig:' prefix)
MIXAMO_TO_CANONICAL = {
    "Hips": "hips",
    "Spine": "spine",
    "Spine1": "spine1",
    "Spine2": "spine2",
    "Neck": "neck",
    "Head": "head",
    "HeadTop_End": "headTopEnd",
    "LeftShoulder": "leftShoulder",
    "LeftArm": "leftUpperArm",
    "LeftForeArm": "leftLowerArm",
    "LeftHand": "leftHand",
    "RightShoulder": "rightShoulder",
    "RightArm": "rightUpperArm",
    "RightForeArm": "rightLowerArm",
    "RightHand": "rightHand",
    "LeftUpLeg": "leftUpperLeg",
    "LeftLeg": "leftLowerLeg",
    "LeftFoot": "leftFoot",
    "LeftToeBase": "leftToe",
    "LeftToe_End": "leftToeEnd",
    "RightUpLeg": "rightUpperLeg",
    "RightLeg": "rightLowerLeg",
    "RightFoot": "rightFoot",
    "RightToeBase": "rightToe",
    "RightToe_End": "rightToeEnd",
}

for _side_m, _side_c in (("Left", "left"), ("Right", "right")):
    for _finger_m, _finger_c in (
        ("Thumb", "Thumb"),
        ("Index", "Index"),
        ("Middle", "Middle"),
        ("Ring", "Ring"),
        ("Pinky", "Pinky"),
    ):
        for _seg in ("1", "2", "3", "4"):
            MIXAMO_TO_CANONICAL[f"{_side_m}Hand{_finger_m}{_seg}"] = f"{_side_c}{_finger_c}{_seg}"


def to_canonical_name(raw_name: str) -> str:
    clean = raw_name.split(":")[-1]
    return MIXAMO_TO_CANONICAL.get(clean, clean)

LOCOMOTION_CLIPS = [
    {"name": "Standing Idle",      "v": (0.0, 0.0)},
    {"name": "Walking",            "v": (0.0, 1.85)},
    {"name": "Slow Run",           "v": (0.0, 4.1)},
    {"name": "Fast Run",           "v": (0.0, 6.4)},
    {"name": "Walking Backwards",  "v": (0.0, -1.5)},
    {"name": "Running Backward",   "v": (0.0, -3.2)},
    {"name": "Left Strafe Walk",   "v": (1.65, 0.0)},
    {"name": "Left Strafe",        "v": (3.4, 0.0)},
    {"name": "Right Strafe Walk",  "v": (-1.65, 0.0)},
    {"name": "Right Strafe",       "v": (-3.4, 0.0)},
]

ACTION_CLIPS = [
    # Jumps & Landings
    {"name": "Jumping",                      "loop": False, "stripJumpHeight": True},
    {"name": "Running Jump",                 "loop": False, "stripJumpHeight": True},
    {"name": "Big Jump",                     "loop": False, "stripJumpHeight": True},
    {"name": "Falling Idle",                 "loop": True},
    {"name": "Falling To Landing",           "loop": False},
    {"name": "Falling To Roll",              "loop": False},
    {"name": "Hard Landing",                 "loop": False},
    # Wall Ledge Hang, Hop & Mantle (Shimmy is procedural 4-limb IK; all anchored to HandY = 1.93m)
    {"name": "Wall Hanging Idle",            "loop": True,  "anchorHandY": 1.93},
    {"name": "Braced Wall Hang Hop Left",    "loop": False, "anchorHandY": 1.93},
    {"name": "Braced Wall Hang Hop Right",   "loop": False, "anchorHandY": 1.93},
    {"name": "Idle To Braced Wall Hang",     "loop": False, "anchorEndHandY": 1.93},
    {"name": "Jumping To Wall Hanging",      "loop": False, "anchorEndHandY": 1.93},
    {"name": "Braced Hang To Crouch",        "loop": False, "anchorMantleStartHandY": 1.93, "anchorMantleEndFootY": 0.08},
    # Dodges & Rolls (horizontal hips centered so character stays inside physics collider during roll)
    {"name": "Sprinting Forward Roll",       "loop": False, "centerHorizontalHips": True},
    {"name": "Stand To Roll",                "loop": False, "centerHorizontalHips": True},
    {"name": "Standing Dodge Left",          "loop": False},
    {"name": "Standing Dodge Right",         "loop": False},
    {"name": "Standing Dodge Backward",      "loop": False},
    # Neutral upright reference pose (2 static frames ~2 KB) for full-body procedural climbing IK
    {"name": "Standing Idle",                "exportName": "Climb Base Pose", "loop": True, "maxFrames": 2},
]


def load_glb(path: Path):
    data = path.read_bytes()
    magic, _, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"Not a valid GLB file: {path}")
    json_len, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_offset = 20 + json_len
    bin_len, _ = struct.unpack_from("<II", data, bin_offset)
    bin_buf = memoryview(data)[bin_offset + 8 : bin_offset + 8 + bin_len]
    return gltf, bin_buf


def read_accessor(gltf, bin_buf, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    arr = np.frombuffer(bin_buf, dtype=comp_map[acc["componentType"]], count=acc["count"] * type_counts[acc["type"]], offset=offset)
    if type_counts[acc["type"]] > 1:
        arr = arr.reshape((acc["count"], type_counts[acc["type"]]))
    return arr.astype(np.float32, copy=True)


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float32)


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv, qw = q[:3], q[3]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        out = q0 + t * (q1 - q0)
        return (out / (np.linalg.norm(out) + 1e-8)).astype(np.float32)
    theta = math.acos(min(1.0, max(-1.0, dot)))
    sin_t = math.sin(theta)
    return ((math.sin((1.0 - t) * theta) / sin_t) * q0 + (math.sin(t * theta) / sin_t) * q1).astype(np.float32)


def sample_track(times: np.ndarray, values: np.ndarray, t: float, is_quat: bool) -> np.ndarray:
    if t <= times[0]:
        return values[0].copy()
    if t >= times[-1]:
        return values[-1].copy()
    idx = max(0, min(len(times) - 2, int(np.searchsorted(times, t, side="right")) - 1))
    t0, t1 = float(times[idx]), float(times[idx + 1])
    alpha = (t - t0) / max(1e-6, t1 - t0)
    if is_quat:
        return quat_slerp(values[idx], values[idx + 1], alpha)
    return ((1.0 - alpha) * values[idx] + alpha * values[idx + 1]).astype(np.float32)


def extract_tracks(gltf, bin_buf, anim):
    tracks = {}
    duration = 0.0
    for ch in anim["channels"]:
        target = ch["target"]
        path = target.get("path")
        if "node" not in target or path not in ("translation", "rotation"):
            continue
        samp = anim["samplers"][ch["sampler"]]
        times = read_accessor(gltf, bin_buf, samp["input"])
        vals = read_accessor(gltf, bin_buf, samp["output"])
        tracks[(target["node"], path)] = (times, vals)
        duration = max(duration, float(times[-1]))
    return tracks, duration


def compute_node_world_transform(node_idx: int, parents, local_t, local_r, local_s):
    chain = []
    cur = node_idx
    while cur is not None:
        chain.append(cur)
        cur = parents.get(cur)
    chain.reverse()
    pos = np.zeros(3, dtype=np.float32)
    rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    scl = np.ones(3, dtype=np.float32)
    for nid in chain:
        pos = pos + quat_rotate_vec(rot, local_t[nid] * scl)
        rot = quat_mul(rot, local_r[nid])
        scl = scl * local_s[nid]
    rot = rot / (np.linalg.norm(rot) + 1e-8)
    return pos, rot, scl


def compute_node_world_pos(node_idx: int, parents, local_t, local_r, local_s) -> np.ndarray:
    pos, _, _ = compute_node_world_transform(node_idx, parents, local_t, local_r, local_s)
    return pos


def write_packed_bin(path: Path, sections: list[tuple[str, np.ndarray]]):
    layout = {}
    byte_offset = 0
    with path.open("wb") as f:
        for key, arr in sections:
            raw = arr.astype("<f4", copy=False).tobytes()
            layout[key] = {"byteOffset": byte_offset, "length": int(arr.size)}
            f.write(raw)
            byte_offset += len(raw)
    return layout, byte_offset


def main():
    if not GLB_PATH.is_file():
        raise FileNotFoundError(f"Missing {GLB_PATH}. Run 'bun run convert:mixamo' first.")

    gltf, bin_buf = load_glb(GLB_PATH)
    nodes = gltf["nodes"]
    parents = {c: idx for idx, n in enumerate(nodes) for c in n.get("children", [])}
    joint_indices = list(gltf["skins"][0]["joints"])
    joint_names = [to_canonical_name(nodes[j].get("name", f"joint_{j}")) for j in joint_indices]
    num_joints = len(joint_indices)

    hips_node = next(j for j, nm in zip(joint_indices, joint_names) if nm == "hips")
    left_foot_node = next(j for j, nm in zip(joint_indices, joint_names) if nm == "leftFoot")
    right_foot_node = next(j for j, nm in zip(joint_indices, joint_names) if nm == "rightFoot")
    left_hand_node = next(j for j, nm in zip(joint_indices, joint_names) if nm == "leftHand")
    right_hand_node = next(j for j, nm in zip(joint_indices, joint_names) if nm == "rightHand")

    rest_t = [np.array(n.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32) for n in nodes]
    rest_r = [np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32) for n in nodes]
    rest_s = [np.array(n.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32) for n in nodes]

    # Precompute canonical T-Pose reference metadata for cross-rig Delta Retargeting & Auto-Scaling
    node_to_joint = {nid: ji for ji, nid in enumerate(joint_indices)}
    parent_joint_indices = [node_to_joint.get(parents.get(nid), -1) for nid in joint_indices]
    rest_world_quats = []
    for nid in joint_indices:
        _, rwq, _ = compute_node_world_transform(nid, parents, rest_t, rest_r, rest_s)
        rest_world_quats.extend([float(x) for x in rwq])
    hips_world_pos, _, _ = compute_node_world_transform(hips_node, parents, rest_t, rest_r, rest_s)
    hips_parent_nid = parents.get(hips_node)
    if hips_parent_nid is not None:
        _, hp_rot, hp_scl = compute_node_world_transform(hips_parent_nid, parents, rest_t, rest_r, rest_s)
    else:
        hp_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        hp_scl = np.ones(3, dtype=np.float32)

    source_rig_meta = {
        "parentIndices": parent_joint_indices,
        "restWorldQuats": rest_world_quats,
        "restHipsHeightM": float(hips_world_pos[1]),
        "hipsParentWorldRot": [float(x) for x in hp_rot],
        "hipsParentWorldScale": [float(x) for x in hp_scl],
    }

    anim_by_name = {a["name"]: a for a in gltf.get("animations", [])}

    # --- 1. Build Locomotion DB (motion-db.bin + motion-db.json) ---
    all_feats, all_hips, all_quats, all_rvel, all_contacts = [], [], [], [], []
    loco_records = []
    total_frames = 0
    ref_hips = None
    ref_quats = None

    print("[build-motion-assets] Extracting locomotion clips...")
    for spec in LOCOMOTION_CLIPS:
        name = spec["name"]
        anim = anim_by_name.get(name)
        if anim is None:
            raise KeyError(f"Locomotion clip '{name}' not found in {GLB_PATH}!")

        tracks, duration = extract_tracks(gltf, bin_buf, anim)
        fc = max(2, int(round(duration * FPS)))
        sf = total_frames
        total_frames += fc

        c_hips = np.zeros((fc, 3), dtype=np.float32)
        c_quats = np.zeros((fc, num_joints, 4), dtype=np.float32)
        c_lf = np.zeros((fc, 3), dtype=np.float32)
        c_rf = np.zeros((fc, 3), dtype=np.float32)
        vx, vz = spec["v"]
        c_rvel = np.tile(np.array([vx, vz, 0.0], dtype=np.float32), (fc, 1))

        for fi in range(fc):
            t = min(duration, fi * DT)
            cur_t = [x.copy() for x in rest_t]
            cur_r = [x.copy() for x in rest_r]
            for (nid, path), (times, vals) in tracks.items():
                if path == "translation":
                    cur_t[nid] = sample_track(times, vals, t, False)
                else:
                    cur_r[nid] = sample_track(times, vals, t, True)

            c_hips[fi] = cur_t[hips_node]
            for ji, nid in enumerate(joint_indices):
                q = cur_r[nid]
                q = q / (np.linalg.norm(q) + 1e-8)
                anchor = ref_quats[ji] if ref_quats is not None else (c_quats[fi - 1, ji] if fi > 0 else q)
                if float(np.dot(anchor, q)) < 0.0:
                    q = -q
                c_quats[fi, ji] = q

            if ref_quats is None and fi == 0:
                ref_hips = c_hips[0].copy()
                ref_quats = c_quats[0].copy()

            c_lf[fi] = compute_node_world_pos(left_foot_node, parents, cur_t, cur_r, rest_s)
            c_rf[fi] = compute_node_world_pos(right_foot_node, parents, cur_t, cur_r, rest_s)

        # Foot contacts from cyclic finite-difference foot velocity + height
        root_v3 = np.array([vx, 0.0, vz], dtype=np.float32)
        c_contacts = np.zeros((fc, 2), dtype=np.float32)
        for fi in range(fc):
            p_i, n_i = (fi - 1) % fc, (fi + 1) % fc
            lf_v = (c_lf[n_i] - c_lf[p_i]) / (2.0 * DT)
            rf_v = (c_rf[n_i] - c_rf[p_i]) / (2.0 * DT)
            c_contacts[fi, 0] = 1.0 if (c_lf[fi, 1] < 0.16 and float(np.linalg.norm(lf_v + root_v3)) < 0.95) else 0.0
            c_contacts[fi, 1] = 1.0 if (c_rf[fi, 1] < 0.16 and float(np.linalg.norm(rf_v + root_v3)) < 0.95) else 0.0

        # Compact 6D features [leftFootPos(3), rightFootPos(3)] used by train-motion-nn.py for phase alignment
        c_feats = np.concatenate([c_lf, c_rf], axis=1).astype(np.float32)
        all_feats.append(c_feats)
        all_hips.append(c_hips)
        all_quats.append(c_quats)
        all_rvel.append(c_rvel)
        all_contacts.append(c_contacts)
        loco_records.append({"name": name, "startFrame": sf, "frameCount": fc, "loop": True})
        print(f"  + {name:20s}: {fc:3d}f v=({vx:+.2f}, {vz:+.2f})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    db_bin = OUT_DIR / "motion-db.bin"
    db_layout, db_bytes = write_packed_bin(db_bin, [
        ("features", np.concatenate(all_feats, axis=0).ravel()),
        ("hipsPos", np.concatenate(all_hips, axis=0).ravel()),
        ("jointQuats", np.concatenate(all_quats, axis=0).ravel()),
        ("rootVel", np.concatenate(all_rvel, axis=0).ravel()),
        ("footContacts", np.concatenate(all_contacts, axis=0).ravel()),
    ])
    (OUT_DIR / "motion-db.json").write_text(json.dumps({
        "version": 2,
        "fps": FPS,
        "numFrames": total_frames,
        "numJoints": num_joints,
        "featureDim": 6,
        "hipsJointIndex": joint_indices.index(hips_node),
        "leftFootJointIndex": joint_indices.index(left_foot_node),
        "rightFootJointIndex": joint_indices.index(right_foot_node),
        "jointNames": joint_names,
        "clips": loco_records,
        "layout": db_layout,
    }, indent=2), encoding="utf-8")
    print(f"[build-motion-assets] Saved {db_bin} ({db_bytes / 1024:.1f} KB)")

    # --- 2. Build Action Clips (action-clips.bin + action-clips.json) ---
    act_hips, act_quats, act_records = [], [], []
    act_frames = 0
    print("[build-motion-assets] Extracting airborne/landing action clips...")
    for spec in ACTION_CLIPS:
        name = spec["name"]
        export_name = spec.get("exportName", name)
        anim = anim_by_name.get(name)
        if anim is None:
            raise KeyError(f"Action clip '{name}' not found in {GLB_PATH}!")

        tracks, duration = extract_tracks(gltf, bin_buf, anim)
        fc = max(2, int(round(duration * FPS)) + 1)
        if "maxFrames" in spec:
            fc = min(fc, int(spec["maxFrames"]))
            duration = (fc - 1) * DT
        sf = act_frames
        act_frames += fc

        c_hips = np.zeros((fc, 3), dtype=np.float32)
        c_quats = np.zeros((fc, num_joints, 4), dtype=np.float32)
        c_mid_hand_y = np.zeros((fc,), dtype=np.float32)
        c_min_foot_y = np.zeros((fc,), dtype=np.float32)
        for fi in range(fc):
            t = min(duration, fi * DT)
            cur_t = [x.copy() for x in rest_t]
            cur_r = [x.copy() for x in rest_r]
            for (nid, path), (times, vals) in tracks.items():
                if path == "translation":
                    cur_t[nid] = sample_track(times, vals, t, False)
                else:
                    cur_r[nid] = sample_track(times, vals, t, True)

            c_hips[fi] = cur_t[hips_node]
            lh_w = compute_node_world_pos(left_hand_node, parents, cur_t, cur_r, rest_s)
            rh_w = compute_node_world_pos(right_hand_node, parents, cur_t, cur_r, rest_s)
            lf_w = compute_node_world_pos(left_foot_node, parents, cur_t, cur_r, rest_s)
            rf_w = compute_node_world_pos(right_foot_node, parents, cur_t, cur_r, rest_s)
            c_mid_hand_y[fi] = 0.5 * (float(lh_w[1]) + float(rh_w[1]))
            c_min_foot_y[fi] = min(float(lf_w[1]), float(rf_w[1]))

            for ji, nid in enumerate(joint_indices):
                q = cur_r[nid]
                q = q / (np.linalg.norm(q) + 1e-8)
                anchor = ref_quats[ji] if fi == 0 else c_quats[fi - 1, ji]
                if float(np.dot(anchor, q)) < 0.0:
                    q = -q
                c_quats[fi, ji] = q

        if spec.get("stripJumpHeight"):
            c_hips[:, 0] -= float(c_hips[0, 0] - ref_hips[0])
            for axis in (1, 2):
                delta = c_hips[:, axis] - ref_hips[axis]
                if np.max(np.abs(delta)) > 25.0:
                    c_hips[:, axis] = ref_hips[axis] + np.clip(delta * 0.18, -14.0, 14.0)

        if spec.get("centerHorizontalHips"):
            # Keep rolling body centered inside the physics collider (Hips local Y = forward in Armature space)
            c_hips[:, 0] = ref_hips[0] + np.clip(c_hips[:, 0] - ref_hips[0], -12.0, 12.0)
            c_hips[:, 1] = ref_hips[1] + np.clip((c_hips[:, 1] - ref_hips[1]) * 0.18, -14.0, 14.0)

        if spec.get("stripLinearVertical"):
            # Remove linear vertical root drift (Hips local Z = -worldY*100) so climb loops in-place!
            dz_total = float(c_hips[-1, 2] - c_hips[0, 2])
            ramp = np.linspace(0.0, 1.0, fc, dtype=np.float32)
            c_hips[:, 2] -= ramp * dz_total
            c_mid_hand_y += (ramp * dz_total) * 0.01

        # Canonical hand-height / mantle alignment so Hang / Shimmy / Hop / Climb / Mantle match 1:1!
        if "anchorMantleStartHandY" in spec and "anchorMantleEndFootY" in spec:
            # Linearly shift vertical Hips so frame 0 hands = startHandY (1.93m) AND last frame feet = endFootY (0.08m)
            # This guarantees zero floating above the platform when Climbing To Top finishes!
            d0_m = float(spec["anchorMantleStartHandY"]) - float(c_mid_hand_y[0])
            d1_m = float(spec["anchorMantleEndFootY"]) - float(c_min_foot_y[-1])
            ramp = np.linspace(0.0, 1.0, fc, dtype=np.float32)
            shift_m = d0_m * (1.0 - ramp) + d1_m * ramp
            c_hips[:, 2] -= shift_m * 100.0
            c_mid_hand_y += shift_m
            c_min_foot_y += shift_m
        elif "anchorHandY" in spec:
            target_y = float(spec["anchorHandY"])
            cur_y = float(np.mean(c_mid_hand_y))
            delta_m = target_y - cur_y
            c_hips[:, 2] -= delta_m * 100.0
            c_mid_hand_y += delta_m
        elif "anchorEndHandY" in spec:
            target_y = float(spec["anchorEndHandY"])
            cur_y = float(c_mid_hand_y[-1])
            delta_m = target_y - cur_y
            c_hips[:, 2] -= delta_m * 100.0
            c_mid_hand_y += delta_m
        elif "anchorStartHandY" in spec:
            target_y = float(spec["anchorStartHandY"])
            cur_y = float(c_mid_hand_y[0])
            delta_m = target_y - cur_y
            c_hips[:, 2] -= delta_m * 100.0
            c_mid_hand_y += delta_m

        act_hips.append(c_hips)
        act_quats.append(c_quats)
        act_records.append({
            "name": export_name,
            "startFrame": sf,
            "frameCount": fc,
            "duration": float(duration),
            "loop": bool(spec["loop"]),
        })
        print(f"  + {export_name:30s}: {fc:3d}f ({duration:.2f}s) | handY=[{c_mid_hand_y[0]:.2f}->{c_mid_hand_y[-1]:.2f}m]")

    act_bin = OUT_DIR / "action-clips.bin"
    act_layout, act_bytes = write_packed_bin(act_bin, [
        ("hipsPos", np.concatenate(act_hips, axis=0).ravel()),
        ("jointQuats", np.concatenate(act_quats, axis=0).ravel()),
    ])
    (OUT_DIR / "action-clips.json").write_text(json.dumps({
        "version": 2,
        "fps": FPS,
        "numFrames": act_frames,
        "numJoints": num_joints,
        "hipsJointIndex": joint_indices.index(hips_node),
        "jointNames": joint_names,
        "clips": act_records,
        "layout": act_layout,
    }, indent=2), encoding="utf-8")
    print(f"[build-motion-assets] Saved {act_bin} ({act_bytes / 1024:.1f} KB)")

    # Keep trained motion-nn.json synced with canonical jointNames + T-Pose reference metadata
    nn_json = OUT_DIR / "motion-nn.json"
    if nn_json.is_file():
        nn_data = json.loads(nn_json.read_text(encoding="utf-8"))
        nn_data["jointNames"] = joint_names
        nn_data["sourceRig"] = source_rig_meta
        nn_json.write_text(json.dumps(nn_data, indent=2), encoding="utf-8")
        print(f"[build-motion-assets] Updated {nn_json} with canonical joint names & T-Pose reference")


if __name__ == "__main__":
    main()
