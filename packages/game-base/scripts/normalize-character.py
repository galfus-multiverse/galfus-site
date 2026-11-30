#!/usr/bin/env python3
"""
Offline Character GLB/VRM Normalizer for Galfus Engine Locomotion.

Supports Mixamo (including Sketchfab _00 suffixes), Blender Rigify, VRoid (VRM),
and Mesh2Motion rigs:
  1. Auto-detects the rig profile and renames humanoid bones to canonical names
     ('hips', 'spine', 'spine1', 'spine2', 'neck', 'head', 'leftUpperArm', ...).
  2. Strips all embedded animations and repacks the GLB binary chunk without orphan
     animation buffers (dramatically reducing file size).
  3. Auto-normalizes centimeter-scale models (height > 10m -> scale * 0.01) and
     supports optional --height <meters> scaling.
  4. Precomputes rig proportions, T-Pose restWorldQuats, and fastPath compatibility
     against src/assets/neural/motion-nn.json, writing them into gltf.extras.galfusRig.

Usage:
  python3 scripts/normalize-character.py <input.glb|vrm> <output.glb> [--height 1.80] [--bone-map map.json]
"""

import argparse
import json
import math
import re
import struct
from pathlib import Path

import numpy as np

NN_MANIFEST_PATH = Path("assets/neural/motion-nn.json")
DEFAULT_TARGET_HEIGHT_M = 1.70
MIN_TARGET_HEIGHT_M = 1.20
MAX_TARGET_HEIGHT_M = 2.20

EXCLUDE_RE = re.compile(
    r"(twist|roll|helper|corrective|(^|[_\.\-\s])(ik|ctrl|pole|target|leaf|nub|end|mch|org)($|[_\.\-\s]))",
    re.IGNORECASE,
)

# Exact normalized-token lookup for known rig conventions (after stripping prefix & Sketchfab _00 suffixes)
EXACT_BONE_ALIASES = {
    # Mixamo
    "hips": "hips",
    "spine": "spine",
    "spine1": "spine1",
    "spine2": "spine2",
    "neck": "neck",
    "head": "head",
    "leftshoulder": "leftShoulder",
    "leftarm": "leftUpperArm",
    "leftforearm": "leftLowerArm",
    "lefthand": "leftHand",
    "rightshoulder": "rightShoulder",
    "rightarm": "rightUpperArm",
    "rightforearm": "rightLowerArm",
    "righthand": "rightHand",
    "leftupleg": "leftUpperLeg",
    "leftleg": "leftLowerLeg",
    "leftfoot": "leftFoot",
    "lefttoebase": "leftToe",
    "rightupleg": "rightUpperLeg",
    "rightleg": "rightLowerLeg",
    "rightfoot": "rightFoot",
    "righttoebase": "rightToe",
    # Mesh2Motion
    "pelvis": "hips",
    "spine_01": "spine",
    "spine_02": "spine1",
    "spine_03": "spine2",
    "neck_01": "neck",
    "clavicle_l": "leftShoulder",
    "upperarm_l": "leftUpperArm",
    "lowerarm_l": "leftLowerArm",
    "hand_l": "leftHand",
    "clavicle_r": "rightShoulder",
    "upperarm_r": "rightUpperArm",
    "lowerarm_r": "rightLowerArm",
    "hand_r": "rightHand",
    "thigh_l": "leftUpperLeg",
    "calf_l": "leftLowerLeg",
    "foot_l": "leftFoot",
    "ball_l": "leftToe",
    "thigh_r": "rightUpperLeg",
    "calf_r": "rightLowerLeg",
    "foot_r": "rightFoot",
    "ball_r": "rightToe",
    # VRoid (J_Bip_*)
    "j_bip_c_hips": "hips",
    "j_bip_c_spine": "spine",
    "j_bip_c_chest": "spine1",
    "j_bip_c_upperchest": "spine2",
    "j_bip_c_neck": "neck",
    "j_bip_c_head": "head",
    "j_bip_l_shoulder": "leftShoulder",
    "j_bip_l_upperarm": "leftUpperArm",
    "j_bip_l_lowerarm": "leftLowerArm",
    "j_bip_l_hand": "leftHand",
    "j_bip_r_shoulder": "rightShoulder",
    "j_bip_r_upperarm": "rightUpperArm",
    "j_bip_r_lowerarm": "rightLowerArm",
    "j_bip_r_hand": "rightHand",
    "j_bip_l_upperleg": "leftUpperLeg",
    "j_bip_l_lowerleg": "leftLowerLeg",
    "j_bip_l_foot": "leftFoot",
    "j_bip_l_toebase": "leftToe",
    "j_bip_r_upperleg": "rightUpperLeg",
    "j_bip_r_lowerleg": "rightLowerLeg",
    "j_bip_r_foot": "rightFoot",
    "j_bip_r_toebase": "rightToe",
    # Blender Rigify (DEF- stripped)
    "spine.001": "spine",
    "spine.002": "spine1",
    "spine.003": "spine2",
    "spine.004": "neck",
    "spine.006": "head",
    "shoulder.l": "leftShoulder",
    "upper_arm.l": "leftUpperArm",
    "forearm.l": "leftLowerArm",
    "hand.l": "leftHand",
    "shoulder.r": "rightShoulder",
    "upper_arm.r": "rightUpperArm",
    "forearm.r": "rightLowerArm",
    "hand.r": "rightHand",
    "thigh.l": "leftUpperLeg",
    "shin.l": "leftLowerLeg",
    "foot.l": "leftFoot",
    "toe.l": "leftToe",
    "thigh.r": "rightUpperLeg",
    "shin.r": "rightLowerLeg",
    "foot.r": "rightFoot",
    "toe.r": "rightToe",
}

for _sm, _sc, _s1 in (("left", "left", "l"), ("right", "right", "r")):
    for _fm, _fc in (("thumb", "Thumb"), ("index", "Index"), ("middle", "Middle"), ("ring", "Ring"), ("pinky", "Pinky")):
        for _seg in ("1", "2", "3", "4"):
            EXACT_BONE_ALIASES[f"{_sm}hand{_fm}{_seg}"] = f"{_sc}{_fc}{_seg}"
            EXACT_BONE_ALIASES[f"j_bip_{_s1}_{_fm}{_seg}"] = f"{_sc}{_fc}{_seg}"
            EXACT_BONE_ALIASES[f"{_fm}_0{_seg}_{_s1}"] = f"{_sc}{_fc}{_seg}"
            EXACT_BONE_ALIASES[f"{_fm}.0{_seg}.{_s1}"] = f"{_sc}{_fc}{_seg}"
            EXACT_BONE_ALIASES[f"f_{_fm}.0{_seg}.{_s1}"] = f"{_sc}{_fc}{_seg}"


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float32)


def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv, qw = q[:3], q[3]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def quat_from_to(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Shortest-arc quaternion rotating unit vector v_from onto unit vector v_to."""
    a = v_from / (np.linalg.norm(v_from) + 1e-8)
    b = v_to / (np.linalg.norm(v_to) + 1e-8)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 0.99999:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    if dot < -0.99999:
        return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    axis = np.cross(a, b)
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    angle = math.acos(dot)
    half = angle * 0.5
    s = math.sin(half)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(half)], dtype=np.float32)


def load_glb(path: Path):
    data = path.read_bytes()
    magic, _, _ = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError(f"Invalid GLB/VRM file: {path}")
    jlen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    blen, _ = struct.unpack_from("<II", data, bin_off)
    bin_buf = bytes(data[bin_off + 8 : bin_off + 8 + blen])
    return gltf, bin_buf


def save_glb(path: Path, gltf: dict, bin_buf: bytes):
    # Pad BIN to 4-byte boundary
    bin_pad = (4 - (len(bin_buf) % 4)) % 4
    bin_padded = bin_buf + (b"\x00" * bin_pad)
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(bin_padded)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_padded = json_bytes + (b" " * json_pad)

    total_len = 12 + 8 + len(json_padded) + 8 + len(bin_padded)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    jchunk = struct.pack("<II", len(json_padded), 0x4E4F534A) + json_padded
    bchunk = struct.pack("<II", len(bin_padded), 0x004E4942) + bin_padded

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + jchunk + bchunk)


def clean_bone_token(raw_name: str) -> str:
    s = raw_name.split(":")[-1].strip()
    # Strip Sketchfab export numeric suffixes like _00, _01, _031
    s = re.sub(r"_0\d+$", "", s)
    # Strip Blender Rigify DEF- prefix
    if s.lower().startswith("def-"):
        s = s[4:]
    return s.lower()


def detect_profile(joint_names: list[str], gltf: dict | None = None) -> str:
    if gltf:
        exts = gltf.get("extensions", {})
        if "VRM" in exts or "VRMC_vrm" in exts:
            return "vrm"
    joined = " ".join(joint_names).lower()
    if "mixamorig" in joined:
        return "mixamo"
    if "j_bip_" in joined:
        return "vroid"
    if "def-upper_arm" in joined or "def-thigh" in joined or ("upper_arm.l" in joined and "thigh.l" in joined):
        return "rigify"
    if "pelvis" in joined and "calf_l" in joined:
        return "mesh2motion"
    return "generic"


VRM_BONE_TO_CANONICAL = {
    "hips": "hips",
    "spine": "spine",
    "chest": "spine1",
    "upperChest": "spine2",
    "neck": "neck",
    "head": "head",
    "leftShoulder": "leftShoulder",
    "leftUpperArm": "leftUpperArm",
    "leftLowerArm": "leftLowerArm",
    "leftHand": "leftHand",
    "rightShoulder": "rightShoulder",
    "rightUpperArm": "rightUpperArm",
    "rightLowerArm": "rightLowerArm",
    "rightHand": "rightHand",
    "leftUpperLeg": "leftUpperLeg",
    "leftLowerLeg": "leftLowerLeg",
    "leftFoot": "leftFoot",
    "leftToes": "leftToe",
    "rightUpperLeg": "rightUpperLeg",
    "rightLowerLeg": "rightLowerLeg",
    "rightFoot": "rightFoot",
    "rightToes": "rightToe",
}
for _side in ("left", "right"):
    for _vrm_f, _can_f in (("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Little", "Pinky")):
        VRM_BONE_TO_CANONICAL[f"{_side}{_vrm_f}Proximal"] = f"{_side}{_can_f}1"
        VRM_BONE_TO_CANONICAL[f"{_side}{_vrm_f}Intermediate"] = f"{_side}{_can_f}2"
        VRM_BONE_TO_CANONICAL[f"{_side}{_vrm_f}Distal"] = f"{_side}{_can_f}3"
    VRM_BONE_TO_CANONICAL[f"{_side}ThumbMetacarpal"] = f"{_side}Thumb1"


def extract_vrm_bone_map(gltf: dict) -> dict[str, int]:
    """Reads native VRM 0.x (`extensions.VRM`) or VRM 1.0 (`extensions.VRMC_vrm`) humanoid bone bindings."""
    out: dict[str, int] = {}
    exts = gltf.get("extensions", {})
    # VRM 0.x: extensions.VRM.humanoid.humanBones = [{ bone: "hips", node: 9 }, ...]
    vrm0 = exts.get("VRM", {})
    for entry in vrm0.get("humanoid", {}).get("humanBones", []):
        canon = VRM_BONE_TO_CANONICAL.get(entry.get("bone", ""))
        nid = entry.get("node")
        if canon and isinstance(nid, int) and canon not in out:
            out[canon] = nid
    # VRM 1.0: extensions.VRMC_vrm.humanoid.humanBones = { hips: { node: 9 }, ... }
    vrm1 = exts.get("VRMC_vrm", {})
    hb1 = vrm1.get("humanoid", {}).get("humanBones", {})
    if isinstance(hb1, dict):
        for bname, info in hb1.items():
            canon = VRM_BONE_TO_CANONICAL.get(bname)
            nid = info.get("node") if isinstance(info, dict) else None
            if canon and isinstance(nid, int) and canon not in out:
                out[canon] = nid
    return out


def match_bone_regex(raw_name: str, profile: str, has_thigh: bool = False, has_thumb0: bool = False) -> str | None:
    if EXCLUDE_RE.search(raw_name):
        return None
    token = clean_bone_token(raw_name)

    # Special Rigify case: spine (without .00x) is pelvis/hips
    if profile == "rigify" and token == "spine":
        return "hips"

    if token in EXACT_BONE_ALIASES:
        return EXACT_BONE_ALIASES[token]

    # Generic fallback regex with side extraction
    side = None
    if re.search(r"(^|[_\.\-\s])(left|l)($|[_\.\-\s])|^left|left$", token):
        side = "left"
    elif re.search(r"(^|[_\.\-\s])(right|r)($|[_\.\-\s])|^right|right$", token):
        side = "right"

    if side is None:
        if re.search(r"hips|pelvis", token):
            return "hips"
        if re.search(r"upper_?chest|spine[_\s]?0?3|spine2", token):
            return "spine2"
        if re.search(r"chest|spine[_\s]?0?2|spine1", token):
            return "spine1"
        if re.search(r"spine", token):
            return "spine"
        if re.search(r"neck", token):
            return "neck"
        if re.search(r"\bhead\b|^head", token):
            return "head"
        return None

    if re.search(r"shoulder|clavicle", token):
        return f"{side}Shoulder"
    if re.search(r"upper_?arm|up_?arm|(^|[_\.\-\s])arm($|[_\.\-\s])", token):
        return f"{side}UpperArm"
    if re.search(r"fore_?arm|lower_?arm|elbow", token):
        return f"{side}LowerArm"
    if re.search(r"hand|wrist", token):
        return f"{side}Hand"
    if re.search(r"thigh|upper_?leg|up_?leg", token):
        return f"{side}UpperLeg"
    if re.search(r"calf|shin|lower_?leg|knee", token):
        return f"{side}LowerLeg"
    if re.search(r"(^|[_\.\-\s])leg($|[_\.\-\s])", token):
        # If the skeleton already has explicit Thigh bones (e.g. VRChat), 'Leg.L' is lowerLeg; otherwise upperLeg!
        return f"{side}LowerLeg" if has_thigh else f"{side}UpperLeg"
    if re.search(r"foot|ankle", token):
        return f"{side}Foot"
    if re.search(r"toe|ball", token):
        return f"{side}Toe"

    # Generic finger matcher (covers Rigify f_index.01.L, VRChat Index.L/Index.001.L/Littlex.002.L,
    # Unity/Sketchfab IndexFinger1_L, Thumb0_L/Thumb 1.L, etc.)
    finger_map = (
        (r"thumb", "Thumb"),
        (r"index", "Index"),
        (r"middle", "Middle"),
        (r"ring", "Ring"),
        (r"pinky|little", "Pinky"),
    )
    for f_pat, f_canon in finger_map:
        if re.search(f_pat, token):
            # Blender .001/.002/.003 suffix (base bone without number is segment 1, .001 -> 2, .002 -> 3)
            m_dot = re.search(r"\.00([1-4])", token)
            if m_dot:
                seg = min(4, int(m_dot.group(1)) + 1)
                return f"{side}{f_canon}{seg}"
            # Explicit segment number: .01..04, _1..4, Finger1..3, Thumb0..2, "Thumb 1"
            m_num = re.search(r"(?:finger|[_\.\s]|thumb|index|middle|ring|pinky|little)0?([0-4])(?=$|[_\.\s])", token)
            if m_num:
                n = int(m_num.group(1))
                # 0-indexed thumbs (Thumb0/Thumb1/Thumb2) -> shift all by +1 to 1..3
                seg = min(4, n + 1) if (f_canon == "Thumb" and has_thumb0) else max(1, min(4, n))
                return f"{side}{f_canon}{seg}"
            # Base bone without segment number (e.g. "Index.L", "Middle.L", "Littlex.L") -> segment 1
            return f"{side}{f_canon}1"
    return None


def mat4_to_trs(m_flat: list[float]):
    """Decomposes a glTF 2.0 column-major 4x4 matrix into (translation, rotation_xyzw, scale)."""
    # glTF stores column-major: m[col*4 + row]
    tx, ty, tz = float(m_flat[12]), float(m_flat[13]), float(m_flat[14])
    c0 = np.array([m_flat[0], m_flat[1], m_flat[2]], dtype=np.float64)
    c1 = np.array([m_flat[4], m_flat[5], m_flat[6]], dtype=np.float64)
    c2 = np.array([m_flat[8], m_flat[9], m_flat[10]], dtype=np.float64)
    sx = float(np.linalg.norm(c0))
    sy = float(np.linalg.norm(c1))
    sz = float(np.linalg.norm(c2))
    if np.dot(np.cross(c0, c1), c2) < 0.0:
        sx = -sx
    r0 = c0 / (sx if abs(sx) > 1e-12 else 1.0)
    r1 = c1 / (sy if abs(sy) > 1e-12 else 1.0)
    r2 = c2 / (sz if abs(sz) > 1e-12 else 1.0)
    # Rotation matrix R with columns r0, r1, r2 -> R[row, col]
    m00, m01, m02 = r0[0], r1[0], r2[0]
    m10, m11, m12 = r0[1], r1[1], r2[1]
    m20, m21, m22 = r0[2], r1[2], r2[2]
    trace = m00 + m11 + m22
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    q /= np.linalg.norm(q) + 1e-12
    return (
        [float(tx), float(ty), float(tz)],
        [float(q[0]), float(q[1]), float(q[2]), float(q[3])],
        [float(sx), float(sy), float(sz)],
    )


def decompose_node_matrices(nodes: list[dict]) -> int:
    """Converts all glTF `matrix` nodes to standard TRS (`translation`, `rotation`, `scale`)."""
    count = 0
    for n in nodes:
        if "matrix" in n:
            t, r, s = mat4_to_trs(n.pop("matrix"))
            n["translation"] = t
            n["rotation"] = r
            n["scale"] = s
            count += 1
    return count


def read_accessor_array(gltf: dict, bin_buf: bytes, acc_idx: int) -> np.ndarray | None:
    """Reads a glTF accessor into a numpy array (supports FLOAT, UNSIGNED_BYTE, UNSIGNED_SHORT, UNSIGNED_INT)."""
    acc = gltf["accessors"][acc_idx]
    if "bufferView" not in acc:
        return None
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_map = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    type_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
    dtype = comp_map.get(acc["componentType"])
    nc = type_counts.get(acc["type"])
    if dtype is None or nc is None:
        return None
    count = acc["count"]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0)
    elem_bytes = np.dtype(dtype).itemsize * nc
    if stride and stride > elem_bytes:
        raw = np.frombuffer(bin_buf, dtype=np.uint8, count=count * stride, offset=off).reshape(count, stride)
        arr = np.frombuffer(np.ascontiguousarray(raw[:, :elem_bytes]).tobytes(), dtype=dtype).reshape(count, nc)
    else:
        arr = np.frombuffer(bin_buf, dtype=dtype, count=count * nc, offset=off).reshape(count, nc)
    return arr


def compute_torso_elbow_clearance(
    gltf: dict,
    bin_buf: bytes,
    canonical_to_node: dict[str, int],
    get_world,
    hips_nid: int,
    shoulder_half_w: float,
    upper_arm_len: float,
) -> tuple[float, str]:
    """
    Measures real 3D torso/clothing half-width & arm tube radius from skinned mesh vertices
    (filtered by JOINTS_0 so T-Pose and A-Pose models both separate torso from arms cleanly),
    then computes the exact outward T-Pose calibration angle needed so elbows never clip the body!
    """
    skins = gltf.get("skins", [])
    if not skins or upper_arm_len < 0.05:
        return 0.0, ""

    # Compute bind-pose world scale (same as measure_visual_height)
    _, _, j_scl = get_world(hips_nid)
    j_scale = float(np.mean(np.abs(j_scl)))
    ibm_scale = 1.0
    if "inverseBindMatrices" in skins[0] and hips_nid in skins[0]["joints"]:
        ji = skins[0]["joints"].index(hips_nid)
        ibm_arr = read_accessor_array(gltf, bin_buf, skins[0]["inverseBindMatrices"])
        if ibm_arr is not None:
            m = ibm_arr[ji].reshape(4, 4)
            ibm_scale = float((np.linalg.norm(m[0, :3]) + np.linalg.norm(m[1, :3]) + np.linalg.norm(m[2, :3])) / 3.0)
    bind_scale = j_scale * ibm_scale

    torso_nids = {canonical_to_node[k] for k in ("hips", "spine", "spine1", "spine2") if k in canonical_to_node}
    arm_nids = {
        canonical_to_node[k]
        for k in ("leftUpperArm", "leftLowerArm", "rightUpperArm", "rightLowerArm")
        if k in canonical_to_node
    }

    lua_pos, _, _ = get_world(canonical_to_node["leftUpperArm"])
    lla_pos, _, _ = get_world(canonical_to_node["leftLowerArm"])
    hips_pos, _, _ = get_world(hips_nid)

    # Vertical band where resting elbows & forearms sit alongside the torso/waist/hips
    y_lo = float(hips_pos[1]) - 0.04
    y_hi = float(lua_pos[1]) - 0.04

    torso_abs_x = []
    arm_radii = []
    arm_axis = lla_pos - lua_pos
    arm_axis_len = float(np.linalg.norm(arm_axis)) + 1e-8
    arm_axis_u = arm_axis / arm_axis_len

    for node in gltf.get("nodes", []):
        if "mesh" not in node or "skin" not in node:
            continue
        skin = skins[node["skin"]]
        joints = skin.get("joints", [])
        torso_jidx = {i for i, jn in enumerate(joints) if jn in torso_nids}
        arm_jidx = {i for i, jn in enumerate(joints) if jn in arm_nids}
        if not torso_jidx and not arm_jidx:
            continue

        mesh = gltf["meshes"][node["mesh"]]
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs or "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                continue
            pos = read_accessor_array(gltf, bin_buf, attrs["POSITION"])
            j0 = read_accessor_array(gltf, bin_buf, attrs["JOINTS_0"])
            w0 = read_accessor_array(gltf, bin_buf, attrs["WEIGHTS_0"])
            if pos is None or j0 is None or w0 is None:
                continue

            pos_w = pos.astype(np.float32) * bind_scale
            dom_j = j0[np.arange(len(j0)), np.argmax(w0, axis=1)]

            if torso_jidx:
                t_mask = np.isin(dom_j, list(torso_jidx)) & (pos_w[:, 1] >= y_lo) & (pos_w[:, 1] <= y_hi)
                if np.any(t_mask):
                    torso_abs_x.append(np.abs(pos_w[t_mask, 0]))

            if arm_jidx and canonical_to_node["leftUpperArm"] in joints:
                lua_ji = joints.index(canonical_to_node["leftUpperArm"])
                a_mask = dom_j == lua_ji
                if np.any(a_mask):
                    rel = pos_w[a_mask] - lua_pos
                    proj = np.dot(rel, arm_axis_u)
                    mid_mask = (proj >= arm_axis_len * 0.25) & (proj <= arm_axis_len * 0.95)
                    if np.any(mid_mask):
                        perp = rel[mid_mask] - np.outer(proj[mid_mask], arm_axis_u)
                        arm_radii.append(np.linalg.norm(perp, axis=1))

    if not torso_abs_x:
        return 0.0, ""

    all_tx = np.concatenate(torso_abs_x)
    # 95th percentile avoids single stray cape/belt vertices while capturing real torso/jacket width
    torso_half_w = float(np.percentile(all_tx, 95))
    arm_radius = float(np.percentile(np.concatenate(arm_radii), 85)) if arm_radii else 0.042
    arm_radius = max(0.032, min(0.085, arm_radius))

    # In Standing Idle, Mixamo/PhaseNet drops arms ~78 deg from T-Pose (~12 deg outward from vertical).
    # Compute where the elbow center lands at 12 deg outward vs required torso_half_w + arm_radius + 2.5cm gap.
    idle_out_rad = math.radians(12.0)
    elbow_x_at_idle = shoulder_half_w + upper_arm_len * math.sin(idle_out_rad)
    required_elbow_x = torso_half_w + arm_radius + 0.025

    if required_elbow_x <= elbow_x_at_idle:
        return 0.0, f"torsoW={torso_half_w:.2f}m armR={arm_radius:.2f}m (clear)"

    needed_sin = min(0.65, max(0.0, (required_elbow_x - shoulder_half_w) / max(0.08, upper_arm_len)))
    clearance_rad = max(0.0, math.asin(needed_sin) - idle_out_rad)
    if clearance_rad < math.radians(2.0):
        return 0.0, f"torsoW={torso_half_w:.2f}m armR={arm_radius:.2f}m (clear)"
    clearance_rad = min(math.radians(26.0), clearance_rad)
    note = f"torsoW={torso_half_w:.2f}m armR={arm_radius:.2f}m -> +{math.degrees(clearance_rad):.1f}deg"
    return clearance_rad, note


def measure_visual_height(gltf: dict, bin_buf: bytes, nodes: list[dict], get_world, hips_nid: int, head_nid: int, lf_nid: int, rf_nid: int) -> float:
    """Measures true rendered character height in meters from skinned mesh bounds (fallback: skeleton)."""
    min_y = float("inf")
    max_y = float("-inf")
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            acc = gltf["accessors"][pos_idx]
            if "min" in acc and "max" in acc:
                min_y = min(min_y, float(acc["min"][1]))
                max_y = max(max_y, float(acc["max"][1]))

    head_pos, _, _ = get_world(head_nid)
    lf_pos, _, _ = get_world(lf_nid)
    rf_pos, _, _ = get_world(rf_nid)
    skel_height = float(head_pos[1] - min(lf_pos[1], rf_pos[1])) * 1.15

    if math.isfinite(min_y) and math.isfinite(max_y) and (max_y - min_y) > 1e-3:
        # Compute effective bind-pose scale: ||jointWorldScale(hips)|| * ||IBM_scale(hips)||
        _, _, j_scl = get_world(hips_nid)
        j_scale = float(np.mean(np.abs(j_scl)))
        ibm_scale = 1.0
        skins = gltf.get("skins", [])
        if skins and "inverseBindMatrices" in skins[0]:
            skin = skins[0]
            if hips_nid in skin["joints"]:
                ji = skin["joints"].index(hips_nid)
                acc = gltf["accessors"][skin["inverseBindMatrices"]]
                bv = gltf["bufferViews"][acc["bufferView"]]
                off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0) + ji * 64
                m = np.frombuffer(bin_buf, dtype=np.float32, count=16, offset=off).reshape(4, 4)
                ibm_scale = float(
                    (np.linalg.norm(m[0, :3]) + np.linalg.norm(m[1, :3]) + np.linalg.norm(m[2, :3])) / 3.0
                )
        bind_scale = j_scale * ibm_scale
        mesh_height = (max_y - min_y) * bind_scale
        # Guard against oversized props, weapons, or multi-skin VRM bounds distorting character height
        if skel_height > 0.1 and (mesh_height > skel_height * 1.55 or mesh_height < skel_height * 0.75):
            print(
                f"[normalize-character] Mesh bounds ({mesh_height:.2f}m) diverge from skeleton ({skel_height:.2f}m) -> using skeleton height"
            )
            return skel_height
        return mesh_height

    return skel_height


def compute_world_transforms(nodes: list[dict]):
    parents = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    local_t = [np.array(n.get("translation", [0.0, 0.0, 0.0]), dtype=np.float32) for n in nodes]
    local_r = [np.array(n.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32) for n in nodes]
    local_s = [np.array(n.get("scale", [1.0, 1.0, 1.0]), dtype=np.float32) for n in nodes]

    def get_world(nid: int):
        chain = []
        cur = nid
        while cur is not None:
            chain.append(cur)
            cur = parents.get(cur)
        chain.reverse()
        pos = np.zeros(3, dtype=np.float32)
        rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        scl = np.ones(3, dtype=np.float32)
        for k in chain:
            pos = pos + quat_rotate(rot, local_t[k] * scl)
            rot = quat_mul(rot, local_r[k])
            scl = scl * local_s[k]
        rot = rot / (np.linalg.norm(rot) + 1e-8)
        return pos, rot, scl

    return parents, get_world


def strip_animations_and_repack(gltf: dict, bin_buf: bytes) -> bytes:
    """Removes animations[] and repacks only referenced bufferViews into a compact BIN chunk."""
    gltf.pop("animations", None)

    # Collect all referenced accessor indices across meshes, skins, and nodes
    used_accessors = set()
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                used_accessors.add(prim["indices"])
            for acc_idx in prim.get("attributes", {}).values():
                used_accessors.add(acc_idx)
            for morph in prim.get("targets", []):
                for acc_idx in morph.values():
                    used_accessors.add(acc_idx)
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            used_accessors.add(skin["inverseBindMatrices"])

    used_bvs = set()
    accessors = gltf.get("accessors", [])
    for ai in used_accessors:
        acc = accessors[ai]
        if "bufferView" in acc:
            used_bvs.add(acc["bufferView"])
        if "sparse" in acc:
            used_bvs.add(acc["sparse"]["indices"]["bufferView"])
            used_bvs.add(acc["sparse"]["values"]["bufferView"])
    for img in gltf.get("images", []):
        if "bufferView" in img:
            used_bvs.add(img["bufferView"])

    # Remap accessors
    old_to_new_acc = {}
    new_accessors = []
    for old_i in sorted(used_accessors):
        old_to_new_acc[old_i] = len(new_accessors)
        new_accessors.append(accessors[old_i])
    gltf["accessors"] = new_accessors

    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if "indices" in prim:
                prim["indices"] = old_to_new_acc[prim["indices"]]
            prim["attributes"] = {k: old_to_new_acc[v] for k, v in prim.get("attributes", {}).items()}
            if "targets" in prim:
                prim["targets"] = [{k: old_to_new_acc[v] for k, v in m.items()} for m in prim["targets"]]
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = old_to_new_acc[skin["inverseBindMatrices"]]

    # Repack used bufferViews tightly (4-byte aligned)
    old_bvs = gltf.get("bufferViews", [])
    old_to_new_bv = {}
    new_bvs = []
    out_chunks = bytearray()
    for old_i in sorted(used_bvs):
        bv = dict(old_bvs[old_i])
        off = bv.get("byteOffset", 0)
        length = bv["byteLength"]
        pad = (4 - (len(out_chunks) % 4)) % 4
        if pad:
            out_chunks.extend(b"\x00" * pad)
        bv["byteOffset"] = len(out_chunks)
        out_chunks.extend(bin_buf[off : off + length])
        old_to_new_bv[old_i] = len(new_bvs)
        new_bvs.append(bv)
    gltf["bufferViews"] = new_bvs

    for acc in gltf["accessors"]:
        if "bufferView" in acc:
            acc["bufferView"] = old_to_new_bv[acc["bufferView"]]
        if "sparse" in acc:
            acc["sparse"]["indices"]["bufferView"] = old_to_new_bv[acc["sparse"]["indices"]["bufferView"]]
            acc["sparse"]["values"]["bufferView"] = old_to_new_bv[acc["sparse"]["values"]["bufferView"]]
    for img in gltf.get("images", []):
        if "bufferView" in img:
            img["bufferView"] = old_to_new_bv[img["bufferView"]]

    return bytes(out_chunks)


def main():
    parser = argparse.ArgumentParser(description="Normalize external GLB/VRM character for Galfus Engine.")
    parser.add_argument("input", type=Path, help="Input .glb or .vrm file")
    parser.add_argument("output", type=Path, help="Output normalized .glb file")
    parser.add_argument(
        "--height",
        type=float,
        default=DEFAULT_TARGET_HEIGHT_M,
        help=f"Target total height in meters (default {DEFAULT_TARGET_HEIGHT_M:.2f}m, clamped to {MIN_TARGET_HEIGHT_M:.2f}..{MAX_TARGET_HEIGHT_M:.2f}m)",
    )
    parser.add_argument("--bone-map", type=Path, default=None, help="Optional JSON override { canonicalBone: rawNodeName }")
    args = parser.parse_args()

    in_size = args.input.stat().st_size
    gltf, bin_buf = load_glb(args.input)
    nodes = gltf.get("nodes", [])
    skins = gltf.get("skins", [])
    if not skins:
        raise ValueError(f"No skin/skeleton found in {args.input}")

    # Union all joints across all skins (VRM files often split head/body/hair across multiple skins)
    joint_indices = []
    seen_j = set()
    for sk in skins:
        for j in sk.get("joints", []):
            if j not in seen_j:
                seen_j.add(j)
                joint_indices.append(j)
    raw_names = [nodes[j].get("name", f"joint_{j}") for j in joint_indices]
    profile = detect_profile(raw_names, gltf)
    has_thigh = any("thigh" in n.lower() for n in raw_names)
    has_thumb0 = any("thumb0" in n.lower() for n in raw_names)

    overrides = {}
    if args.bone_map and args.bone_map.is_file():
        overrides = json.loads(args.bone_map.read_text(encoding="utf-8"))
    inv_overrides = {v: k for k, v in overrides.items()}

    # 1. Map skin joints to canonical names (VRM metadata first, then overrides & regex)
    canonical_to_node: dict[str, int] = extract_vrm_bone_map(gltf) if profile == "vrm" else {}
    for j in joint_indices:
        rn = nodes[j].get("name", "")
        canon = inv_overrides.get(rn) or match_bone_regex(rn, profile, has_thigh, has_thumb0)
        if not canon:
            continue
        if canon not in canonical_to_node:
            canonical_to_node[canon] = j
        elif profile == "rigify" and rn.lower().startswith("def-"):
            canonical_to_node[canon] = j

    required = [
        "hips", "spine", "neck", "head",
        "leftUpperArm", "leftLowerArm", "leftHand",
        "rightUpperArm", "rightLowerArm", "rightHand",
        "leftUpperLeg", "leftLowerLeg", "leftFoot",
        "rightUpperLeg", "rightLowerLeg", "rightFoot",
    ]
    missing = [b for b in required if b not in canonical_to_node]
    if missing:
        raise ValueError(f"Missing required humanoid bones in {args.input} (profile={profile}): {missing}")

    # Rename mapped nodes in-place to canonical names
    for canon, nid in canonical_to_node.items():
        nodes[nid]["name"] = canon

    # 1b. Decompose any glTF `matrix` nodes into standard TRS so scaling & world transforms are always exact
    decomposed = decompose_node_matrices(nodes)
    if decomposed:
        print(f"[normalize-character] Decomposed {decomposed} glTF matrix node(s) into TRS")

    # 1c. Auto-orient -Z facing models (e.g. VRM 0.x) to canonical +Z forward (leftUpperArm.x > rightUpperArm.x)
    parents, get_world = compute_world_transforms(nodes)
    lua_chk, _, _ = get_world(canonical_to_node["leftUpperArm"])
    rua_chk, _, _ = get_world(canonical_to_node["rightUpperArm"])
    if float(lua_chk[0]) < float(rua_chk[0]):
        q_flip_y = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        scene = gltf["scenes"][gltf.get("scene", 0)]
        for root_nid in scene.get("nodes", []):
            r = np.array(nodes[root_nid].get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float32)
            r_new = quat_mul(q_flip_y, r)
            r_new /= np.linalg.norm(r_new) + 1e-8
            nodes[root_nid]["rotation"] = [float(x) for x in r_new]
        parents, get_world = compute_world_transforms(nodes)
        print("[normalize-character] Detected -Z facing rig (e.g. VRM 0.x) -> rotated 180deg around Y to +Z forward")

    # 2. Measure true rendered height (mesh + skeleton) and normalize to clamped target height (default 1.70m)
    measured_height = measure_visual_height(
        gltf,
        bin_buf,
        nodes,
        get_world,
        canonical_to_node["hips"],
        canonical_to_node["head"],
        canonical_to_node["leftFoot"],
        canonical_to_node["rightFoot"],
    )

    target_height = max(MIN_TARGET_HEIGHT_M, min(MAX_TARGET_HEIGHT_M, float(args.height)))
    if abs(target_height - float(args.height)) > 1e-4:
        print(
            f"[normalize-character] Clamped requested height {args.height:.2f}m -> {target_height:.2f}m "
            f"(range {MIN_TARGET_HEIGHT_M:.2f}..{MAX_TARGET_HEIGHT_M:.2f}m)"
        )

    scale_factor = 1.0
    if measured_height > 0.05:
        scale_factor = target_height / measured_height
        print(
            f"[normalize-character] Measured rendered height {measured_height:.2f}m -> "
            f"target {target_height:.2f}m (scale factor={scale_factor:.4f})"
        )

    if abs(scale_factor - 1.0) > 1e-4:
        scene = gltf["scenes"][gltf.get("scene", 0)]
        for root_nid in scene.get("nodes", []):
            s = nodes[root_nid].get("scale", [1.0, 1.0, 1.0])
            nodes[root_nid]["scale"] = [float(s[0]) * scale_factor, float(s[1]) * scale_factor, float(s[2]) * scale_factor]
        parents, get_world = compute_world_transforms(nodes)

    # 3. Precompute rig proportions & T-Pose restWorldQuats
    hips_pos, _, _ = get_world(canonical_to_node["hips"])
    lu_pos, _, _ = get_world(canonical_to_node["leftUpperLeg"])
    ll_pos, _, _ = get_world(canonical_to_node["leftLowerLeg"])
    lf_pos, _, _ = get_world(canonical_to_node["leftFoot"])
    rf_pos, _, _ = get_world(canonical_to_node["rightFoot"])
    lua_pos, _, _ = get_world(canonical_to_node["leftUpperArm"])
    lla_pos, _, _ = get_world(canonical_to_node["leftLowerArm"])
    lh_pos, _, _ = get_world(canonical_to_node["leftHand"])
    head_pos, _, _ = get_world(canonical_to_node["head"])

    min_foot_y = float(min(lf_pos[1], rf_pos[1]))
    leg_len = float(np.linalg.norm(ll_pos - lu_pos) + np.linalg.norm(lf_pos - ll_pos))
    arm_len = float(np.linalg.norm(lla_pos - lua_pos) + np.linalg.norm(lh_pos - lla_pos))
    hip_height = float(hips_pos[1])
    ankle_height = max(0.04, min(0.16, min_foot_y))
    total_height = float(target_height)

    rest_world_quats = {}
    raw_rest_world_quats = {}
    for canon, nid in canonical_to_node.items():
        _, rwq, _ = get_world(nid)
        rest_world_quats[canon] = rwq.copy()
        raw_rest_world_quats[canon] = rwq.copy()

    # 3b. Automatic T-Pose Calibration (fixes A-Pose wide legs & torso/elbow collisions using real 3D mesh!)
    calibration_notes = []
    shoulder_half_w = 0.5 * abs(float(lua_pos[0]) - float(get_world(canonical_to_node["rightUpperArm"])[0][0]))
    hip_half_w = 0.5 * abs(float(lu_pos[0]) - float(get_world(canonical_to_node["rightUpperLeg"])[0][0]))
    upper_arm_len = float(np.linalg.norm(lla_pos - lua_pos))

    # Measure actual 3D torso/clothing width + arm tube radius so elbows never clip the body on any rig
    mesh_clearance_rad, mesh_clr_note = compute_torso_elbow_clearance(
        gltf,
        bin_buf,
        canonical_to_node,
        get_world,
        canonical_to_node["hips"],
        shoulder_half_w,
        upper_arm_len,
    )
    # Fallback geometric narrow-shoulder clearance if mesh weights were unavailable
    geom_clearance_rad = 0.0
    if shoulder_half_w < hip_half_w * 1.45:
        narrow_ratio = min(1.0, (hip_half_w * 1.45 - shoulder_half_w) / max(0.05, hip_half_w * 0.6))
        geom_clearance_rad = math.radians(6.0 + 7.0 * narrow_ratio)

    arm_clearance_rad = max(mesh_clearance_rad, geom_clearance_rad)
    if mesh_clr_note:
        print(f"[normalize-character] Elbow-torso clearance check: {mesh_clr_note}")

    # Check both legs (upperLeg -> lowerLeg and lowerLeg -> foot)
    for side_name, side_sign in (("left", 1.0), ("right", -1.0)):
        up_key = f"{side_name}UpperLeg"
        lo_key = f"{side_name}LowerLeg"
        ft_key = f"{side_name}Foot"
        p_up, _, _ = get_world(canonical_to_node[up_key])
        p_lo, _, _ = get_world(canonical_to_node[lo_key])
        p_ft, _, _ = get_world(canonical_to_node[ft_key])

        # Target slight natural stance (~2.5 deg outward from hip, approx shoulder-width at feet)
        des_leg_dir = np.array([side_sign * 0.04, -1.0, 0.0], dtype=np.float32)
        des_leg_dir /= np.linalg.norm(des_leg_dir)

        cur_up_dir = p_lo - p_up
        cur_up_dir[2] = 0.0  # only correct coronal (X/Y) spread, preserve natural sagittal knee bend
        up_spread_deg = math.degrees(math.acos(np.clip(float(np.dot(cur_up_dir / (np.linalg.norm(cur_up_dir) + 1e-8), des_leg_dir)), -1.0, 1.0)))
        if up_spread_deg > 4.0:
            q_fix = quat_from_to(cur_up_dir, des_leg_dir)
            rest_world_quats[up_key] = quat_mul(q_fix, rest_world_quats[up_key])
            calibration_notes.append(f"{up_key} spread {up_spread_deg:.1f}deg->vertical")

        cur_lo_dir = p_ft - p_lo
        cur_lo_dir[2] = 0.0
        lo_spread_deg = math.degrees(math.acos(np.clip(float(np.dot(cur_lo_dir / (np.linalg.norm(cur_lo_dir) + 1e-8), des_leg_dir)), -1.0, 1.0)))
        if lo_spread_deg > 4.0:
            q_fix_lo = quat_from_to(cur_lo_dir, des_leg_dir)
            rest_world_quats[lo_key] = quat_mul(q_fix_lo, rest_world_quats[lo_key])
            # Keep ankle/foot/toe flat with the calibrated lower leg
            rest_world_quats[ft_key] = quat_mul(q_fix_lo, rest_world_quats[ft_key])
            toe_key = f"{side_name}Toe"
            if toe_key in rest_world_quats:
                rest_world_quats[toe_key] = quat_mul(q_fix_lo, rest_world_quats[toe_key])
            calibration_notes.append(f"{lo_key} spread {lo_spread_deg:.1f}deg->vertical")

        # Check both arms (upperArm -> lowerArm -> hand -> fingers)
        ua_key = f"{side_name}UpperArm"
        la_key = f"{side_name}LowerArm"
        hd_key = f"{side_name}Hand"
        p_ua, _, _ = get_world(canonical_to_node[ua_key])
        p_la, _, _ = get_world(canonical_to_node[la_key])
        p_hd, _, _ = get_world(canonical_to_node[hd_key])

        # Desired canonical T-Pose arm vector: horizontal (+side_sign, 0, 0) tilted slightly UP (+Y)
        # by arm_clearance_rad so when animations lower the arms, they clear narrow torsos cleanly!
        des_arm_dir = np.array([side_sign * math.cos(arm_clearance_rad), math.sin(arm_clearance_rad), 0.0], dtype=np.float32)
        cur_ua_dir = p_la - p_ua
        cur_ua_dir[2] = 0.0
        ua_diff_deg = math.degrees(math.acos(np.clip(float(np.dot(cur_ua_dir / (np.linalg.norm(cur_ua_dir) + 1e-8), des_arm_dir)), -1.0, 1.0)))
        if ua_diff_deg > 3.5 or arm_clearance_rad > 0.01:
            q_fix = quat_from_to(cur_ua_dir, des_arm_dir)
            rest_world_quats[ua_key] = quat_mul(q_fix, rest_world_quats[ua_key])
            calibration_notes.append(f"{ua_key} aligned ({ua_diff_deg:.1f}deg, clearance={math.degrees(arm_clearance_rad):.1f}deg)")

        cur_la_dir = p_hd - p_la
        cur_la_dir[2] = 0.0
        la_diff_deg = math.degrees(math.acos(np.clip(float(np.dot(cur_la_dir / (np.linalg.norm(cur_la_dir) + 1e-8), des_arm_dir)), -1.0, 1.0)))
        q_fix_la = None
        if la_diff_deg > 3.5 or arm_clearance_rad > 0.01:
            q_fix_la = quat_from_to(cur_la_dir, des_arm_dir)
            rest_world_quats[la_key] = quat_mul(q_fix_la, rest_world_quats[la_key])

        # Align hand (and any mapped fingers) into T-Pose too so wrists never stay bent at A-Pose angle!
        # Prefer actual hand->middle/index finger vector when available; otherwise inherit forearm calibration.
        q_fix_hd = q_fix_la
        for f_probe in (f"{side_name}Middle1", f"{side_name}Index1", f"{side_name}Ring1"):
            if f_probe in canonical_to_node:
                p_fg, _, _ = get_world(canonical_to_node[f_probe])
                cur_hd_dir = p_fg - p_hd
                cur_hd_dir[2] = 0.0
                if np.linalg.norm(cur_hd_dir) > 1e-3:
                    hd_diff_deg = math.degrees(math.acos(np.clip(float(np.dot(cur_hd_dir / (np.linalg.norm(cur_hd_dir) + 1e-8), des_arm_dir)), -1.0, 1.0)))
                    if hd_diff_deg > 3.5 or arm_clearance_rad > 0.01:
                        q_fix_hd = quat_from_to(cur_hd_dir, des_arm_dir)
                break
        if q_fix_hd is not None:
            rest_world_quats[hd_key] = quat_mul(q_fix_hd, rest_world_quats[hd_key])
            for fn in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
                for seg in ("1", "2", "3", "4"):
                    fk = f"{side_name}{fn}{seg}"
                    if fk in rest_world_quats:
                        rest_world_quats[fk] = quat_mul(q_fix_hd, rest_world_quats[fk])

    if calibration_notes:
        print(f"[normalize-character] Auto T-Pose calibration ({len(calibration_notes)}): " + ", ".join(calibration_notes))

    # Convert numpy quats to rounded JSON lists
    rest_world_quats_json = {}
    for canon, rwq in rest_world_quats.items():
        rwq = rwq / (np.linalg.norm(rwq) + 1e-8)
        rest_world_quats_json[canon] = [round(float(x), 6) for x in rwq]
    rest_world_quats = rest_world_quats_json

    # 3c. Precompute intermediate-parent rest rotations (e.g. Rigify palm.01.L, VRChat Hand 2.L, twist bones)
    #     so HumanoidRig cancels any unmapped nodes sitting between a canonical bone and its canonical parent!
    intermediate_parent_quats: dict[str, list[float]] = {}
    if NN_MANIFEST_PATH.is_file():
        nn_data_p = json.loads(NN_MANIFEST_PATH.read_text(encoding="utf-8"))
        src_names_p = nn_data_p.get("jointNames", [])
        src_parents_p = nn_data_p.get("sourceRig", {}).get("parentIndices", [])
        canon_parent_map = {}
        for ji, nm in enumerate(src_names_p):
            p_idx = src_parents_p[ji] if ji < len(src_parents_p) else -1
            canon_parent_map[nm] = src_names_p[p_idx] if p_idx >= 0 else None

        for canon, nid in canonical_to_node.items():
            # Walk up actual glTF parents until we hit the nearest mapped canonical ancestor
            actual_p = parents.get(nid)
            if actual_p is None:
                continue
            # Find the canonical parent that HumanoidRig will use (nearest mapped ancestor in sourceRig chain)
            cp_name = canon_parent_map.get(canon)
            while cp_name is not None and cp_name not in canonical_to_node:
                cp_name = canon_parent_map.get(cp_name)
            if cp_name is None:
                continue
            cp_nid = canonical_to_node[cp_name]
            if actual_p != cp_nid:
                # Q_inter = inv(Q_raw_world[cp_nid]) * Q_raw_world[actual_p]
                _, q_ap, _ = get_world(actual_p)
                q_cp = raw_rest_world_quats[cp_name]
                q_cp_inv = np.array([-q_cp[0], -q_cp[1], -q_cp[2], q_cp[3]], dtype=np.float32)
                q_inter = quat_mul(q_cp_inv, q_ap)
                q_inter /= np.linalg.norm(q_inter) + 1e-8
                if abs(float(q_inter[3])) < 0.99995:
                    intermediate_parent_quats[canon] = [round(float(x), 6) for x in q_inter]
        if intermediate_parent_quats:
            print(f"[normalize-character] Precomputed {len(intermediate_parent_quats)} intermediate-parent offset(s) (e.g. palm/metacarpal/twist)")

    hips_parent = parents.get(canonical_to_node["hips"])
    if hips_parent is not None:
        hp_pos, hp_rot, hp_scl = get_world(hips_parent)
    else:
        hp_pos = np.zeros(3, dtype=np.float32)
        hp_rot = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        hp_scl = np.ones(3, dtype=np.float32)

    # Check if this character's T-Pose matches the neural reference rig (fastPath = zero retargeting overhead!)
    fast_path = False
    if NN_MANIFEST_PATH.is_file():
        nn_data = json.loads(NN_MANIFEST_PATH.read_text(encoding="utf-8"))
        src_rig = nn_data.get("sourceRig")
        if src_rig and "restWorldQuats" in src_rig:
            src_names = nn_data["jointNames"]
            src_rwq = src_rig["restWorldQuats"]
            max_ang_deg = 0.0
            for ji, nm in enumerate(src_names):
                if nm not in rest_world_quats:
                    continue
                if nm not in required:
                    continue
                q_src = np.array(src_rwq[ji * 4 : ji * 4 + 4], dtype=np.float32)
                q_tgt = np.array(rest_world_quats[nm], dtype=np.float32)
                dot = min(1.0, abs(float(np.dot(q_src, q_tgt))))
                ang_deg = math.degrees(2.0 * math.acos(dot))
                if ang_deg > max_ang_deg:
                    max_ang_deg = ang_deg
            fast_path = max_ang_deg < 4.5 and len(calibration_notes) == 0
            print(f"[normalize-character] Max T-Pose rest angle diff vs neural rig: {max_ang_deg:.1f} deg -> fastPath={fast_path}")

    # 4. Strip animations & repack BIN chunk
    new_bin = strip_animations_and_repack(gltf, bin_buf)

    # 5. Embed precomputed metadata in standard glTF 2.0 root extras
    extras = gltf.get("extras", {})
    if not isinstance(extras, dict):
        extras = {}
    extras["galfusRig"] = {
        "version": 1,
        "profile": profile,
        "mappedCount": len(canonical_to_node),
        "fastPath": fast_path,
        "proportions": {
            "hipHeight": round(hip_height, 4),
            "legLength": round(leg_len, 4),
            "armLength": round(arm_len, 4),
            "ankleHeight": round(ankle_height, 4),
            "totalHeight": round(total_height, 4),
            "headHeight": round(float(head_pos[1]), 4),
        },
        "hipsParentWorldPos": [round(float(x), 6) for x in hp_pos],
        "hipsParentWorldRot": [round(float(x), 6) for x in hp_rot],
        "hipsParentWorldScale": [round(float(x), 6) for x in hp_scl],
        "restWorldQuats": rest_world_quats,
        "intermediateParentQuats": intermediate_parent_quats,
    }
    gltf["extras"] = extras

    save_glb(args.output, gltf, new_bin)
    out_size = args.output.stat().st_size
    print(
        f"[normalize-character] Done! {args.input.name} -> {args.output} "
        f"| profile={profile} | bones={len(canonical_to_node)}/{len(joint_indices)} "
        f"| hip={hip_height:.2f}m leg={leg_len:.2f}m arm={arm_len:.2f}m "
        f"| size: {in_size / 1024:.1f} KB -> {out_size / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
