#!/usr/bin/env python3
"""
Train a Phase-Aligned 360-Degree Neural Locomotion Network (PFNN / AI4Animation-inspired)
from src/assets/neural/motion-db.json + motion-db.bin using pure NumPy + Adam.

Key improvements:
  1. Canonical Phase Alignment: every locomotion clip is phase-shifted so phi=0 occurs
     at the exact same anatomical stride event (Left Foot max forward/lateral lead).
     This eliminates crazy leg kicks when transitioning Walk <-> Slow Run <-> Fast Run.
  2. Full 2D Velocity Disk Augmentation (Speed + 360-deg Diagonals):
     Synthesizes slerp-blended training samples between:
       - Idle <-> Walk <-> Slow Run <-> Fast Run
       - Forward/Backward <-> Left/Right Strafe (all 4 diagonal quadrants!)
     So in Locked/Strafe mode at ANY angle (e.g. Beacon Chase at 37 deg), the network
     interpolates smoothly instead of extrapolating out-of-distribution.
"""

import json
import math
import time
from pathlib import Path

import numpy as np

DB_JSON = Path("src/assets/neural/motion-db.json")
DB_BIN = Path("src/assets/neural/motion-db.bin")
OUT_JSON = Path("src/assets/neural/motion-nn.json")
OUT_BIN = Path("src/assets/neural/motion-nn.bin")

SEED = 42
PHASE_SAMPLES = 36  # Uniform phase grid [0, 2pi) for phase-aligned slerp synthesis


def elu(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, x, np.exp(np.clip(x, -20.0, 0.0)) - 1.0)


def elu_grad(x: np.ndarray) -> np.ndarray:
    return np.where(x > 0.0, 1.0, np.exp(np.clip(x, -20.0, 0.0)))


def nlerp_quats(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Hemisphere-consistent normalized linear interpolation for [numJoints, 4] quaternions."""
    dots = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1_adj = np.where(dots < 0.0, -q1, q1)
    q = (1.0 - t) * q0 + t * q1_adj
    norms = np.linalg.norm(q, axis=-1, keepdims=True) + 1e-8
    return (q / norms).astype(np.float32)


class MLP:
    def __init__(self, dims: list[int], rng: np.random.Generator):
        self.dims = dims
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        self.m_w: list[np.ndarray] = []
        self.v_w: list[np.ndarray] = []
        self.m_b: list[np.ndarray] = []
        self.v_b: list[np.ndarray] = []
        self.step_count = 0

        for i in range(len(dims) - 1):
            fan_in, fan_out = dims[i], dims[i + 1]
            scale = np.sqrt(2.0 / fan_in) if i < len(dims) - 2 else np.sqrt(1.0 / fan_in)
            w = (rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float32)
            b = np.zeros((fan_out,), dtype=np.float32)
            self.weights.append(w)
            self.biases.append(b)
            self.m_w.append(np.zeros_like(w))
            self.v_w.append(np.zeros_like(w))
            self.m_b.append(np.zeros_like(b))
            self.v_b.append(np.zeros_like(b))

    def forward(self, x: np.ndarray, cache=False):
        acts = [x]
        pre_acts = []
        h = x
        last = len(self.weights) - 1
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ w + b
            pre_acts.append(z)
            h = elu(z) if i < last else z
            acts.append(h)
        if cache:
            return h, acts, pre_acts
        return h

    def train_step(self, x: np.ndarray, y: np.ndarray, lr: float, weight_decay: float = 1e-5) -> float:
        pred, acts, pre_acts = self.forward(x, cache=True)
        n = x.shape[0]
        diff = pred - y
        loss = float(np.mean(diff * diff))

        grad = (2.0 / (n * y.shape[1])) * diff
        self.step_count += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1 ** self.step_count
        bc2 = 1.0 - beta2 ** self.step_count

        last = len(self.weights) - 1
        for i in range(last, -1, -1):
            if i < last:
                grad = grad * elu_grad(pre_acts[i])
            gw = acts[i].T @ grad + weight_decay * self.weights[i]
            gb = grad.sum(axis=0)
            if i > 0:
                grad = grad @ self.weights[i].T

            self.m_w[i] = beta1 * self.m_w[i] + (1.0 - beta1) * gw
            self.v_w[i] = beta2 * self.v_w[i] + (1.0 - beta2) * (gw * gw)
            self.weights[i] -= lr * (self.m_w[i] / bc1) / (np.sqrt(self.v_w[i] / bc2) + eps)

            self.m_b[i] = beta1 * self.m_b[i] + (1.0 - beta1) * gb
            self.v_b[i] = beta2 * self.v_b[i] + (1.0 - beta2) * (gb * gb)
            self.biases[i] -= lr * (self.m_b[i] / bc1) / (np.sqrt(self.v_b[i] / bc2) + eps)

        return loss


def load_db():
    meta = json.loads(DB_JSON.read_text(encoding="utf-8"))
    raw = DB_BIN.read_bytes()

    def read_sec(key: str, shape):
        info = meta["layout"][key]
        arr = np.frombuffer(raw, dtype="<f4", count=info["length"], offset=info["byteOffset"])
        return arr.reshape(shape).copy()

    nf = meta["numFrames"]
    nj = meta["numJoints"]
    fdim = meta["featureDim"]
    return (
        meta,
        read_sec("features", (nf, fdim)),
        read_sec("hipsPos", (nf, 3)),
        read_sec("jointQuats", (nf, nj, 4)),
        read_sec("rootVel", (nf, 3)),
        read_sec("footContacts", (nf, 2)),
    )


def sample_clip_at_phase(clip_data, phase_01: float):
    """Sample a phase-aligned clip at normalized phase u in [0, 1)."""
    fc = clip_data["frameCount"]
    f_pos = (phase_01 % 1.0) * fc
    i0 = int(math.floor(f_pos)) % fc
    i1 = (i0 + 1) % fc
    alpha = f_pos - math.floor(f_pos)

    hips = (1.0 - alpha) * clip_data["hips"][i0] + alpha * clip_data["hips"][i1]
    quats = nlerp_quats(clip_data["quats"][i0], clip_data["quats"][i1], alpha)
    contacts = (1.0 - alpha) * clip_data["contacts"][i0] + alpha * clip_data["contacts"][i1]
    return hips.astype(np.float32), quats, contacts.astype(np.float32)


def make_input(phi: float, vx: float, vz: float) -> np.ndarray:
    return np.array([
        math.sin(phi), math.cos(phi),
        vx, vz,
        vx * 0.2, vz * 0.2,
        vx * 0.4, vz * 0.4,
        vx * 0.6, vz * 0.6,
    ], dtype=np.float32)


def main():
    rng = np.random.default_rng(SEED)
    meta, features, hips_pos, joint_quats, root_vel, foot_contacts = load_db()

    fps = float(meta["fps"])
    nj = int(meta["numJoints"])

    # 1. Extract and CANONICALLY PHASE-ALIGN every clip!
    #    For every locomotion clip, roll frames so frame 0 (phi=0) is when LeftFoot leads RightFoot
    #    most along the travel axis (or LeftFoot Z - RightFoot Z peak for forward/back/idle).
    aligned_clips = {}
    for clip in meta["clips"]:
        name = clip["name"]
        sf = int(clip["startFrame"])
        fc = int(clip["frameCount"])
        vx = float(root_vel[sf, 0])
        vz = float(root_vel[sf, 1])
        is_idle = name == "Standing Idle"
        omega = 0.0 if is_idle else (2.0 * math.pi * fps / max(1, fc))

        c_hips = hips_pos[sf : sf + fc].copy()
        c_quats = joint_quats[sf : sf + fc].copy()
        c_contacts = foot_contacts[sf : sf + fc].copy()
        c_feats = features[sf : sf + fc]

        shift = 0
        if not is_idle:
            # Left foot pos = c_feats[:, 0:3], Right foot pos = c_feats[:, 3:6]
            lf = c_feats[:, 0:3]
            rf = c_feats[:, 3:6]
            if abs(vz) >= abs(vx):
                # Forward / Backward: align phi=0 to peak (LeftFoot.Z - RightFoot.Z)
                score = lf[:, 2] - rf[:, 2]
            else:
                # Lateral Strafe: align phi=0 to peak (LeftFoot.X - RightFoot.X)
                score = lf[:, 0] - rf[:, 0]
            shift = int(np.argmax(score))
            c_hips = np.roll(c_hips, -shift, axis=0)
            c_quats = np.roll(c_quats, -shift, axis=0)
            c_contacts = np.roll(c_contacts, -shift, axis=0)

        aligned_clips[name] = {
            "name": name,
            "frameCount": fc,
            "vx": vx,
            "vz": vz,
            "omega": omega,
            "hips": c_hips,
            "quats": c_quats,
            "contacts": c_contacts,
        }
        print(f"  [Align] {name:18s}: fc={fc:3d} shift={shift:2d} v=({vx:+.2f}, {vz:+.2f}) omega={omega:.2f}")

    # 2. Build dense, phase-aligned training samples across the ENTIRE 2D velocity disk!
    x_list = []
    y_list = []

    def add_clip_samples(clip_name: str, weight_repeats: int = 2):
        cd = aligned_clips[clip_name]
        for _ in range(weight_repeats):
            for k in range(PHASE_SAMPLES):
                u = k / PHASE_SAMPLES
                phi = 2.0 * math.pi * u
                h, q, c = sample_clip_at_phase(cd, u)
                x_list.append(make_input(phi, cd["vx"], cd["vz"]))
                y_list.append(np.concatenate([h, q.ravel(), c, np.array([cd["omega"]], dtype=np.float32)]))

    def add_blend_samples(name_a: str, name_b: str, alphas: list[float]):
        ca = aligned_clips[name_a]
        cb = aligned_clips[name_b]
        for a in alphas:
            vx = (1.0 - a) * ca["vx"] + a * cb["vx"]
            vz = (1.0 - a) * ca["vz"] + a * cb["vz"]
            # If blending with Idle, keep locomotion omega scaled smoothly
            if ca["omega"] == 0.0:
                omega = cb["omega"] * max(0.45, a)
            elif cb["omega"] == 0.0:
                omega = ca["omega"] * max(0.45, 1.0 - a)
            else:
                omega = (1.0 - a) * ca["omega"] + a * cb["omega"]
            for k in range(PHASE_SAMPLES):
                u = k / PHASE_SAMPLES
                phi = 2.0 * math.pi * u
                ha, qa, cna = sample_clip_at_phase(ca, u)
                hb, qb, cnb = sample_clip_at_phase(cb, u)
                h = (1.0 - a) * ha + a * hb
                q = nlerp_quats(qa, qb, a)
                c = (1.0 - a) * cna + a * cnb
                x_list.append(make_input(phi, vx, vz))
                y_list.append(np.concatenate([h, q.ravel(), c, np.array([omega], dtype=np.float32)]))

    # 2a. All 10 pure cardinal clips (weight_repeats=2 so pure gaits stay razor-sharp)
    for cname in aligned_clips:
        add_clip_samples(cname, weight_repeats=2)

    # 2b. Smooth speed transitions along every axis (fixes Walk <-> Slow Run <-> Fast Run!)
    add_blend_samples("Standing Idle", "Walking", [0.35, 0.7])
    add_blend_samples("Walking", "Slow Run", [0.33, 0.67])
    add_blend_samples("Slow Run", "Fast Run", [0.5])
    add_blend_samples("Standing Idle", "Walking Backwards", [0.5])
    add_blend_samples("Walking Backwards", "Running Backward", [0.5])
    add_blend_samples("Standing Idle", "Left Strafe Walk", [0.5])
    add_blend_samples("Left Strafe Walk", "Left Strafe", [0.5])
    add_blend_samples("Standing Idle", "Right Strafe Walk", [0.5])
    add_blend_samples("Right Strafe Walk", "Right Strafe", [0.5])

    # 2c. Full 360-degree diagonal coverage (fixes Locked/Strafe mode at ANY angle & speed!)
    add_blend_samples("Walking", "Left Strafe Walk", [0.35, 0.65])
    add_blend_samples("Walking", "Right Strafe Walk", [0.35, 0.65])
    add_blend_samples("Slow Run", "Left Strafe", [0.35, 0.65])
    add_blend_samples("Slow Run", "Right Strafe", [0.35, 0.65])
    add_blend_samples("Fast Run", "Left Strafe", [0.35, 0.65])
    add_blend_samples("Fast Run", "Right Strafe", [0.35, 0.65])
    add_blend_samples("Walking Backwards", "Left Strafe Walk", [0.35, 0.65])
    add_blend_samples("Walking Backwards", "Right Strafe Walk", [0.35, 0.65])
    add_blend_samples("Running Backward", "Left Strafe", [0.35, 0.65])
    add_blend_samples("Running Backward", "Right Strafe", [0.35, 0.65])

    x_raw = np.asarray(x_list, dtype=np.float32)
    y_raw = np.asarray(y_list, dtype=np.float32)

    in_mean = x_raw.mean(axis=0).astype(np.float32)
    in_std = np.maximum(x_raw.std(axis=0), 0.1).astype(np.float32)
    in_mean[0] = 0.0
    in_mean[1] = 0.0
    in_std[0] = 1.0
    in_std[1] = 1.0

    out_mean = y_raw.mean(axis=0).astype(np.float32)
    out_std = np.maximum(y_raw.std(axis=0), 0.05).astype(np.float32)

    x_norm = ((x_raw - in_mean) / in_std).astype(np.float32)
    y_norm = ((y_raw - out_mean) / out_std).astype(np.float32)

    in_dim = x_norm.shape[1]
    out_dim = y_norm.shape[1]
    print(f"\n[train-motion-nn] Training 360-deg PhaseNet ({in_dim} -> 256 -> 256 -> {out_dim}) on {len(x_norm)} samples...")

    mlp = MLP([in_dim, 256, 256, out_dim], rng)
    t0 = time.perf_counter()
    epochs = 160
    batch_size = 128
    lr_start, lr_end = 4e-3, 1.5e-4
    n = x_norm.shape[0]

    for ep in range(1, epochs + 1):
        perm = rng.permutation(n)
        lr = lr_start + (lr_end - lr_start) * ((ep - 1) / max(1, epochs - 1))
        ep_loss = 0.0
        batches = 0
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            ep_loss += mlp.train_step(x_norm[idx], y_norm[idx], lr)
            batches += 1
        if ep == 1 or ep == epochs or ep % 40 == 0:
            print(f"  [PhaseNet] epoch {ep:3d}/{epochs} | loss={ep_loss / max(1, batches):.6f}")

    elapsed = time.perf_counter() - t0
    full_mse = float(np.mean((mlp.forward(x_norm) - y_norm) ** 2))
    print(f"  [PhaseNet] done in {elapsed:.2f}s | full-set MSE={full_mse:.6f}")

    bin_chunks = []
    byte_offset = 0
    layers = []
    for w, b in zip(mlp.weights, mlp.biases):
        wt = np.ascontiguousarray(w.T, dtype="<f4")
        bf = np.ascontiguousarray(b, dtype="<f4")
        w_bytes = wt.tobytes()
        b_bytes = bf.tobytes()
        layers.append({
            "inDim": int(w.shape[0]),
            "outDim": int(w.shape[1]),
            "wOffset": byte_offset,
            "wLength": int(wt.size),
            "bOffset": byte_offset + len(w_bytes),
            "bLength": int(bf.size),
        })
        bin_chunks.append(w_bytes)
        bin_chunks.append(b_bytes)
        byte_offset += len(w_bytes) + len(b_bytes)

    manifest = {
        "version": 2,
        "architecture": "phase-conditioned-mlp",
        "fps": fps,
        "numJoints": nj,
        "inputDim": int(in_dim),
        "outputDim": int(out_dim),
        "hipsJointIndex": meta["hipsJointIndex"],
        "leftFootJointIndex": meta["leftFootJointIndex"],
        "rightFootJointIndex": meta["rightFootJointIndex"],
        "jointNames": meta["jointNames"],
        "inputMean": [float(v) for v in in_mean],
        "inputStd": [float(v) for v in in_std],
        "outputMean": [float(v) for v in out_mean],
        "outputStd": [float(v) for v in out_std],
        "layers": layers,
    }

    OUT_BIN.write_bytes(b"".join(bin_chunks))
    OUT_JSON.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[train-motion-nn] Saved 360-deg PhaseNet -> {OUT_BIN} ({byte_offset / 1024:.1f} KB) + {OUT_JSON}")


if __name__ == "__main__":
    main()
