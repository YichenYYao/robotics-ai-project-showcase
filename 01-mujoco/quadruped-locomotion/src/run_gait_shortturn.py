#!/usr/bin/env python3
"""Isolated short-turn pulse experiment for the Menagerie Unitree Go2."""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import mujoco
import numpy as np

JOINTS = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
          for joint in ("hip", "thigh", "calf")]
LEGS = ("FL", "FR", "RL", "RR")
DIAGONAL_PHASE = {"FL": 0.0, "RR": 0.0, "FR": math.pi, "RL": math.pi}

def yaw_from_wxyz(q):
    w, x, y, z = q
    return math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))

def roll_from_wxyz(q):
    w, x, y, z = q
    return math.atan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y))

def run(run_dir: Path, duration: float, sample_hz: float, seed: int, turn_polarity: float, turn_start_s: float, turn_duration_s: float):
    rng = np.random.default_rng(seed)
    _ = rng  # Fixed seed recorded so optional repeatable perturbations can be added.
    root = Path(__file__).resolve().parents[1]
    model_path = root / "assets/mujoco_menagerie/unitree_go2/scene.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    if model.nkey < 1:
        raise RuntimeError("Expected Menagerie Go2 home keyframe")
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS]
    if min(joint_ids) < 0:
        raise RuntimeError(f"Missing expected Go2 joints: {joint_ids}")
    qadr = np.array([model.jnt_qposadr[j] for j in joint_ids])
    dadr = np.array([model.jnt_dofadr[j] for j in joint_ids])
    actuator_ids = []
    for j in joint_ids:
        matches = np.where(model.actuator_trnid[:, 0] == j)[0]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one actuator for joint {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j))}")
        actuator_ids.append(int(matches[0]))
    actuator_ids = np.asarray(actuator_ids)
    ranges = model.actuator_ctrlrange[actuator_ids]
    target_stand = np.array([0, .9, -1.8] * 4, dtype=float)
    periods = {"walk": .72, "turn": .82}
    stride = {"hip": .07, "thigh": .28, "calf": .40}
    kp = np.tile([42., 48., 48.], 4)
    kd = np.tile([2.2, 2.5, 2.5], 4)
    dt = model.opt.timestep
    frames = max(1, round(1 / (sample_hz * dt)))
    nsteps = round(duration / dt)
    out = run_dir / "trajectory.csv"
    header = ["time_s", "phase", "base_x_m", "base_y_m", "base_z_m",
              "quat_w", "quat_x", "quat_y", "quat_z", "yaw_rad",
              "base_vx_m_s", "base_vy_m_s", "base_vz_m_s", "contact_count"]
    for group, suffix in (("q", "rad"), ("dq", "rad_s"), ("tau", "Nm")):
        header.extend([f"{name}_{suffix}" for name in JOINTS])
    header += ["target_speed_m_s", "target_yaw_rate_rad_s"]
    min_z, max_z, min_roll, max_roll = float("inf"), -float("inf"), float("inf"), -float("inf")
    foot_geom = {mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in LEGS}
    forward_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    initial_x = float(data.qpos[0])
    phase_t = 0.0
    with out.open("x", newline="") as f:
        writer = csv.writer(f); writer.writerow(header)
        for step in range(nsteps):
            t = data.time
            if t < 1.2:
                phase, speed, yawrate = "stand", 0., 0.
                target = target_stand.copy()
                phase_t = t
            elif t < turn_start_s:
                phase, speed, yawrate = "trot_forward", .55, 0.
                target = target_stand.copy(); phase_t = t - 1.2
            elif t < turn_start_s + turn_duration_s:
                phase, speed, yawrate = "trot_turn_left", .38, .38
                target = target_stand.copy(); phase_t = t - turn_start_s
            else:
                phase, speed, yawrate = "trot_forward", .50, 0.
                target = target_stand.copy(); phase_t = t - (turn_start_s + turn_duration_s)
            if phase != "stand":
                period = periods["turn"] if yawrate else periods["walk"]
                for li, leg in enumerate(LEGS):
                    ph = 2 * math.pi * phase_t / period + DIAGONAL_PHASE[leg]
                    s = math.sin(ph)
                    offset = 0.08 if leg in ("FL", "RL") else -0.08
                    if yawrate:
                        offset *= turn_polarity
                    target[3*li] += offset * (1.0 if yawrate else .35)
                    target[3*li+1] += stride["thigh"] * math.cos(ph)
                    target[3*li+2] += stride["calf"] * math.cos(ph + .35)
                    # Briefly tuck each foot during swing; alternate diagonal pairs.
                    if s > 0:
                        target[3*li+1] -= .06 * s
                        target[3*li+2] += .10 * s
            error = target - data.qpos[qadr]
            tau = kp * error - kd * data.qvel[dadr] + data.qfrc_bias[dadr]
            data.ctrl[actuator_ids] = np.clip(tau, ranges[:, 0], ranges[:, 1])
            mujoco.mj_step(model, data)
            pos = data.xpos[forward_id].copy()
            quat = data.qpos[3:7].copy()
            min_z, max_z = min(min_z, float(pos[2])), max(max_z, float(pos[2]))
            roll = roll_from_wxyz(quat)
            min_roll, max_roll = min(min_roll, roll), max(max_roll, roll)
            if step % frames == 0 or step == nsteps - 1:
                contacts = sum(1 for c in data.contact if c.geom1 in foot_geom or c.geom2 in foot_geom)
                writer.writerow([f"{data.time:.6f}", phase, *[f"{v:.8f}" for v in pos],
                    *[f"{v:.8f}" for v in quat], f"{yaw_from_wxyz(quat):.8f}",
                    *[f"{v:.8f}" for v in data.qvel[:3]], contacts,
                    *[f"{v:.8f}" for v in data.qpos[qadr]],
                    *[f"{v:.8f}" for v in data.qvel[dadr]],
                    *[f"{v:.8f}" for v in data.ctrl[actuator_ids]], f"{speed:.4f}", f"{yawrate:.4f}"])
    final_x = float(data.qpos[0])
    # Root yaw is the fourth freejoint qpos after the scalar-first quaternion.
    final_yaw = yaw_from_wxyz(data.qpos[3:7])
    metrics = {
        "model": "Unitree Go2 Menagerie MJCF", "source_commit": "526cc497b73413ecd990200b926be9357c6e6b26",
        "simulation": {"duration_s": duration, "physics_dt_s": dt, "sample_hz": sample_hz, "samples": math.ceil(nsteps/frames), "seed": seed},
        "controller": {"type": "joint-space PD with MuJoCo bias-force compensation and diagonal trot targets", "turn_polarity": turn_polarity, "turn_start_s": turn_start_s, "turn_duration_s": turn_duration_s, "kp_Nm_rad": [42,48,48], "kd_Nm_s_rad": [2.2,2.5,2.5], "target_stand_rad": target_stand.tolist(), "trot_period_s": periods, "stride_amplitudes_rad": stride},
        "joint_names_order": JOINTS, "length_unit": "m", "angle_unit": "rad", "time_unit": "s", "quaternion_order": "WXYZ", "coordinate_frame": "MuJoCo world: +X forward, +Y left, +Z up",
        "results": {"root_x_displacement_m": final_x-initial_x, "root_y_displacement_m": float(data.qpos[1]), "root_z_final_m": float(data.qpos[2]), "root_z_range_m": [min_z,max_z], "roll_range_rad": [min_roll,max_roll], "final_yaw_rad": final_yaw},
        "trajectory_csv": "trajectory.csv", "actual_simulation": True, "execution_device": "CPU (MuJoCo native physics)", "model_license": "BSD-3-Clause; see assets/mujoco_menagerie/unitree_go2/LICENSE"
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))

def main():
    p=argparse.ArgumentParser(); p.add_argument('--run-dir',type=Path,required=True); p.add_argument('--duration',type=float,default=12.0); p.add_argument('--sample-hz',type=float,default=50.); p.add_argument('--seed',type=int,default=7); p.add_argument('--turn-polarity',type=float,default=-3.0,help='Signed scale on hip offsets during the commanded turn.'); p.add_argument('--turn-start-s',type=float,default=5.04); p.add_argument('--turn-duration-s',type=float,default=0.4); a=p.parse_args(); a.run_dir.mkdir(parents=True,exist_ok=False); run(a.run_dir,a.duration,a.sample_hz,a.seed,a.turn_polarity,a.turn_start_s,a.turn_duration_s)
if __name__=='__main__': main()
