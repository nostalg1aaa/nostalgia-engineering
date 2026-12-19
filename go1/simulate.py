"""Branch a frozen Go1 policy from identical integration states."""

import argparse
import csv
import xml.etree.ElementTree as et
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import onnxruntime as ort
from assets import load

STATE = mj.mjtState.mjSTATE_INTEGRATION
ONLINE = [
    ("nominal", 0.30, 0.0, 0),
    ("slow", 0.15, 0.0, 20),
    ("lateral", 0.30, None, 20),
    ("both", 0.15, None, 20),
]
LIBRARY = [
    ("library", vx, vy, ticks)
    for vx, vy, ticks in product(
        [0.0, 0.15, 0.30], [-0.2, -0.1, 0.0, 0.1, 0.2], [8, 16]
    )
]
HEADER = [
    "split",
    "cycle",
    "force",
    "method",
    "vx_set",
    "vy_set",
    "hold_ticks",
    "trigger",
    "active_ticks",
    "peak_vy_cmd",
    "min_z",
    "min_up_z",
    "dx",
    "dy",
    "proxy_fail",
    "success",
]


def plant():
    robot = et.fromstring(load("robot.xml"))
    for parent in robot.iter():
        for node in list(parent):
            if node.tag == "mesh":
                parent.remove(node)
            elif node.tag == "geom" and "mesh" in node.attrib:
                if node.get("class") != "visual":
                    raise ValueError("Cannot remove a collision mesh")
                parent.remove(node)
    m = mj.MjModel.from_xml_string(
        load("scene.xml").decode(),
        {"go1_mjx_feetonly.xml": et.tostring(robot, encoding="utf-8")},
    )
    if (m.nq, m.nv, m.nu) != (19, 18, 12):
        raise ValueError("Unexpected model dimensions")
    m.opt.timestep = 0.004
    m.dof_damping[6:] = 0.5
    m.actuator_gainprm[:, 0] = 35
    m.actuator_biasprm[:, 1] = -35
    return m


class Simulation:
    def __init__(self):
        self.m = plant()
        self.home = self.m.key("home").qpos[7:].copy()
        self.trunk = self.m.body("trunk").id
        options = ort.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        self.policy = ort.InferenceSession(
            load("spidr.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def observation(self, d, previous):
        gravity = d.site("imu").xmat.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
        return np.r_[
            d.sensor("local_linvel").data,
            d.sensor("gyro").data,
            gravity,
            d.qpos[7:] - self.home,
            d.qvel[6:],
            previous,
            0.30,
            0.0,
            0.0,
        ].astype("float32")[None, :]

    def advance(self, d, x, previous, force):
        d.xfrc_applied[self.trunk, :] = [0, force, 0, 0, 0, 0]
        action = self.policy.run(None, {"obs": x})[0].ravel()
        d.ctrl[:] = self.home + 0.5 * action
        mj.mj_step(self.m, d, nstep=5)
        mj.mj_forward(self.m, d)
        # Preserve the archive's timing: construct obs before replacing cached action.
        return self.observation(d, previous), action

    def snapshots(self):
        d = mj.MjData(self.m)
        mj.mj_resetDataKeyframe(self.m, d, self.m.key("home").id)
        mj.mj_forward(self.m, d)
        previous = np.zeros(12)
        x = self.observation(d, previous)
        for tick in range(123):
            if tick >= 85 and tick % 5 in (0, 2):
                state = np.empty(mj.mj_stateSize(self.m, STATE))
                mj.mj_getState(self.m, d, state, STATE)
                split = "prior" if tick % 5 == 0 else "heldout"
                yield split, tick, (state, x.copy(), previous.copy())
            x, previous = self.advance(d, x, previous, 0.0)

    def rollout(self, snapshot, force, mode):
        state, x, previous = snapshot
        x = x.copy()
        d = mj.MjData(self.m)
        mj.mj_setState(self.m, d, state, STATE)
        mj.mj_forward(self.m, d)
        origin = d.qpos[:2].copy()
        _, vx, vy, duration = mode
        trigger = -1
        active = 0
        min_z = min_up = float("inf")
        peak = 0.0
        for tick in range(100):
            up = float(d.sensor("upvector").data[2])
            speed = float(d.sensor("local_linvel").data[1])
            if trigger < 0 and (abs(speed) >= 0.22 or up <= 0.96):
                trigger = tick
            if trigger >= 0 and tick < trigger + duration:
                lateral = np.clip(-0.8 * speed, -0.2, 0.2) if vy is None else vy
                x[0, -3:] = [vx, lateral, 0.0]
                peak = max(peak, abs(lateral))
                active += 1
            x, previous = self.advance(d, x, previous, force if tick < 10 else 0.0)
            min_z = min(min_z, float(d.qpos[2]))
            min_up = min(min_up, float(d.sensor("upvector").data[2]))
        dx, dy = d.qpos[:2] - origin
        failed = int(min_z <= 0.14 or min_up <= 0.50)
        success = int(not failed and dx >= 0.30)
        result = (trigger, active, peak, min_z, min_up, dx, dy, failed, success)
        if not np.isfinite(result).all():
            raise ArithmeticError("Non-finite simulation output")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New CSV path")
    args = parser.parse_args()
    sim = Simulation()
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)
        for split, cycle, snapshot in sim.snapshots():
            for force in (0, -150, 150):
                for mode in ONLINE + LIBRARY:
                    writer.writerow(
                        [
                            split,
                            cycle,
                            force,
                            *mode,
                            *sim.rollout(snapshot, force, mode),
                        ]
                    )
            print(split, cycle, flush=True)
