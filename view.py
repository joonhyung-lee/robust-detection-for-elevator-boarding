# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["mjlab==1.6.0", "torch==2.9.*", "mjviser==0.0.14", "viser==1.1.1", "mujoco==3.11.*", "numpy", "scipy"]
# ///
"""Replay the recorded trips in mjlab's Viser scene. Run sim.py to record them again."""
import json
import time

import mujoco as mj
import numpy as np
import viser
from mjlab.viewer.viser.scene import MjlabViserScene

import sim

# Viser merges fixed bodies, so parts that switch on and off become mocap bodies and move out of sight when off.
SWITCHED = [n for n in map(lambda b: sim.model.body(b).name, range(sim.model.nbody)) if n in ("cut", "mirror", "hall") or n.startswith(("floor_", "lit_", "sign_"))]
model = sim.assemble(mocap=SWITCHED)
data = mj.MjData(model)
runs = json.loads((sim.HERE / "demo/scene.json").read_text())["runs"]
server = viser.ViserServer(host="127.0.0.1", port=8080)
scene = MjlabViserScene(server, model, 1)
scene.camera_tracking_enabled = False
server.initial_camera.position, server.initial_camera.look_at = (-5.0, -3.6, 2.9), (.2, -.5, .9)

goal = server.gui.add_dropdown("Go to floor", list(runs), initial_value="4")
play = server.gui.add_checkbox("Play", True)
clock = server.gui.add_slider("Time (s)", 0, 60, .01, 0)


def lit(run, floor, t):
    """Displays and button lights that are on at time t."""
    ev, call = run["events"], run["call"]
    return {f"floor_{floor}", ev["call"] <= t < ev["arrive"] and f"sign_{call}", ev["call"] <= t < ev["open"] and f"lit_{call}", ev["select"] <= t < run["steps"]["arrive"] and f"lit_{run['goal']}"}


last = time.monotonic()
while True:
    run = runs[goal.value]
    q = np.fromfile(sim.HERE / f"demo/runs/{goal.value}.bin", "<f4").reshape(-1, model.nq)
    clock.max = (len(q) - 1) / sim.FPS
    shown = goal.value
    clock.value = 0
    while goal.value == shown:
        now = time.monotonic()
        if play.value: clock.value = round((clock.value + now - last) % clock.max, 2)
        last, t = now, clock.value
        on = lit(run, [f for s, f in run["events"]["floors"] if s <= t][-1], t)
        data.qpos[:] = q[min(round(t * sim.FPS), len(q) - 1)]
        if data.qpos[sim.BASE[1]] < -.3: on.add("hall")      # the lobby would hide the robot in the cabin
        for n in SWITCHED: data.mocap_pos[model.body(n).mocapid[0], 2] = 0 if n in on else -60
        mj.mj_forward(model, data)
        scene.update_from_mjdata(data)
        time.sleep(1 / sim.FPS)
