# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["mjlab==1.6.0", "torch==2.9.*", "mjviser==0.0.14", "viser==1.1.1", "mujoco==3.11.*", "numpy", "scipy", "pillow>=10.1"]
# ///
"""Replay the recorded episodes in mjlab's Viser scene, with the two robot cameras. Run sim.py to record the episodes again.

Boxes and masks in the camera images come from the simulator state, not from a trained network."""
import base64
import io
import json
import time

import mujoco as mj
import numpy as np
import viser
from mjlab.viewer.viser.scene import MjlabViserScene
from PIL import Image, ImageDraw, ImageFont

import sim

# Viser merges fixed bodies, so parts that move or switch on and off become mocap bodies. They go out of sight when off.
SWITCHED = [n for n in map(lambda b: sim.model.body(b).name, range(sim.model.nbody)) if n in ("cut", "mirror", "hall") or n.startswith(("floor_", "lit_", "sign_"))]
model = sim.assemble(mocap=SWITCHED)
data = mj.MjData(model)
saved = json.loads((sim.HERE / "demo/scene.json").read_text())
runs, MARKS = saved["runs"], {k: np.array(v) for k, v in saved["marks"].items()}
STOREY, W, H, FOV = 3.2, 400, 300, 1.35
BLUE, PALE, PINK, CYAN, WHITE = (30, 110, 200), (120, 190, 245), (214, 51, 132), (98, 211, 228), (255, 255, 255)
DOOR = dict(closed=(244, 119, 123), moving=(246, 210, 74), open=(116, 211, 140))
VIEWS = dict(start=((-2.6, -8.3, 3.7), (.45, -2.1, .75)), hall=((-2.9, -7.2, 3.3), (-.75, -.95, .88)), call=((-.75, -2.0, 1.75), (.85, -.35, 1.0)),
             cabin=((-2.25, 4.85, 2.25), (.12, .72, 1.24)), keys=((-1.05, 2.75, 1.75), (.45, 1.1, 1.02)))

server = viser.ViserServer(host="127.0.0.1", port=8080)
scene = MjlabViserScene(server, model, 1)
scene.camera_tracking_enabled = False
server.initial_camera.position, server.initial_camera.look_at, server.initial_camera.fov = *VIEWS["start"], .67
goal = server.gui.add_dropdown("Go to floor", list(runs), initial_value="4")
play = server.gui.add_checkbox("Play", True)
follow = server.gui.add_checkbox("Follow", True, hint="Move the camera with the robot")
clock = server.gui.add_slider("Time (s)", 0, 60, .01, 0)
overlay = server.gui.add_html("")


# ------------------------------------------------ robot cameras
model.vis.global_.fovy = np.degrees(FOV)
model.vis.map.znear = .015 / model.stat.extent
model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:], model.vis.headlight.specular[:] = .55, .45, 0
render, font = mj.Renderer(model, H, W), ImageFont.load_default(14)
BUTTON = {model.body(b).name.split("_")[1]: b for b in range(model.nbody) if model.body(b).name.startswith(("key_", "call_"))}


def boxed(corners, eye, R):
    """Image box around a rectangle in the world, or None if it is out of view."""
    p = (corners - eye) @ R.T; out = []
    for a, b in zip(p, np.roll(p, -1, 0)):          # cut at a plane just in front of the lens
        if a[2] > .02: out.append(a)
        if (a[2] > .02) != (b[2] > .02): out.append(a + (b - a) * (.02 - a[2]) / (b[2] - a[2]))
    if not out: return None
    p = np.array(out); uv = np.array([W, H]) / 2 + H / 2 / np.tan(FOV / 2) * p[:, :2] / p[:, 2:]
    (x0, y0), (x1, y1) = uv.min(0).clip(0, [W - 1, H - 1]), uv.max(0).clip(0, [W - 1, H - 1])
    return (x0, y0, x1, y1) if min(x1 - x0, y1 - y0) > 5 else None


def camera_image(site, title, target, floor, door):
    """What one robot camera sees: door and display as boxes, buttons as masks."""
    eye, ahead = data.site(site).xpos.copy(), data.site(site).xmat.reshape(3, 3)[:, 0]
    right = np.cross(ahead, [0, 0, 1]); right /= np.linalg.norm(right); R = np.stack([right, np.cross(ahead, right), ahead])
    cam = mj.MjvCamera(); cam.lookat[:], cam.distance = eye + ahead, 1
    cam.azimuth, cam.elevation = np.degrees(np.arctan2(ahead[1], ahead[0])), np.degrees(np.arcsin(ahead[2]))
    render.update_scene(data, cam); rgb = render.render().astype(float)
    render.enable_segmentation_rendering(); ids = render.render()[..., 0]; render.disable_segmentation_rendering()
    rgb[ids < 0] = 244
    body, tags = np.where(ids < 0, -1, model.geom_bodyid[ids]), []
    for name, b in BUTTON.items():
        mask = body == b
        if name in "<><" or mask.sum() < 40: continue
        color = (245, 143, 194) if name == target else CYAN; rgb[mask] = .5 * rgb[mask] + .5 * np.array(color)
        ys, xs = np.nonzero(mask)
        if name == target: tags.append(((xs.min(), ys.min(), xs.max(), ys.max()), f"Button {name.upper()}", color))
    side = "" if eye[1] < -.05 else "_in"
    for name, text, color in (("door", f"Door {door}", DOOR[door]), ("display", f"Floor {floor.upper()}", CYAN)):
        box = boxed(MARKS[name + side], eye, R)
        if box and (name == "door" or box[0] > 0 and box[1] > 0 and box[2] < W - 1): tags.append((box, text, color))
    im = Image.fromarray(rgb.astype(np.uint8)); pen = ImageDraw.Draw(im)
    for (x0, y0, x1, y1), text, color in tags:
        w = pen.textlength(text, font) + 8; x, y = min(x0, W - w), y0 if text.startswith("Door") else max(0, y0 - 18)
        pen.rectangle((x0, y0, x1, y1), outline=color, width=2); pen.rectangle((x, y, x + w, y + 18), fill=color); pen.text((x + 4, y + 9), text, "black", font, "lm")
    w = pen.textlength(title, font) + 12; pen.rectangle((0, H - 22, w, H), fill="white"); pen.text((6, H - 11), title, "black", font, "lm")
    out = io.BytesIO(); im.save(out, "JPEG", quality=85)
    return f'<img alt="{title}" decoding="sync" style="display:block;width:min(26vw,320px);margin-bottom:8px;border:1px solid #ccc" src="data:image/jpeg;base64,{base64.b64encode(out.getvalue()).decode()}">'


# ------------------------------------------------ paths
def resample(p, gap):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; u = np.linspace(0, s[-1], max(2, round(s[-1] / gap) + 1))
    return np.stack([np.interp(u, s, p[:, k]) for k in range(p.shape[1])], 1)


def strip(name, p, half, z, color, opacity):
    d = np.gradient(p, axis=0); n = np.stack([-d[:, 1], d[:, 0]], 1); n *= half / np.linalg.norm(n, axis=1)[:, None]
    k = np.arange(len(p) - 1)[:, None] * 2
    return server.scene.add_mesh_simple(name, np.c_[np.stack([p + n, p - n], 1).reshape(-1, 2), np.full(2 * len(p), z)], np.r_[k + [0, 1, 2], k + [1, 3, 2]], color=color, opacity=opacity, side="double", cast_shadow=False, receive_shadow=False)


def paths(run, q):
    """Lane and anchors for every drive, and the finger tip path for both presses: (from, to, handles)."""
    s, legs = run["steps"], []
    part = lambda a, b: q[int(s[a] * sim.FPS):int(np.ceil(s[b] * sim.FPS)) + 1]
    for k, (a, b, t0, t1) in enumerate((("navigate", "read", s["navigate"] - .5, s["read"] + .6), ("approach", "detect", s["approach"] - .7, s["detect"] + .3), ("reposition", "wait", s["turn_away"], s["wait"] + .3),
                                        ("board", "turn", run["events"]["open"], s["turn"]), ("exit", "end", s["arrive"], s["end"] + .5))):
        p = part(a, b)[:, sim.BASE[:2]]; anchors = resample(p, .45)
        legs.append((t0, t1, [strip(f"/path/lane{k}", resample(p, .04), .065, .012, PALE, .35), strip(f"/path/line{k}", anchors, .007, .014, BLUE, .6)]
                     + [server.scene.add_cylinder(f"/path/{n}{k}_{i}", r, h, color=c, position=(*xy, .014), cast_shadow=False) for i, xy in enumerate(anchors) for n, r, h, c in (("ring", .052, .004, WHITE), ("dot", .034, .008, BLUE))]))
    for k, (a, b, look) in enumerate((("reach", "hold", "detect"), ("reach2", "hold2", "detect2"))):
        tip = []
        for row in part(a, b): data.qpos[:] = row; mj.mj_kinematics(model, data); tip.append(data.body("tool").xpos.copy())
        tip = np.array(tip)
        legs.append((s[look] + .4, s[b], [server.scene.add_spline_catmull_rom(f"/path/tip{k}", resample(tip, .03), thickness=.007, color=PINK)]
                     + [server.scene.add_icosphere(f"/path/tip{k}_{i}", .012, color=PINK, position=p, cast_shadow=False) for i, p in enumerate(resample(tip, .09))]))
    return legs


# ------------------------------------------------ episode
ease = lambda u: (lambda v: v * v * (3 - 2 * v))(min(1, max(0, u)))
storeys = []                    # copies of the lobby above and below, seen passing by from the cabin
for k in (1, -1):
    frame = server.scene.add_frame(f"/storey{k}", show_axes=False)
    for g in np.flatnonzero(model.geom_bodyid == model.body("hall").id):
        server.scene.add_box(f"/storey{k}/{g}", tuple((255 * model.geom_rgba[g][:3]).astype(int)), 2 * model.geom_size[g], position=model.geom_pos[g], cast_shadow=False)
    storeys.append((k, frame))


def travelled(ev, t):
    """Storeys travelled at time t: even acceleration, constant speed, even braking."""
    T = ev["arrive"] - .2 - ev["leave"]; x = min(T, max(0, t - ev["leave"])); a = min(1.2, T / 2.5)
    return (len(ev["floors"]) - 1) / (T - a) * (x * x / (2 * a) if x < a else T - a - (T - x) ** 2 / (2 * a) if x > T - a else x - a / 2)


def lit(run, floor, t):
    """Displays and button lights that are on at time t."""
    ev, call = run["events"], run["call"]
    return {f"floor_{floor}", ev["call"] <= t < ev["arrive"] and f"sign_{call}", ev["call"] <= t < ev["open"] and f"lit_{call}", ev["select"] <= t < run["steps"]["arrive"] and f"lit_{run['goal']}"}


def place(on, hall=0):
    for n in SWITCHED: data.mocap_pos[model.body(n).mocapid[0], 2] = -60 if n not in on else hall if n == "hall" else 0
    mj.mj_kinematics(model, data); mj.mj_comPos(model, data)


def view(run, t):
    """Name, position and target of the third-person camera."""
    s = run["steps"]
    shots = [(0, "start", 1), (s["navigate"] + 1.2, "hall", 3.2), (s["detect"] - .6, "call", 1.8), (s["turn_away"] - .3, "hall", 2), (s["board"] + .8, "cabin", 2.8), (s["aim"], "keys", 1.6), (s["fold2"], "cabin", 1.6), (s["exit"] + .2, "hall", 2.8)]
    i = max(i for i, v in enumerate(shots) if v[0] <= t); (t0, name, dur), old = shots[i], shots[max(0, i - 1)][1]
    u = ease((t - t0) / dur); eye, target = (1 - u) * np.array(VIEWS[old]) + u * np.array(VIEWS[name])
    if {old, name} == {"hall", "cabin"}: eye[2] += 2.6 * np.sin(np.pi * u)
    return name, eye, target


last, seen = time.monotonic(), {}
while True:
    run = runs[goal.value]; ev, s, up = run["events"], run["steps"], 1 if run["call"] == "up" else -1
    q = np.fromfile(sim.HERE / f"demo/runs/{goal.value}.bin", "<f4").reshape(-1, model.nq)
    server.scene.remove_by_name("/path"); legs = paths(run, q)
    clock.max = (len(q) - 1) / sim.FPS
    shown = goal.value
    clock.value = 0
    while goal.value == shown:
        now = time.monotonic()
        if play.value: clock.value = round((clock.value + now - last) % clock.max, 2)
        last, t = now, clock.value
        data.qpos[:] = q[min(round(t * sim.FPS), len(q) - 1)]
        gone = travelled(ev, t); near = round(gone); floor = ev["floors"][near][1]; on = lit(run, floor, t)
        gap = data.qpos[sim.J["dl"]] / .47; door = "closed" if gap < .01 else "open" if gap > .97 else "moving"

        place(on | {"cut", "mirror", "hall"})       # the robot sees the complete cabin
        target = run["call"] if t < s["fold"] else run["goal"] if s["turn"] < t < s["fold2"] else None
        images = [camera_image("wrist", "Wrist camera", target, floor, door), camera_image("front", "Base camera", target, floor, door)]

        name, eye, aim = view(run, t); inside = data.qpos[sim.BASE[1]] > -.35; shaft = eye[1] > .1
        place(on | {"hall"} | (set() if inside else {"cut", "mirror"}), (near - gone) * up * STOREY)
        with server.atomic():
            scene.update_from_mjdata(data)
            # The style works around Viser's start-up fade, which can stop halfway and leave the scene pale.
            overlay.content = f'<style>canvas{{opacity:1!important}}</style><div style="position:fixed;left:16px;top:16px">{"".join(images)}</div>'
            for k, frame in storeys: frame.position, frame.visible = (0, 0, (k + (near - gone) * up) * STOREY), bool(shaft and (k < 0 or eye[2] < 3))
            for a, b, handles in legs:
                for h in handles:
                    if h.visible != (a <= t < b): h.visible = a <= t < b
        for i, client in server.get_clients().items():
            if follow.value and seen.get(i) != (*eye, *aim):       # untouched between moves, so the user can look around
                with client.atomic(): client.camera.position, client.camera.look_at = eye, aim
                seen[i] = (*eye, *aim)
        time.sleep(max(.002, 1 / sim.FPS - (time.monotonic() - now)))
