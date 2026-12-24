# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco==3.11.*", "numpy", "scipy", "python-fcl"]
# ///
"""Take an elevator from floor 6 to any other floor. Writes the web demo data: demo/scene.json and demo/runs/<floor>.bin."""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

HERE = Path(__file__).parent
FPS, SUB = 24, 40
FLOORS, HOME = ["b2", "b1", "1", "2", "3", "4", "5", "6", "7"], "6"
CALL_X, CALL = 1.0, dict(up=1.125, down=1.025)     # call panel on the hall wall (plane y = 0, hall at y < 0)
CW, REAR, IN_Y, AX, SHOULDER = 0.70, 1.95, 1.25, .10, 1.02      # cabin half width, rear wall, cabin stop, shoulder position on the base
COP_Y, COP_Z, PITCH = IN_Y - AX, 1.00, 0.078       # button panel on the right side wall, seen when entering
KEYS_LOW, KEYS_TOP = ["<>", "><", "b2", "b1", "1", "2", "3"], ["4", "5", "6", "7"]
KEY = {k: (COP_Y - PITCH * (c - 3), COP_Z - .055) for c, k in enumerate(KEYS_LOW)} | {k: (COP_Y - PITCH * c, COP_Z + .023) for c, k in enumerate(KEYS_TOP)}
SMALL = {k: (-.575 - .06 * (n % 2), .97 + .062 * (n // 2)) for n, k in enumerate(FLOORS)}      # vertical panel right of the door, seen from inside
STOP, TILT = 0.68, 0.25                              # base distance from the wall when pressing; downward tilt of the finger
TIP = .006                                           # radius of the finger tip
WHITE, GLASS, STEEL, AMBER, INK, BUTTON = ".96 .96 .97 1", ".04 .05 .07 1", ".62 .66 .71 1", "1 .55 .12 1", ".93 .94 .95 1", ".30 .32 .36 1"
SEGS = {"a": (0, 1, 1), "g": (0, 0, 1), "d": (0, -1, 1), "f": (-1, .5, 0), "b": (1, .5, 0), "e": (-1, -.5, 0), "c": (1, -.5, 0)}
GLYPH = {"1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgecd", "7": "abc", "b": "fgecd"}



def hull(name, pts):
    return f'<mesh name="{name}" vertex="{" ".join(f"{v:.4f}" for p in pts for v in p)}"/>'


def glyph(ch, c, right, out, h, rgba):
    """Seven-segment character of height h, centred at c, read along the unit vector right and facing out."""
    c, right, out, up, w, t = *map(np.array, (c, right, out)), np.array([0, 0, 1.0]), .27 * h, .055 * h
    s = ""
    for k in GLYPH[ch]:
        u, v, flat = SEGS[k]
        p = c + right * u * w + up * v * h / 2
        size = abs(right) * (w if flat else t) + up * (t if flat else h / 4) + abs(out) * .0012
        s += f'<geom type="box" pos="{p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}" rgba="{rgba}"/>'
    return s


def build():
    tri = lambda pts, axis: [(*p[:axis], t, *p[axis:]) for p in pts for t in (-.0012, .0012)]
    assets = "".join([hull("tri_y", tri([(-.013, -.010), (.013, -.010), (0, .014)], 1)), hull("tri_x", tri([(-.008, .009), (-.008, -.009), (.007, 0)], 0)), hull("tri_big", tri([(-.040, .034), (.040, .034), (0, -.040)], 1))])
    wall, dark, st1, st2 = ".90 .90 .89 1", ".25 .27 .30 1", ".66 .69 .73 1", ".57 .60 .64 1"
    box = lambda p, s, col, extra="": f'<geom type="box" pos="{p}" size="{s}" rgba="{col}" {extra}/>'
    mesh = lambda m, p, col=INK, e="0 0 0": f'<geom type="mesh" mesh="{m}" pos="{p}" euler="{e}" rgba="{col}" mass=".001"/>'
    X, Y, mX, mY = (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)
    spring, hit = 'type="slide" range="0 .010" stiffness="400" damping="6"', 'contype="1" conaffinity="1" mass=".05"'
    group = lambda n, g: f'<body name="{n}">{g}</body>'            # shown or hidden as one piece by the viewer
    pw = CW - .006                                                  # face of the side panel

    def symbol(k):
        if k in ("<>", "><"):
            return "".join(mesh("tri_x", f"-.0102 {y} 0", e=f"{e} 0 0") for y, e in (((.009, 0), (-.009, np.pi)) if k == "<>" else ((.009, np.pi), (-.009, 0))))
        return "".join(glyph(ch, (-.0102, -(n - (len(k) - 1) / 2) * .019, 0), mY, mX, .026, INK) for n, ch in enumerate(k))

    def key(k):
        y, z = KEY[k]
        return f'<body name="key_{k}" pos="{pw - .018} {y} {z}"><joint name="press_{k}" axis="1 0 0" {spring}/>{box("0 0 0", ".010 .031 .031", BUTTON, hit)}{symbol(k)}</body>' + group("lit_" + k, box(f"{pw - .002} {y} {z}", ".002 .037 .037", AMBER) + (box(f"{SMALL[k][0]} .1655 {SMALL[k][1]}", ".026 .002 .026", AMBER) if k in SMALL else ""))

    def small(k):
        x, z = SMALL[k]
        return box(f"{x} .1665 {z}", ".022 .005 .022", BUTTON) + "".join(glyph(ch, (x - (n - (len(k) - 1) / 2) * .015, .1722, z), mX, Y, .020, INK) for n, ch in enumerate(k))

    def call(n):
        return f'<body name="call_{n}" pos="{CALL_X} -.022 {CALL[n]}"><joint name="press_{n}" axis="0 1 0" {spring}/>{box("0 0 0", ".034 .010 .034", BUTTON, hit)}{mesh("tri_y", "0 -.0102 0", e="0 0 0" if n == "up" else "0 3.14159 0")}</body>' + group("lit_" + n, box(f"{CALL_X} -.007 {CALL[n]}", ".041 .002 .041", AMBER))

    def display(n):
        text = lambda c, y, z, r, o: "".join(glyph(ch, (c + r[0] * (i - (len(n) - 1) / 2) * .085, y, z), r, o, .12, AMBER) for i, ch in enumerate(n))
        return group("floor_" + n, text(.08, -.0465, 2.40, X, mY) + text(-.08, .1865, 2.32, mX, Y))

    def sign(n):
        e = "0 0 0" if n == "down" else "0 3.14159 0"
        return group("sign_" + n, mesh("tri_big", "-.10 -.0460 2.402", AMBER, e) + mesh("tri_big", ".10 .1860 2.322", AMBER, e))

    return f"""<mujoco><compiler angle="radian" autolimits="true"/><option timestep="{1/FPS/SUB}" cone="elliptic"/><default><geom contype="0" conaffinity="0"/></default>
<asset>{assets}</asset><worldbody>
{group("hall", box("0 -2.95 -.03", "5 3.05 .03", ".78 .80 .82 1", 'name="floor"')
 + box("-2.78 .05 1.6", "2.22 .05 1.6", wall) + box("2.78 .05 1.6", "2.22 .05 1.6", wall) + box("0 .05 2.66", ".56 .05 .54", wall)
 + box("-.535 .035 1.06", ".025 .055 1.06", dark) + box(".535 .035 1.06", ".025 .055 1.06", dark) + box("0 .035 2.145", ".56 .055 .025", dark) + box("0 -.022 2.40", ".26 .022 .10", GLASS)
 + "".join(box(f"{x} .102 {z}", f"2.22 .004 {h}", c) for x in (-2.78, 2.78) for z, h, c in ((-.10, .10, st2), (.8, .006, st1), (1.6, .006, st1), (2.4, .006, st1))))}
{box(f"0 {(.13+REAR)/2} 0", f"{CW+.02} {(REAR-.13)/2} .002", ".30 .32 .36 1", 'name="car_floor"')}
{box(f"{CW+.02} {(.14+REAR)/2} 1.25", f".02 {(REAR-.14)/2} 1.25", st1)}{box(f"{CW-.001} 1.0 1.25", ".002 .20 1.25", st2)}
{"".join(box(f"{a*(CW+.53)/2} .150 1.25", f"{(CW-.49)/2} .014 1.25", st1) for a in (-1, 1))}{box("0 .150 2.32", ".51 .014 .19", st1)}{box("0 .174 2.32", ".26 .010 .09", GLASS)}
{box(f"{CW-.003} {COP_Y} {COP_Z}", ".003 .30 .125", GLASS)}
{group("cut", box(f"{-CW-.02} {(.14+REAR)/2} 1.25", f".02 {(REAR-.14)/2} 1.25", st1) + box(f"0 {(.14+REAR)/2} 2.52", f"{CW+.02} {(REAR-.14)/2} .02", ".80 .82 .84 1") + box(f"0 {REAR+.02} 1.25", f"{CW+.02} .018 1.25", st1) + box(f"0 {REAR-.03} .86", f"{CW-.10} .012 .016", STEEL))}{group("mirror", box(f"0 {REAR} 1.62", f"{CW-.04} .001 .70", STEEL))}
{box("-.605 .163 1.13", ".075 .003 .24", GLASS)}{"".join(small(k) for k in SMALL)}
{box(f"{CALL_X} -.003 {sum(CALL.values())/2}", ".055 .003 .135", STEEL)}{"".join(map(call, CALL))}{"".join(map(key, KEY))}{"".join(map(display, FLOORS))}{sign("up")}{sign("down")}
<body name="dl" pos="-.255 .115 1.06"><joint name="dl" type="slide" axis="-1 0 0"/><geom name="dl" type="box" size=".253 .013 1.06" mass="20" rgba="{STEEL}"/></body>
<body name="dr" pos=".255 .115 1.06"><joint name="dr" type="slide" axis="1 0 0"/><geom name="dr" type="box" size=".253 .013 1.06" mass="20" rgba="{STEEL}"/></body>
</worldbody></mujoco>"""


def assemble(mocap=()):
    world, bot = mj.MjSpec.from_string(build()), mj.MjSpec.from_file(str(HERE / "robot.xml"))
    base = world.worldbody.add_body(name="base")
    for n, t, a in (("bx", mj.mjtJoint.mjJNT_SLIDE, [1, 0, 0]), ("by", mj.mjtJoint.mjJNT_SLIDE, [0, 1, 0]), ("bw", mj.mjtJoint.mjJNT_HINGE, [0, 0, 1])): base.add_joint(name=n, type=t, axis=a)
    base.add_frame().attach_body(bot.body("mobile"), "", "")
    for n in mocap: world.body(n).mocap = True
    return world.compile()


model = assemble()
data = mj.MjData(model)
J = {model.joint(i).name: i for i in range(model.njnt)}      # every joint has one coordinate
BASE, ARM = [J[n] for n in ("bx", "by", "bw")], [J[f"arm{i}"] for i in range(1, 6)]
CTRL = [i for n, i in J.items() if not n.startswith("press")]


def smooth(s):
    s = np.clip(s, 0, 1)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


def ease(t, a, b):
    return smooth((t - a) / (b - a))


def solve_ik(target, R, q, tol=1e-5):
    """Damped least squares for the finger tip. Pose is in the base frame. Five joints cannot hold six numbers, so roll about the finger stays free."""
    d, Jp, Jr, q = mj.MjData(model), np.zeros((3, model.nv)), np.zeros((3, model.nv)), np.array(q, float)
    k = model.body("tool").id; free = np.eye(3) - np.outer(R[:, 0], R[:, 0])
    for _ in range(1000):
        d.qpos[ARM] = q; mj.mj_kinematics(model, d); mj.mj_comPos(model, d); mj.mj_jacBody(model, d, Jp, Jr, k)
        err = np.r_[target - d.xpos[k], free @ Rotation.from_matrix(R @ d.xmat[k].reshape(3, 3).T).as_rotvec()]
        if np.linalg.norm(err) < tol: break
        A = np.vstack([Jp, free @ Jr])[:, ARM]; dq = A.T @ np.linalg.solve(A @ A.T + 1e-4 * np.eye(6), err); q = q + dq * min(1, .1 / abs(dq).max())
    lo, hi = model.jnt_range[ARM].T
    assert np.linalg.norm(err) < tol and (q > lo - 1e-6).all() and (q < hi + 1e-6).all(), (target, err, np.degrees(q))
    return q


STOW = np.array([0, -1.20, 1.25, .30, 0])
SIDE = STOW + [np.pi / 2, 0, 0, 0, 0]
LOOK = np.array([0, -1.3, -.1, 1.5, 0])                # arm raised, camera level, so that it sees the door and the floor display above it


def curve(*p):
    """Bezier path in the plane; the heading follows the tangent, so the base always drives nose first."""
    p = np.array(p, float)
    def f(u):
        a = p; d = None
        while len(a) > 1: d, a = a[1] - a[0], a[:-1] * (1 - u) + a[1:] * u
        return np.array([*a[0], np.arctan2(d[1], d[0]) % (2 * np.pi)])
    return f


def shift(x0, y0, x1, y1):
    """Lane change along y; the heading stays tangent to the path, so a differential drive can follow it."""
    return lambda u: np.array([x0 + (x1 - x0) * u * u * (3 - 2 * u), y0 + (y1 - y0) * u, np.pi / 2 - np.arctan((x1 - x0) * 6 * u * (1 - u) / (y1 - y0))])


def mix(a, b):
    return lambda u: a + (b - a) * u


def push(face, side, z, yaw):
    """Straight approach to a button, 0.12 m long, ending 8.5 mm past first contact. side is the offset along the wall."""
    u, R, turn = np.linspace(0, 1, 25), Rotation.from_euler("ZY", [yaw, TILT]).as_matrix(), Rotation.from_euler("z", yaw).as_matrix()
    q = [np.array([yaw + np.arctan2(side, face), .5, .5, -.8, -np.arctan2(side, face)])]
    for v in u: q.append(solve_ik([AX, 0, 0] + turn @ [face - .12 + .1285 * v, side, z], R, q[-1]))
    return CubicSpline(u, q[1:])


back = lambda f: lambda u: f(1 - u)
AT = lambda *v: np.array(v)
OUT = lambda y0, y1, w: lambda u: AT(0, y0 + (y1 - y0) * u, w)
door_open = lambda: data.qpos[J["dl"]] > .97 * .47


def trip(goal):
    """Steps of one trip: name, seconds, base motion, arm motion, condition that must hold before the step starts."""
    call = "up" if FLOORS.index(goal) > FLOORS.index(HOME) else "down"
    p1, p2 = push(STOP - AX - .032 - TIP, 0, CALL[call], 0), push(CW - .034 - TIP, KEY[goal][0] - (IN_Y - AX), KEY[goal][1], np.pi / 2)
    turned, wait = 3 * np.pi / 2, -1.9
    uturn = curve((CALL_X, -STOP), (CALL_X, -2.2), (0, -2.65), (0, wait))     # away from the wall and round to face the door
    away = uturn(0)[2]
    return call, [("start", .6, None, None, None), ("navigate", 4.4, curve((2.6, -4.0), (0, -4.0), (0, -2.8)), None, None), ("read", 1.5, None, None, None),
        ("approach", 3.2, shift(0, -2.8, CALL_X, -STOP), None, None), ("detect", 1.2, None, None, None), ("reach", 1.7, None, mix(STOW, p1(0)), None), ("press", .8, None, p1, None), ("hold", .5, None, None, None),
        ("release", .6, None, back(p1), None), ("fold", 1.0, None, mix(p1(0), STOW), None), ("turn_away", 1.9, mix(AT(CALL_X, -STOP, np.pi / 2), AT(CALL_X, -STOP, away)), None, None), ("reposition", 3.2, uturn, None, None),
        ("wait", 4.4, None, None, None), ("board", 3.6, OUT(wait, IN_Y, np.pi / 2), None, door_open), ("turn", 2.4, mix(AT(0, IN_Y, np.pi / 2), AT(0, IN_Y, turned)), None, None),
        ("aim", 1.1, None, mix(STOW, SIDE), None), ("detect2", 1.2, None, None, None), ("reach2", 1.5, None, mix(SIDE, p2(0)), None), ("press2", .8, None, p2, None), ("hold2", .5, None, None, None),
        ("release2", .6, None, back(p2), None), ("fold2", 1.8, None, mix(p2(0), LOOK), None), ("ride", .1, None, None, None), ("arrive", .9, None, mix(LOOK, STOW), door_open), ("exit", 3.4, OUT(IN_Y, -2.4, turned), None, None), ("end", 1.5, None, None, None)]


def simulate(goal):
    """Track the reference with computed torque and let the finger tip push the spring-loaded buttons."""
    call, steps = trip(goal)
    a, b = FLOORS.index(HOME), FLOORS.index(goal); route = FLOORS[a:b + 1] if b > a else FLOORS[b:a + 1][::-1]
    dt, h = model.opt.timestep, 1e-3
    now = dict(base=steps[1][2](0), arm=STOW)
    k, t0, start, moves, ev = 0, 0.0, {steps[0][0]: 0.0}, [], {}
    gap = lambda t: .47 * sum(s * ease(t, a, b) for a, b, s in moves)

    def ref(t):
        r = np.zeros(model.nv); _, dur, fb, fa, _ = steps[k]; u = ease(t, t0, t0 + dur)
        r[BASE], r[ARM] = fb(u) if fb else now["base"], fa(u) if fa else now["arm"]
        r[J["dl"]] = r[J["dr"]] = gap(t)
        return r

    mj.mj_resetData(model, data); data.qpos[:] = ref(0)
    log, M, i = [], np.zeros((model.nv, model.nv)), 0
    while True:
        t = i * dt; mj.mj_forward(model, data)
        if i % SUB == 0: log.append(data.qpos.copy())
        if "call" not in ev and data.qpos[J["press_" + call]] > .005: ev["call"] = t
        if "select" not in ev and data.qpos[J["press_" + goal]] > .005:
            ev["select"] = t; leave = ev["leave"] = t + 3.4; stops = [leave + 1.6 * (n + 1) for n in range(len(route) - 1)]; ev["floors"] = [[0.0, HOME]] + [[s, f] for s, f in zip(stops, route[1:])]
            ev["arrive"] = stops[-1] + .8; moves += [(t + 1.6, leave, -1), (ev["arrive"], ev["arrive"] + 2.2, 1)]
        if t >= t0 + steps[k][1]:
            r = ref(t0 + steps[k][1]); now = dict(base=r[BASE], arm=r[ARM])
            if k + 1 == len(steps): break
            go = steps[k + 1][4]
            if go is None or go() and (steps[k + 1][0] != "arrive" or t > ev["arrive"]):
                k, t0 = k + 1, t; start[steps[k][0]] = t
                if steps[k][0] == "wait": ev["open"] = t + 1.2; moves.append((t + 1.2, t + 4.0, 1))      # the car comes after the robot has stopped
        r, a, b = ref(t), ref(t - h), ref(t + h); acc = np.zeros(model.nv)
        acc[CTRL] = ((b - 2 * r + a) / h ** 2 + 1600 * (r - data.qpos) + 80 * ((b - a) / (2 * h) - data.qvel))[CTRL]
        mj.mj_fullM(model, data, M); tau = M @ acc + data.qfrc_bias - data.qfrc_passive
        tau[[i for n, i in J.items() if n.startswith("press")]] = 0
        data.qfrc_applied[:] = tau; mj.mj_step(model, data); i += 1
    return np.array(log), dict(goal=goal, call=call, steps=start, events=ev, frames=len(log))


def gaps(q, t, limit=.03):
    """Smallest distances between the real surfaces of the robot, the building, and robot links that are not joined."""
    import fcl
    G, box = mj.mjtGeom, lambda g: fcl.Box(*2 * model.geom_size[g])
    def shape(g):
        if model.geom_type[g] == G.mjGEOM_BOX: return box(g)
        if model.geom_type[g] == G.mjGEOM_SPHERE: return fcl.Sphere(model.geom_size[g][0])
        if model.geom_type[g] == G.mjGEOM_CYLINDER: return fcl.Cylinder(model.geom_size[g][0], 2 * model.geom_size[g][1])
        if model.geom_type[g] == G.mjGEOM_CAPSULE: return fcl.Capsule(model.geom_size[g][0], 2 * model.geom_size[g][1])
        m = model.geom_dataid[g]; v = slice(model.mesh_vertadr[m], model.mesh_vertadr[m] + model.mesh_vertnum[m]); f = slice(model.mesh_faceadr[m], model.mesh_faceadr[m] + model.mesh_facenum[m])
        b = fcl.BVHModel(); b.beginModel(v.stop - v.start, f.stop - f.start); b.addSubModel(model.mesh_vert[v].astype(float), model.mesh_face[f]); b.endModel(); return b
    root, weld = model.body("base").id, model.body_weldid[model.geom_bodyid]
    ob = {g: fcl.CollisionObject(shape(g)) for g in range(model.ngeom)}
    name = lambda g: model.geom(g).name or model.body(model.geom_bodyid[g]).name
    skip = ("floor", "car_floor", "tip", "finger")
    part = [g for g in ob if model.body_rootid[model.geom_bodyid[g]] == root and name(g) not in skip]
    world = [g for g in ob if model.body_rootid[model.geom_bodyid[g]] != root and name(g) not in skip]
    joined = lambda a, b: weld[a] == weld[b] or model.body_weldid[model.body_parentid[weld[b]]] == weld[a] or model.body_weldid[model.body_parentid[weld[a]]] == weld[b]
    pairs = [(a, b) for a in part for b in world] + [(a, b) for n, a in enumerate(part) for b in part[n + 1:] if not joined(a, b)]
    worst, d = {}, mj.MjData(model); ia, ib = np.array(pairs).T; reach = model.geom_rbound[ia] + model.geom_rbound[ib] + limit
    for k in range(0, len(q), 6):
        d.qpos[:] = q[k]; mj.mj_kinematics(model, d)
        near = np.flatnonzero(np.linalg.norm(d.geom_xpos[ia] - d.geom_xpos[ib], axis=1) < reach)
        for g in {*ia[near], *ib[near]}: ob[g].setTransform(fcl.Transform(d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]))
        for a, b in zip(ia[near], ib[near]):
            v = -1.0 if fcl.collide(ob[a], ob[b], fcl.CollisionRequest(), fcl.CollisionResult()) else fcl.distance(ob[a], ob[b], fcl.DistanceRequest(), fcl.DistanceResult())
            if v < worst.get((name(a), name(b)), (limit,))[0]: worst[name(a), name(b)] = (v, round(float(t[k]), 1))
    return sorted(worst.items(), key=lambda v: v[1][0])


def check(goal, q, info):
    """Fail if the robot slides sideways, reverses, touches anything but its two buttons, or passes a door that is not open."""
    t, s, ev = np.arange(len(q)) / FPS, info["steps"], info["events"]
    p, w, door = q[:, BASE[:2]], q[:, BASE[2]], q[:, J["dl"]] / .47
    v, m = np.diff(p, axis=0) * FPS, (w[1:] + w[:-1]) / 2
    side, ahead = np.abs(np.cos(m) * v[:, 1] - np.sin(m) * v[:, 0]).max(), (np.cos(m) * v[:, 0] + np.sin(m) * v[:, 1]).min()
    travel = {n[6:]: q[:, i].max() * 1e3 for n, i in J.items() if n.startswith("press")}
    door_way = (p[:, 1] > -.45) & (p[:, 1] < .55); low = gaps(q, t)
    print(f"floor {goal}: {t[-1]:.1f} s, button travel {travel[info['call']]:.1f} and {travel[goal]:.1f} mm, sideways {side:.4f} m/s, slowest forward {ahead:.4f} m/s, smallest gap {low[0] if low else '> 30 mm'}", flush=True)
    assert side < .05 and ahead > -.01 and door[door_way].min() > .9 and door[t < ev["open"]].max() < .01 and door[(t > ev["select"] + 3.6) & (t < ev["arrive"])].max() < .02
    assert all((d > 5) == (n in (info["call"], goal)) and (d > 5 or d < .5) for n, d in travel.items()), travel
    assert not low or low[0][1][0] > 0, low[0]


def scene():
    """Bodies, shapes and joints for the viewer. Quaternions are w, x, y, z."""
    G, r = mj.mjtGeom, lambda v: np.round(np.asarray(v, float), 5).tolist()
    kind = {G.mjGEOM_BOX: "box", G.mjGEOM_SPHERE: "sphere", G.mjGEOM_CAPSULE: "capsule", G.mjGEOM_CYLINDER: "cylinder", G.mjGEOM_MESH: "mesh"}
    bodies = [dict(name=model.body(b).name, parent=int(model.body_parentid[b]), pos=r(model.body_pos[b]), quat=r(model.body_quat[b]), joints=[], geoms=[]) for b in range(model.nbody)]
    for n, i in J.items(): bodies[model.jnt_bodyid[i]]["joints"].append(dict(name=n, q=i, type="slide" if model.jnt_type[i] == mj.mjtJoint.mjJNT_SLIDE else "hinge", axis=r(model.jnt_axis[i])))
    meshes = {}
    for g in range(model.ngeom):
        d = dict(type=kind[G(model.geom_type[g])], size=r(model.geom_size[g]), pos=r(model.geom_pos[g]), quat=r(model.geom_quat[g]), rgba=r(model.geom_rgba[g]))
        if d["type"] == "mesh":
            m = model.geom_dataid[g]; v, f = slice(model.mesh_vertadr[m], model.mesh_vertadr[m] + model.mesh_vertnum[m]), slice(model.mesh_faceadr[m], model.mesh_faceadr[m] + model.mesh_facenum[m])
            d["mesh"] = int(m); meshes[int(m)] = dict(vertices=np.round(model.mesh_vert[v].ravel().astype(float), 4).tolist(), faces=model.mesh_face[f].ravel().tolist())
        bodies[model.geom_bodyid[g]]["geoms"].append(d)
    sites = {n: dict(body=int(model.site_bodyid[model.site(n).id]), pos=r(model.site(n).pos), quat=r(model.site(n).quat)) for n in ("front", "wrist")}
    rect = lambda x0, x1, z0, z1, y: [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]]
    marks = {n: rect(CALL_X - .036, CALL_X + .036, z - .036, z + .036, -.030) for n, z in CALL.items()} | dict(door=rect(-.51, .51, .004, 2.12, -.02), door_in=rect(-.51, .51, .004, 2.13, .164), display=rect(-.26, .26, 2.30, 2.50, -.045), display_in=rect(-.26, .26, 2.23, 2.41, .185))
    marks |= {k: [[CW - .024, y + a * .033, z + b * .033] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for k, (y, z) in KEY.items() if k in FLOORS}
    return dict(fps=FPS, nq=model.nq, home=HOME, door=J["dl"], door_open=.47, base=BASE, tip=model.body("tool").id, bodies=bodies, meshes=meshes, cameras=sites, marks=marks)


def run(goal):
    q, info = simulate(goal); check(goal, q, info)
    q.astype("<f4").tofile(HERE / f"demo/runs/{goal}.bin")
    return goal, info


if __name__ == "__main__":
    goals = sys.argv[1:] or [f for f in FLOORS if f != HOME]
    assert set(goals) <= set(FLOORS) - {HOME}, f"choose floors from {FLOORS}, except {HOME}"
    (HERE / "demo/runs").mkdir(parents=True, exist_ok=True); path = HERE / "demo/scene.json"
    with Pool(min(4, len(goals))) as pool: new = dict(pool.map(run, goals, chunksize=1))
    old = json.loads(path.read_text())["runs"] if path.exists() else {}
    path.write_text(json.dumps(scene() | dict(runs={f: (old | new)[f] for f in FLOORS if f in old | new})))
