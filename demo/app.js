import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { Reflector } from "./vendor/Reflector.js";

const $ = (id) => document.getElementById(id);
const FLOORS = ["b2", "b1", "1", "2", "3", "4", "5", "7"];
const CAPTION = {
  start: "Navigate", navigate: "Navigate", read: "Read display", approach: "Navigate", detect: "Find button", reach: "Press", press: "Press", hold: "Press", release: "Press", fold: "Press",
  turn_away: "Reposition", reposition: "Reposition", wait: "Wait for door", board: "Board", turn: "Board", aim: "Select floor", detect2: "Select floor", reach2: "Select floor", press2: "Select floor",
  hold2: "Select floor", release2: "Select floor", fold2: "Ride", ride: "Ride", arrive: "Ride", exit: "Leave elevator", end: "Leave elevator",
};
const VIEWS = {
  start: [[-2.6, -8.3, 3.7], [.45, -2.1, .75]],
  hall: [[-2.9, -7.2, 3.3], [-.75, -.95, .88]],
  call: [[-.75, -2.0, 1.75], [.85, -.35, 1.0]],
  cabin: [[-2.25, 4.85, 2.25], [.12, .72, 1.24]],
  keys: [[-1.05, 2.75, 1.75], [.45, 1.1, 1.02]],
};
const DOOR = { closed: "#f4777b", moving: "#f6d24a", open: "#74d38c" }, CYAN = "#62d3e4", PINK = "#f58fc2";
const query = new URLSearchParams(location.search), calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const say = (text) => { $("message").textContent = text; $("message").hidden = !text; };
const stop = (text) => { say(text); $("bar").hidden = $("now").hidden = true; };
const put = (id, text) => { if ($(id).textContent !== text) $(id).textContent = text; };
const smooth = (u) => { u = Math.min(1, Math.max(0, u)); return u * u * (3 - 2 * u); };

async function get(path) {
  const reply = await fetch(path);
  if (!reply.ok) throw new Error(`${path}: ${reply.status}`);
  return reply;
}

function shape({ type, size: [a, b, c] }, { vertices, faces } = {}) {
  if (type === "box") return new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
  if (type === "sphere") return new THREE.SphereGeometry(a, 24, 16);
  if (type === "cylinder") return new THREE.CylinderGeometry(a, a, 2 * b, 48).rotateX(Math.PI / 2);
  if (type === "capsule") return new THREE.CapsuleGeometry(a, 2 * b, 8, 24).rotateX(Math.PI / 2);
  const g = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(vertices, 3)).setIndex(faces).toNonIndexed();
  g.computeVertexNormals();
  return g;
}

/** Joint values at a time in seconds, interpolated between the two nearest frames. */
function sample({ frames, count, nq, fps }, t) {
  const k = Math.min(t * fps, count - 1), a = Math.floor(k) * nq, b = Math.min(a + nq, (count - 1) * nq);
  return Array.from({ length: nq }, (_, i) => frames[a + i] + (frames[b + i] - frames[a + i]) * (k % 1));
}

/** One group per MuJoCo body, nested like the body tree. Quaternions arrive as w, x, y, z. */
function buildBodies(list, meshes, scene) {
  const materials = {}, shapes = {}, place = (o, { pos, quat: [w, x, y, z] }) => { o.position.set(...pos); o.quaternion.set(x, y, z, w); return o; };
  const material = (rgba, glow) => materials[rgba + glow] ??= new THREE[glow ? "MeshBasicMaterial" : "MeshStandardMaterial"]({ color: new THREE.Color().setRGB(...rgba.slice(0, 3), THREE.SRGBColorSpace), ...(glow ? {} : { roughness: .75 }) });
  return list.map((body, i, all) => {
    const group = body.group = place(new THREE.Group(), body);
    (i ? all[body.parent].group : scene).add(group);
    const still = body.parent === 0 && !body.joints.length, glow = /^(floor|sign|lit)_/.test(body.name);
    for (const geom of body.geoms) {
      const mesh = place(new THREE.Mesh(geom.type === "mesh" ? shapes[geom.mesh] ??= shape(geom, meshes[geom.mesh]) : shape(geom), material(geom.rgba, glow)), geom);
      mesh.castShadow = !still; mesh.receiveShadow = !glow;
      group.add(mesh);
    }
    return body;
  });
}

/** Points at equal distances along a path, with both ends kept. Also returns the distance reached at every input point. */
function resample(path, gap) {
  const far = path.map((sum => (p, i) => sum += i ? Math.hypot(...p.map((v, k) => v - path[i - 1][k])) : 0)(0)), total = far.at(-1), n = Math.max(1, Math.round(total / gap));
  let i = 0;
  const points = Array.from({ length: n + 1 }, (_, k) => {
    const s = total * k / n;
    while (i < far.length - 2 && far[i + 1] < s) i++;
    const u = (s - far[i]) / (far[i + 1] - far[i] || 1);
    return path[i].map((v, a) => v + (path[i + 1][a] - v) * u);
  });
  return { points, far, total };
}

const paint = (color, opacity, extra) => Object.assign(new THREE.MeshBasicMaterial({ color, transparent: true, depthWrite: false, ...extra }), { userData: { opacity } });

/** Flat strip on the floor along a list of points. */
function strip(points, half, z, material) {
  const at = points.flatMap(([x, y], i) => {
    const [ax, ay] = points[Math.max(0, i - 1)], [bx, by] = points[Math.min(points.length - 1, i + 1)], n = Math.hypot(bx - ax, by - ay) || 1, dx = (ay - by) / n * half, dy = (bx - ax) / n * half;
    return [x + dx, y + dy, z, x - dx, y - dy, z];
  });
  const g = new THREE.BufferGeometry().setAttribute("position", new THREE.Float32BufferAttribute(at, 3));
  return new THREE.Mesh(g.setIndex(points.slice(1).flatMap((_, i) => [2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2])), material);
}

/** One leg of the base path: translucent lane, anchors, and straight lines from anchor to anchor. */
function floorPath(path, from, to) {
  const group = new THREE.Group(), anchors = resample(path, .45).points, faint = paint("#78bef5", .17, { side: THREE.DoubleSide }), line = paint("#1e6ec8", .5, { side: THREE.DoubleSide }), white = paint("#ffffff", .85), blue = paint("#1e6ec8", .7);
  group.add(strip(resample(path, .04).points, .065, .012, faint));
  anchors.slice(1).forEach((p, i) => group.add(strip([anchors[i], p], .006, .014, line)));
  for (const [x, y] of anchors) for (const [radius, z, material] of [[.052, .016, white], [.034, .018, blue]]) {
    const disc = new THREE.Mesh(new THREE.CircleGeometry(radius, 32), material);
    disc.position.set(x, y, z); group.add(disc);
  }
  group.children.forEach((m, i) => { m.renderOrder = i; });
  return { group, from, to };
}

/** Path of the finger tip up to the button. The part that is already done disappears. */
function toolPath(path, start, fps, from, to) {
  const group = new THREE.Group(), { points, far, total } = resample(path, .008), pink = "#d63384", curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p))), n = points.length - 1;
  const tubes = [[.013, .2], [.003, .8]].map(([radius, opacity]) => new THREE.Mesh(new THREE.TubeGeometry(curve, n, radius, 12), paint(pink, opacity)));
  const white = paint("#ffffff", .9), dot = paint(pink, .9), anchors = resample(path, .09).points.flatMap((p, i, all) => [[.013, white], [.0085, dot]].map(([radius, material]) => {
    const mesh = new THREE.Mesh(new THREE.CircleGeometry(radius, 24), material);
    mesh.position.set(...p); mesh.userData.at = total * i / (all.length - 1);
    return mesh;
  }));
  group.add(...tubes, ...anchors); group.children.forEach((m, i) => { m.renderOrder = 100 + i; });
  const update = (t, eye) => {
    const k = Math.min(Math.max(0, (t - start) * fps), far.length - 1), i = Math.floor(k), done = far[i] + (far[Math.min(i + 1, far.length - 1)] - far[i]) * (k - i);
    for (const { geometry } of tubes) geometry.setDrawRange(Math.min(n, Math.ceil(done / total * n)) * 12 * 6, Infinity);
    for (const a of anchors) { a.quaternion.copy(eye.quaternion); a.visible = a.userData.at >= done; }
  };
  return { group, from, to, update };
}

/** Storeys travelled at time t: even acceleration, constant speed, even braking. */
function travel(t, { leave, arrive, floors }) {
  const T = arrive - .2 - leave, x = Math.min(T, Math.max(0, t - leave)), a = Math.min(1.2, T / 2.5);
  return (floors.length - 1) / (T - a) * (x < a ? x * x / (2 * a) : x > T - a ? T - a - (T - x) ** 2 / (2 * a) : x - a / 2);
}

/** Project a 3D outline and cut it at the near plane and the four image borders, all in clip space. */
function project(corners, camera, w, h) {
  const m = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  let poly = corners.map((p) => new THREE.Vector4(...p, 1).applyMatrix4(m));
  for (const side of [(v) => v.w + v.z, (v) => v.w + v.x, (v) => v.w - v.x, (v) => v.w + v.y, (v) => v.w - v.y])
    poly = poly.flatMap((a, i) => {
      const b = poly[(i + 1) % poly.length], da = side(a), db = side(b), cut = da * db < 0 ? [a.clone().lerp(b, da / (da - db))] : [];
      return da >= 0 ? [a, ...cut] : cut;
    });
  return poly.map((v) => [(1 + v.x / v.w) / 2 * w, (1 - v.y / v.w) / 2 * h]);
}

async function main() {
  let renderer;
  try { renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true }); }
  catch (e) { console.warn(e); return stop("This demo needs WebGL, which is not available in this browser."); }
  const data = await (await get("scene.json")).json();

  const scene = new THREE.Scene(), eye = new THREE.PerspectiveCamera(38, 1, .05, 80), lens = new THREE.PerspectiveCamera(THREE.MathUtils.radToDeg(1.35), 4 / 3, .015, 40);
  scene.background = new THREE.Color("#f4f5f6");
  for (const c of [eye, lens]) c.up.set(0, 0, 1);
  const sun = new THREE.DirectionalLight("#ffffff", 1.5);
  sun.position.set(-3, -5, 9); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048); sun.shadow.radius = 4; sun.shadow.normalBias = .02;
  Object.assign(sun.shadow.camera, { left: -5, right: 5, top: 5, bottom: -5, near: 1, far: 20 });
  scene.add(sun, new THREE.HemisphereLight("#ffffff", "#dfe2e6", 2.55));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap; renderer.shadowMap.autoUpdate = false;

  const bodies = buildBodies(data.bodies, data.meshes, scene), named = Object.fromEntries(bodies.map((b) => [b.name, b.group]));
  const jointed = bodies.filter((b) => b.joints.length), axis = new THREE.Vector3(), spin = new THREE.Quaternion();
  const controls = new OrbitControls(eye, $("view"));
  Object.assign(controls, { enableZoom: false, minDistance: .6, maxDistance: 14, maxPolarAngle: 1.55 });
  $("view").style.touchAction = "pan-y";

  const pane = data.bodies.find((b) => b.name === "mirror").geoms[0], mirror = new Reflector(new THREE.PlaneGeometry(2 * pane.size[0], 2 * pane.size[2]), { color: "#c3c8cc", textureWidth: 1024, textureHeight: 1024, clipBias: .001 });
  mirror.position.set(pane.pos[0], pane.pos[1] - .002, pane.pos[2]); mirror.rotation.x = Math.PI / 2; named.mirror.add(mirror);
  const STOREY = 3.2, storeys = [0, 1, -1].map((k) => {       // the storey at the car, the one above and the one below
    const group = k ? named.hall.clone() : named.hall;
    if (k) scene.add(group);
    return { k, group };
  });

  const paths = new THREE.Group();
  scene.add(paths);
  let run, wanted, t = 0, playing = false, follow = true, scrubbing = false, dragging = false, onScreen = true, queued = 0, last = 0, box;

  const wake = () => { if (!queued && run && onScreen && !document.hidden) queued = requestAnimationFrame(frame); };
  const setPlaying = (on) => { playing = on; put("play", on ? "Pause" : "Play"); wake(); };
  const setFollow = (on) => { follow = on; controls.enableZoom = !on; $("follow").setAttribute("aria-pressed", on); wake(); };

  function frame(now) {
    queued = 0;
    if (playing && !scrubbing) t += Math.min(.1, (now - last) / 1000);
    if (t > run.end) t = playing ? 0 : run.end;
    last = now;
    draw();
    if (playing) wake();
  }

  function pose(q) {
    for (const { group, pos, quat: [w, x, y, z], joints } of jointed) {
      group.position.set(...pos); group.quaternion.set(x, y, z, w);
      for (const j of joints) {
        axis.set(...j.axis);
        if (j.type === "slide") group.position.addScaledVector(axis.applyQuaternion(group.quaternion), q[j.q]);
        else group.quaternion.multiply(spin.setFromAxisAngle(axis, q[j.q]));
      }
    }
  }

  function aimCamera() {
    const i = run.shots.findLastIndex(([start]) => start <= t), [start, to, seconds] = run.shots[i], from = run.shots[Math.max(0, i - 1)][1];
    const u = calm ? 1 : smooth((t - start) / seconds), at = (n) => new THREE.Vector3(...VIEWS[from][n]).lerp(new THREE.Vector3(...VIEWS[to][n]), u);
    eye.position.copy(at(0)); controls.target.copy(at(1));
    if (from === "hall" && to === "cabin" || from === "cabin" && to === "hall") eye.position.z += 2.6 * Math.sin(Math.PI * u);
    eye.lookAt(controls.target);
  }

  function drawMarks(door, floor) {
    const { w, h, ratio } = box, pen = $("marks").getContext("2d"), y = lens.position.y, { steps, call, goal } = run;
    pen.setTransform(ratio, 0, 0, ratio, 0, 0); pen.clearRect(0, 0, w, h);
    pen.font = `${w < 240 ? 9 : 11}px ${getComputedStyle(document.body).fontFamily}`; pen.textBaseline = "middle"; pen.lineWidth = 2; pen.lineJoin = "round";
    const list = [];
    if (y < -.05) list.push(["door", `DOOR ${door.toUpperCase()}`, DOOR[door]], ["display", `FLOOR ${floor.toUpperCase()}`, CYAN], t < steps.fold && [call, `BUTTON ${call.toUpperCase()}`, PINK]);
    if (y > .19) list.push(["door_in", `DOOR ${door.toUpperCase()}`, DOOR[door]], ["display_in", `FLOOR ${floor.toUpperCase()}`, CYAN], t < steps.fold2 && [goal, `BUTTON ${goal.toUpperCase()}`, PINK]);
    for (const [name, tag, color] of list.filter(Boolean)) {
      const poly = project(data.marks[name], lens, w, h), xs = poly.map((p) => p[0]), ys = poly.map((p) => p[1]), left = Math.min(...xs), top = Math.min(...ys);
      if (poly.length < 3 || Math.max(...xs) - left < 2 || Math.max(...ys) - top < 2) continue;
      pen.beginPath(); poly.forEach((p) => pen.lineTo(...p)); pen.closePath();
      pen.fillStyle = pen.strokeStyle = color;
      pen.globalAlpha = .2; pen.fill(); pen.globalAlpha = 1; pen.stroke();
      const tall = w < 240 ? 13 : 16, wide = pen.measureText(tag).width + 8, x = Math.min(Math.max(left, 0), w - wide), up = Math.max(0, name.startsWith("door") ? top : top - tall);
      pen.fillRect(x, up, wide, tall); pen.fillStyle = "#000"; pen.fillText(tag, x + 4, up + tall / 2 + .5);
    }
  }

  function draw() {
    const { steps, events, call, goal } = run, q = sample(run, t);
    const within = (from, to) => t >= from && t < to, step = Object.keys(steps).findLast((s) => steps[s] <= t), gone = travel(t, events), near = Math.round(gone), floor = events.floors[near][1], up = call === "up" ? 1 : -1;
    const open = q[data.door] / data.door_open, door = open < .01 ? "closed" : open > .97 ? "open" : "moving", moving = within(events.call, events.arrive - .2);
    pose(q);
    for (const f of [...FLOORS, data.home]) named["floor_" + f].visible = f === floor;
    for (const d of ["up", "down"]) { named["sign_" + d].visible = d === call && moving; named["sign_" + d].position.z = t > events.leave && !calm ? up * .03 * ((t * 1.4) % 1 - .5) : 0; named["lit_" + d].visible = d === call && within(events.call, events.open); }
    for (const name in named) if (name.startsWith("lit_") && !/up|down/.test(name)) named[name].visible = name === "lit_" + goal && within(events.select, steps.arrive);

    put("step", CAPTION[step]);
    put("status", `Floor ${floor.toUpperCase()}, door ${door}`);
    put("clock", `${t.toFixed(1)} / ${run.end.toFixed(1)} s`);
    if (!scrubbing) $("time").value = t;
    $("time").setAttribute("aria-valuetext", `${t.toFixed(1)} seconds, ${CAPTION[step]}`);

    if (follow) aimCamera();
    const lookIn = q[data.base[1]] > -.35 && (eye.position.y > 0 || eye.position.z > 3.2);
    named.cut.visible = named.mirror.visible = !lookIn; paths.visible = true;
    const shaft = eye.position.y > .1;      // from the shaft side the car stands still and the storeys pass by
    for (const { k, group } of storeys) {
      group.position.z = shaft ? (k + (near - gone) * up) * STOREY : 0;
      group.visible = !k || shaft && (k < 0 || eye.position.z < 3);
    }
    for (const { group, from, to, update } of run.legs) {
      const shown = calm ? +within(from, to) : smooth((t - from) / .5) * smooth((to - t) / .4);
      group.visible = shown > 0;
      if (shown) { group.traverse((o) => { if (o.material) o.material.opacity = o.material.userData.opacity * shown; }); update?.(t, eye); }
    }
    renderer.shadowMap.needsUpdate = true;
    renderer.setScissorTest(false); renderer.setViewport(0, 0, box.W, box.H); renderer.render(scene, eye);

    const wrist = within(steps.detect, steps.fold) || within(steps.aim, steps.fold2) || within(steps.ride, steps.arrive), site = data.cameras[wrist ? "wrist" : "front"], [w, x, y, z] = site.quat, frameOf = bodies[site.body].group;
    lens.position.set(...site.pos).applyMatrix4(frameOf.matrixWorld);
    lens.lookAt(new THREE.Vector3(1, 0, 0).applyQuaternion(new THREE.Quaternion(x, y, z, w)).add(axis.set(...site.pos)).applyMatrix4(frameOf.matrixWorld));
    named.cut.visible = named.mirror.visible = true; paths.visible = false;
    renderer.setScissorTest(true); renderer.setViewport(box.x, box.y, box.w, box.h); renderer.setScissor(box.x, box.y, box.w, box.h); renderer.render(scene, lens);
    put("lens", `Robot view, ${wrist ? "wrist" : "front"} camera`);
    drawMarks(door, floor);
  }

  function resize() {
    const s = $("stage"), i = $("inset"), ratio = Math.min(devicePixelRatio, 2), W = s.clientWidth, H = s.clientHeight, w = $("marks").clientWidth, h = $("marks").clientHeight;
    if (!W || !H) return;
    box = { W, H, w, h, ratio, x: i.offsetLeft + 1, y: H - i.offsetTop - 1 - h };
    renderer.setPixelRatio(ratio); renderer.setSize(W, H, false);
    Object.assign($("marks"), { width: w * ratio, height: h * ratio });
    eye.aspect = W / H; eye.fov = THREE.MathUtils.radToDeg(2 * Math.atan(.344 * Math.max(1, 1.35 / eye.aspect))); eye.updateProjectionMatrix();
    lens.aspect = w / h; lens.updateProjectionMatrix();
    wake();
  }

  async function load(goal, at = 0, play = !calm) {
    wanted = goal;
    for (const b of $("floors").querySelectorAll("button")) b.setAttribute("aria-pressed", b.value === goal);
    try {
      const info = data.runs[goal], frames = new Float32Array(await (await get(`runs/${goal}.bin`)).arrayBuffer()), s = info.steps;
      if (frames.length !== info.frames * data.nq) throw new Error(`runs/${goal}.bin has ${frames.length} values`);
      if (wanted !== goal) return;
      paths.traverse((o) => { o.geometry?.dispose(); o.material?.dispose(); }); paths.clear();
      const shots = [[0, "start", 1], [s.navigate + 1.2, "hall", 3.2], [s.detect - .6, "call", 1.8], [s.turn_away - .3, "hall", 2], [s.board + .8, "cabin", 2.8], [s.aim, "keys", 1.6], [s.fold2, "cabin", 1.6], [s.exit + .2, "hall", 2.8]];
      const next = { ...info, frames, shots, count: info.frames, nq: data.nq, fps: data.fps, end: (info.frames - 1) / data.fps };
      const over = (a, b, get) => Array.from({ length: Math.ceil((s[b] - s[a]) * data.fps) + 1 }, (_, i) => get(sample(next, s[a] + i / data.fps)));
      const floorOf = (q) => [q[data.base[0]], q[data.base[1]]], tipOf = (q) => { pose(q); scene.updateMatrixWorld(); return new THREE.Vector3().setFromMatrixPosition(bodies[data.tip].group.matrixWorld).toArray(); };
      next.legs = [
        floorPath(over("navigate", "read", floorOf), s.navigate - .5, s.read + .6), floorPath(over("approach", "detect", floorOf), s.approach - .7, s.detect + .3),
        floorPath(over("reposition", "wait", floorOf), s.turn_away, s.wait + .3), floorPath(over("board", "turn", floorOf), info.events.open, s.turn), floorPath(over("exit", "end", floorOf), s.arrive, s.end + .5),
        toolPath(over("reach", "hold", tipOf), s.reach, data.fps, s.detect + .5, s.hold), toolPath(over("reach2", "hold2", tipOf), s.reach2, data.fps, s.detect2 + .4, s.hold2),
      ];
      paths.add(...next.legs.map((leg) => leg.group));
      run = next;
      t = Math.min(Math.max(at, 0), run.end); $("time").max = run.end; $("inset").hidden = $("now").hidden = false;
      say(""); resize(); setPlaying(play);
    } catch (e) {
      console.warn(e);
      if (wanted !== goal) return;
      setPlaying(false); say(`The trip to floor ${goal.toUpperCase()} could not be loaded. Please choose the floor again.`);
    }
  }

  for (const f of FLOORS) {
    const b = Object.assign(document.createElement("button"), { type: "button", value: f, textContent: f.toUpperCase(), onclick: () => load(f) });
    b.setAttribute("aria-label", `Floor ${f.toUpperCase()}`);
    $("floors").append(b);
  }
  $("play").onclick = () => setPlaying(!playing);
  $("follow").onclick = () => setFollow(!follow);
  $("time").oninput = () => { scrubbing = true; t = +$("time").value; wake(); };
  $("time").onchange = $("time").onpointerup = $("time").onpointercancel = () => { scrubbing = false; };
  $("view").addEventListener("keydown", (e) => { if (e.key.startsWith("Arrow")) setFollow(false); });
  controls.listenToKeyEvents($("view"));
  controls.addEventListener("start", () => { dragging = true; });
  controls.addEventListener("end", () => { dragging = false; });
  controls.addEventListener("change", () => { if (dragging && follow) setFollow(false); wake(); });
  $("view").addEventListener("webglcontextrestored", wake);
  document.addEventListener("visibilitychange", wake);
  new IntersectionObserver((list) => { onScreen = list.at(-1).isIntersecting; wake(); }).observe($("stage"));
  new ResizeObserver(resize).observe($("stage"));
  await load(FLOORS.includes(query.get("floor")) ? query.get("floor") : "4", parseFloat(query.get("t")) || 0, !calm && query.get("play") !== "0");
}

main().catch((e) => { console.warn(e); stop("The simulation could not be loaded. Please reload the page."); });
