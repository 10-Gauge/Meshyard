// The 3D model viewer, shared by the browser page (app.js) and the desktop app's
// viewer pane (viewer.html).
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { record } from "./mp4.js";

export function createViewer(el, { onMessage, onPicture, onSaved } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  // past 2x a 4K screen pays four times the pixels for no visible gain
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // film-style tone mapping: bright panels roll off instead of clipping to white
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 0.85;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  // nothing in the scene moves: work the shadows out once per model, not every frame
  renderer.shadowMap.autoUpdate = false;
  el.prepend(renderer.domElement);
  const scene = new THREE.Scene();
  // a soft studio around the model for reflections: without one, metal and glass have
  // nothing to reflect and render flat grey or black
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(studio(), 0.04).texture;
  const camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100000);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 0.5));
  const sun = new THREE.DirectionalLight(0xfff4e8, 2.4);
  sun.position.set(3, 5, 4);
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.bias = -0.0005;
  sun.shadow.normalBias = 0.02;
  scene.add(sun, sun.target);
  // the shadow the model casts on the floor; no floor of its own
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ opacity: 0.28 }));
  floor.rotation.x = -Math.PI / 2;
  floor.receiveShadow = true;
  floor.visible = false;
  scene.add(floor);
  let gridColors = [0x888888, 0x555555];
  let grid = new THREE.GridHelper(10, 10, ...gridColors);
  scene.add(grid);
  // the cutaway cuts only the model's own materials, so the grid and floor stay whole
  renderer.localClippingEnabled = true;
  let current = null, shown = {}, face = 1, gridSize = 10, gridDivs = 10, home = null, loadSeq = 0, loading = false;
  camera.position.set(7, 4.5, 8.5);  // until a model frames the view
  controls.target.set(0, 0.5, 0);

  function resize() {
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(() => { resize(); redraw(); }).observe(el);
  // Draw only when something changed (the camera moving, a model arriving): a still
  // view costs nothing, and the app stays responsive while it sits there.
  let dirty = true, filming = false;
  const redraw = () => { dirty = true; };
  controls.addEventListener("change", redraw);
  (function loop() {
    requestAnimationFrame(loop);
    if (controls.update()) dirty = true;  // still easing after a drag
    if (!dirty || filming) return;
    dirty = false;
    renderer.render(scene, camera);
  })();

  // Which graphics card draws the view. Edge and WebView2 drop to software drawing when
  // they distrust the driver, which makes the viewer crawl on any card: say so under the
  // model's size.
  const gpu = gpuName(renderer);
  const gpuNote = /swiftshader|basic render|llvmpipe|software/i.test(gpu)
    ? `\nDrawing without the graphics card (${gpu}), so the view will be slow. Updating the graphics driver usually fixes this.`
    : "";
  const message = (text, corner = false) => onMessage && onMessage(corner ? text + gpuNote : text, corner);

  function setGrid(size, divs) {
    scene.remove(grid);
    gridSize = size; gridDivs = divs;
    grid = new THREE.GridHelper(size, divs, ...gridColors);
    scene.add(grid);
    redraw();
  }

  function clear() {
    loadSeq++;
    if (current) { scene.remove(current); current = null; }
    loading = false; pendingPeg = null; peg = null;
    modelSize = null; drawSizes(); applyCut();
    renderer.shadowMap.needsUpdate = true;  // or the model's shadow stays behind
    redraw();
  }

  function resetView() {
    if (!home) return;
    camera.position.copy(home.pos);
    controls.target.copy(home.target);
    redraw();
  }

  // A loaded file made ready to draw: {root, box}, or null when there is nothing to see in it.
  function prepare(gltf) {
    let root = gltf.scene;
    // Ships carry their in-game light fixtures (77 on a Gladius, 5000+ on an Idris). three.js
    // compiles every light into every material's shader, which stalls or fails and leaves only
    // the grid on screen, so drop them and rely on the viewer's own lighting.
    const lights = [];
    let meshes = 0;
    // COLOR_0 holds the game's tint/wear masks, not paint; drawn as color it turns ships purple.
    // Game meshes are full of one-sided panels (the Alpha Wolf's nozzle petals face inward):
    // seen from behind they vanish, so draw both sides.
    root.traverse((o) => {
      if (o.isLight) lights.push(o);
      if (o.isMesh) meshes++;
      // light flare cards ("aegs_gladius_wingfinleft_decalglow"): in the game they're soft
      // glows around the lamps; here they're opaque slivers, some floating off the hull
      if (o.isMesh && (FLARE.test(o.name) || [].concat(o.material).every(blank))) o.visible = false;
      for (const m of o.isMesh ? [].concat(o.material) : []) {
        if (m.vertexColors) { m.vertexColors = false; m.needsUpdate = true; }
        if (m.side !== THREE.DoubleSide) { m.side = THREE.DoubleSide; m.needsUpdate = true; }
        // see-through two-sided parts are otherwise drawn twice (back faces, then front)
        if (m.transparent) m.forceSinglePass = true;
        tune(m);
        // a map on the second uv set of a part that has none fails to compile
        const g = o.geometry;
        if (!g.attributes.uv1 && g.attributes.uv && ["aoMap", "lightMap", "map", "normalMap", "emissiveMap"].some((k) => m[k] && m[k].channel === 1))
          g.setAttribute("uv1", g.attributes.uv);
      }
    });
    for (const l of lights) l.removeFromParent();
    root.updateMatrixWorld(true);
    bakeSkins(root);
    // measured part by part, before the parts are merged, so stray bits can be left out
    const box = tightBox(root);
    if (box.isEmpty()) return null;
    tintGlass(root);
    // A ship is thousands of separate parts (26,000 on a Carrack), one draw call each:
    // big ships crawled. Parts that share a material become one mesh.
    if (meshes > MERGE_MIN_MESHES) root = mergeByMaterial(root);
    root.traverse((o) => { if (o.isMesh) { o.castShadow = ![].concat(o.material).some((m) => m.userData.emblem); o.receiveShadow = true; } });
    return { root, box };
  }

  // about: what it is, for its picture in the list and the names of saved pictures:
  // {record, paint, name, channel, picture, vehicle}; picture: take one for the list;
  // vehicle: its nose points away from where a figure faces, so look from the other side
  function show(url, about = null, tries = 3) {
    const seq = ++loadSeq;
    loading = true; pendingPeg = null;
    message("Loading model…");
    new GLTFLoader().load(url, (gltf) => {
      if (seq !== loadSeq) return;  // a newer request replaced this one
      loading = false;
      if (current) scene.remove(current);
      current = null;
      const ready = prepare(gltf);
      if (!ready) { message("The exported model has no visible geometry."); return; }
      const box = ready.box;
      current = ready.root;
      shown = about || {};
      face = shown.vehicle ? -1 : 1;
      scene.add(current);
      const size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
      floorY = box.min.y;
      peg = null;
      modelSize = size;
      const r = Math.max(size.x, size.y, size.z) || 1;
      current.position.sub(new THREE.Vector3(center.x, box.min.y, center.z));
      restPos = current.position.clone();
      lastPeg = null;
      const step = Math.pow(10, Math.floor(Math.log10(r)));
      setGrid(Math.ceil(r * 1.5 / step) * step, Math.ceil(r * 1.5 / step));
      camera.position.set(r * 1.1, r * 0.7, r * 1.3 * face);
      controls.target.set(0, size.y / 2, 0);
      home = { pos: camera.position.clone(), target: controls.target.clone() };
      camera.near = r / 1000; camera.far = r * 100; camera.updateProjectionMatrix();
      // sun and its shadow box sized to the model (it sits on the floor at y = 0)
      sun.position.set(r * 0.6, r * 1.6, r * 0.9 * face);
      sun.target.position.set(0, size.y / 2, 0);
      Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: r * 0.1, far: r * 4 });
      sun.shadow.camera.updateProjectionMatrix();
      sun.castShadow = true;
      floor.scale.set(r * 3, r * 3, 1);
      floor.visible = true;
      renderer.shadowMap.needsUpdate = true;
      applyCut();
      redraw();
      sayResult();
      if (shown.picture && shown.record) listPicture();
      if (sizing.on) drawSizes(true);
      if (pendingPeg) { const p = pendingPeg; pendingPeg = null; setPeg(p); }
    }, (p) => { if (seq === loadSeq && p.total) message(`Downloading model… ${Math.round(100 * p.loaded / p.total)}%`); },
    (err) => {
      if (seq !== loadSeq) return;
      // a lost connection to the engine (no answer at all, unlike a missing file): ask again
      if (tries > 1 && !err.response && err instanceof TypeError) {
        setTimeout(() => {
          if (seq !== loadSeq) return;
          const p = pendingPeg;
          show(url, about, tries - 1);
          pendingPeg = p;
        }, 500);
        return;
      }
      loading = false;
      message("Could not load model: " + (err.message || err));
    });
  }

  // The cutaway: the model sliced open along one direction, to look inside. at is how far
  // along the model the cut is (0 to 1), flip shows the other half.
  let modelSize = null;
  const cut = { on: false, axis: "side", at: 0.5, flip: false };
  const cutPlane = new THREE.Plane();
  // it shines from the eye into the open half, which the hull keeps dark otherwise
  const cutLight = new THREE.DirectionalLight(0xffffff, 1.6);
  cutLight.visible = false;
  camera.add(cutLight, cutLight.target);
  cutLight.target.position.set(0, 0, -1);
  scene.add(camera);
  // direction through the model, where the model starts on it and how long it is
  const cutSpan = () => cut.axis === "front" ? [new THREE.Vector3(0, 0, 1), -modelSize.z / 2, modelSize.z]
    : cut.axis === "top" ? [new THREE.Vector3(0, 1, 0), 0, modelSize.y]
    : [new THREE.Vector3(1, 0, 0), -modelSize.x / 2, modelSize.x];
  const cutting = () => cut.on && !!modelSize && !standView;
  function applyCut() {
    const on = cutting(), planes = on ? [cutPlane] : null;
    if (on) {
      const [dir, start, length] = cutSpan(), where = start + length * cut.at;
      if (cut.flip) cutPlane.set(dir, -where); else cutPlane.set(dir.negate(), where);
    }
    cutLight.visible = on;
    if (current) current.traverse((o) => {
      for (const m of o.isMesh ? [].concat(o.material) : []) {
        if (!m.clippingPlanes === !planes) continue;
        m.clippingPlanes = planes;
        m.clipShadows = on;   // or the half that's gone still shades the inside
        m.needsUpdate = true;
      }
    });
    renderer.shadowMap.needsUpdate = true;
    drawCutBar();
    redraw();
  }
  function setCut(change) {
    const turned = ("on" in change && change.on) || "axis" in change || "flip" in change;
    Object.assign(cut, change);
    if ("axis" in change) cut.at = 0.5;
    applyCut();
    if (cutting() && turned) {   // look into the cut
      const r = Math.max(modelSize.x, modelSize.y, modelSize.z), side = cut.flip ? -1 : 1;
      const from = { side: [1.45 * side, 0.3, 0.25], front: [0.35, 0.3, 1.45 * side], top: [0.3, 1.45 * side, 0.6] }[cut.axis];
      controls.target.set(0, modelSize.y / 2, 0);
      camera.position.set(...from).multiplyScalar(r).add(controls.target);
      controls.update();
    } else if ("on" in change && !change.on) resetView();
  }

  const bar = document.createElement("div");
  bar.className = "cutbar";
  if (!document.getElementById("cutbar-style"))
    document.head.append(Object.assign(document.createElement("style"), { id: "cutbar-style", textContent: CUTBAR_STYLE }));
  const button = (text, tip, act) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = text; b.title = tip; b.onclick = act;
    return b;
  };
  const cutOpen = button("Cutaway", "Slice the model open and look inside", () => setCut({ on: !cut.on }));
  const cutAxes = Object.entries({ side: ["Side", "Cut from the left to the right"], front: ["Front", "Cut from the nose to the tail"],
    top: ["Top", "Cut from the roof down, deck by deck"] }).map(([k, [text, tip]]) => {
    const b = button(text, tip, () => setCut({ axis: k }));
    b.dataset.axis = k;
    return b;
  });
  const cutAt = Object.assign(document.createElement("input"), { type: "range", min: 2, max: 98, step: 0.5, title: "Where to cut" });
  cutAt.setAttribute("aria-label", "Where to cut");
  cutAt.oninput = () => setCut({ at: cutAt.value / 100 });
  const cutText = document.createElement("span");
  const cutFlip = button("Flip", "Show the other half", () => setCut({ flip: !cut.flip }));
  const sizeOpen = button("Size", "See how big it is, next to a person or another ship", () => setSizing({ on: !sizing.on }));
  const sizePerson = button("Person", "Stand a 1.8 m person next to it", () => setSizing({ person: !sizing.person }));
  const sizeGo = button("Go to person", "Look at it from where the person stands", lookFromPerson);
  const sizeFind = Object.assign(document.createElement("input"), { type: "search", placeholder: "Next to another ship…", autocomplete: "off" });
  sizeFind.setAttribute("aria-label", "Put another ship next to it");
  const sizeList = Object.assign(document.createElement("div"), { className: "sizelist", hidden: true });
  const filmOpen = button("Picture", "Save a picture or a turntable video", () => { film.on = !film.on; drawCutBar(); });
  const filmSave = button("Save picture", "A 4K picture of the view as it is now", savePicture);
  const filmTurn = button("Turntable video", "A smooth video of the model turning once around", () => saveTurntable());
  const filmBack = document.createElement("select");
  filmBack.title = "What's behind the model";
  for (const [k, t] of [["clear", "No background"], ["dark", "Dark"], ["white", "White"], ["green", "Green screen"]])
    filmBack.append(Object.assign(document.createElement("option"), { value: k, textContent: t }));
  filmBack.setAttribute("aria-label", "Background");
  const tabs = document.createElement("div"), sizeRow = document.createElement("div"), filmRow = document.createElement("div"),
    cutRow = document.createElement("div");
  tabs.append(cutOpen, sizeOpen, filmOpen);
  cutRow.append(...cutAxes, cutAt, cutText, cutFlip);
  sizeRow.append(sizePerson, sizeGo, sizeFind, sizeList);
  filmRow.append(filmSave, filmTurn, filmBack);
  bar.append(tabs, cutRow, sizeRow, filmRow);
  el.append(bar);
  function drawCutBar() {
    bar.hidden = !modelSize || standView;
    const on = cutting();
    cutRow.hidden = !on; sizeRow.hidden = !sizing.on; filmRow.hidden = !film.on;
    sizeOpen.setAttribute("aria-pressed", sizing.on);
    filmOpen.setAttribute("aria-pressed", film.on);
    sizePerson.setAttribute("aria-pressed", sizing.person);
    sizeGo.hidden = !sizing.person;
    cutOpen.setAttribute("aria-pressed", on);
    cutFlip.setAttribute("aria-pressed", cut.flip);
    for (const b of cutAxes) b.setAttribute("aria-pressed", b.dataset.axis === cut.axis);
    if (!on) return;
    cutAt.value = cut.at * 100;
    cutText.textContent = `${(cutSpan()[2] * cut.at).toFixed(1)} m`;
  }

  // ---------- size ----------
  // The model next to a person and another ship, with its measures drawn along the floor.
  const sizing = { on: false, person: true, other: null };
  const film = { on: false };
  let sizes = null;
  const LINE = 0x4cc2ff;
  function sayResult() {
    if (!modelSize) return;
    const say = (v) => `${v.x.toFixed(1)} × ${v.y.toFixed(1)} × ${v.z.toFixed(1)} m`;
    const o = sizing.on && sizing.other;
    message((o ? `${shown.name || "This one"}: ` : "") + say(modelSize) + (o && o.size ? `\n${o.name}: ${say(o.size)}` : ""), true);
  }
  function setSizing(change) {
    Object.assign(sizing, change);
    drawSizes("on" in change || "other" in change);
    sayResult();
    drawCutBar();
  }
  function measure(from, to, label, height) {
    const g = new THREE.Group(), dir = to.clone().sub(from), mid = from.clone().add(to).multiplyScalar(0.5);
    const across = new THREE.Vector3(0, 1, 0).cross(dir).normalize().multiplyScalar(height * 0.6);
    if (across.lengthSq() < 1e-9) across.set(height * 0.6, 0, 0);
    const pts = [from, to, from.clone().add(across), from.clone().sub(across), to.clone().add(across), to.clone().sub(across)];
    g.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: LINE })));
    const t = tag(label);
    t.position.copy(mid).add(new THREE.Vector3(0, height * 0.9, 0));
    g.add(t);
    return g;
  }
  function drawSizes(reframe = false) {
    if (sizes) { sizes.removeFromParent(); sizes = null; }
    if (!sizing.on || !modelSize || standView) {
      if (reframe && home) { frameOn([0, modelSize ? modelSize.y / 2 : 0, 0], null); }
      renderer.shadowMap.needsUpdate = true;
      redraw();
      return;
    }
    sizes = new THREE.Group();
    const s = modelSize, r = Math.max(s.x, s.y, s.z), h = r * 0.035, off = r * 0.06, v = (x, y, z) => new THREE.Vector3(x, y, z);
    sizes.add(measure(v(s.x / 2 + off, 0.01, -s.z / 2), v(s.x / 2 + off, 0.01, s.z / 2), `${s.z.toFixed(1)} m`, h),
      measure(v(-s.x / 2, 0.01, face * (s.z / 2 + off)), v(s.x / 2, 0.01, face * (s.z / 2 + off)), `${s.x.toFixed(1)} m`, h),
      measure(v(s.x / 2 + off, 0, -face * (s.z / 2 + off)), v(s.x / 2 + off, s.y, -face * (s.z / 2 + off)), `${s.y.toFixed(1)} m`, h));
    if (sizing.person) {
      const p = person();
      p.position.copy(personAt());
      sizes.add(p);
      if (r > 12) { const t = tag("1.8 m"); t.position.copy(p.position).add(v(0, 1.8 + h * 0.6, 0)); sizes.add(t); }
    }
    let width = s.x / 2, left = -s.x / 2 - off;
    const o = sizing.other;
    if (o && o.root) {
      o.root.position.set(o.rest.x - left0(), o.rest.y, o.rest.z);
      sizes.add(o.root);
      const t = tag(`${o.name}, ${o.size.z.toFixed(1)} m`);
      t.position.set(-left0(), o.size.y + h * 1.5, 0);
      sizes.add(t);
      left = -left0() - o.size.x / 2;
      width = Math.max(width, -left);
    }
    scene.add(sizes);
    if (reframe) frameOn([(s.x / 2 + off + left) / 2, s.y / 2, 0], o && o.root ? o.size : null, s.x / 2 + off - left);
    renderer.shadowMap.needsUpdate = true;
    redraw();
  }
  // how far to the side the other ship stands, middle to middle
  const left0 = () => modelSize.x / 2 + sizing.other.size.x / 2 + Math.max(2, 0.08 * Math.max(modelSize.x, sizing.other.size.x));
  const personAt = () => new THREE.Vector3(modelSize.x * 0.28, 0, face * (modelSize.z / 2 + Math.min(3, 0.12 * modelSize.z) + 0.4));
  function frameOn(at, other, wide = 0) {
    const s = modelSize || new THREE.Vector3(1, 1, 1);
    const r = Math.max(s.x, s.y, s.z, wide, other ? other.z : 0);
    controls.target.set(...at);
    camera.position.set(r * (wide ? 0.55 : 1.1), r * 0.7, r * 1.3 * face).add(wide ? new THREE.Vector3(at[0], 0, 0) : new THREE.Vector3());
    camera.near = r / 1000; camera.far = r * 100; camera.updateProjectionMatrix();
    Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: r * 0.1, far: r * 4 });
    sun.shadow.camera.updateProjectionMatrix();
    sun.position.set(r * 0.6 + at[0], r * 1.6, r * 0.9 * face); sun.target.position.set(at[0], s.y / 2, 0);
    const step = Math.pow(10, Math.floor(Math.log10(r)));
    setGrid(Math.ceil(r * 1.5 / step) * step * (other ? 2 : 1), Math.ceil(r * 1.5 / step) * (other ? 2 : 1));
    floor.scale.set(r * 4, r * 4, 1);
    home = { pos: camera.position.clone(), target: controls.target.clone() };
  }
  // from behind the person's shoulder, up at the model
  function lookFromPerson() {
    if (!modelSize) return;
    const p = personAt(), back = Math.max(4, Math.min(11, modelSize.z * 0.3));
    controls.target.set(p.x * 0.7, Math.max(1.3, Math.min(modelSize.y * 0.3, 3.2)), p.z - face);
    camera.position.set(p.x + back * 0.3, 2, p.z + back * face);
    camera.near = 0.05; camera.updateProjectionMatrix();
    redraw();
  }

  const api = async (path, body) => {
    const r = await fetch(path, body === undefined ? undefined : { method: "POST", body: body instanceof Blob ? body : JSON.stringify(body) });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.statusText);
    return d;
  };
  let findSeq = 0;
  sizeFind.oninput = async () => {
    const seq = ++findSeq, q = sizeFind.value.trim();
    if (!q) { sizeList.hidden = true; if (sizing.other) setSizing({ other: null }); return; }
    await new Promise((r) => setTimeout(r, 180));
    if (seq !== findSeq) return;
    try {
      const d = await api(`/api/browse?${new URLSearchParams({ channel: shown.channel || "", q, limit: 40 })}`);
      if (seq !== findSeq) return;
      const rows = d.items.filter((i) => i.group === "ships" || i.group === "ground").slice(0, 8);
      sizeList.replaceChildren(...rows.map((i) => button(i.name + (i.tag ? ` (${i.tag})` : ""), i.maker, () => addOther(i))));
      sizeList.hidden = !rows.length;
    } catch { sizeList.hidden = true; }
  };
  async function addOther(item) {
    sizeList.hidden = true;
    sizeFind.value = item.name;
    const seq = ++findSeq, late = () => seq !== findSeq || !modelSize;
    try {
      message(`Getting ${item.name}…`, true);
      const { job } = await api("/api/model", { channel: shown.channel, id: item.id, variant: "preview" });
      let j;
      do { await new Promise((r) => setTimeout(r, 500)); j = await api(`/api/jobs/${job}`); } while (j.state === "running" && !late());
      if (late()) return;
      if (j.state !== "done") throw new Error(j.error);
      const gltf = await new GLTFLoader().loadAsync(j.result.url);
      if (late()) return;
      const got = prepare(gltf);
      if (!got) throw new Error("it has no visible geometry");
      const size = got.box.getSize(new THREE.Vector3()), c = got.box.getCenter(new THREE.Vector3());
      const rest = got.root.position.clone().sub(new THREE.Vector3(c.x, got.box.min.y, c.z));
      setSizing({ on: true, other: { root: got.root, size, rest, name: item.name } });
    } catch (e) { if (!late()) message(`Couldn't put ${item.name} next to it: ${e.message}`, true); }
  }

  // ---------- pictures ----------
  const BACKS = { dark: 0x17191d, white: 0xffffff, green: 0x00b140 };
  // Draw the scene w by h pixels, whatever the window's size, and hand the canvas to take().
  function drawAt(w, h, cam, take, { back = "clear", bare = false } = {}) {
    const was = { ratio: renderer.getPixelRatio(), back: scene.background };
    grid.visible = false;
    if (bare && sizes) sizes.visible = false;
    renderer.setPixelRatio(1);
    renderer.setSize(w, h, false);
    scene.background = back in BACKS ? new THREE.Color(BACKS[back]) : null;
    try {
      renderer.render(scene, cam);
      return take(renderer.domElement);
    } finally {
      scene.background = was.back;
      grid.visible = true;
      if (sizes) sizes.visible = true;
      renderer.setPixelRatio(was.ratio);
      resize();
      renderer.render(scene, camera);
    }
  }
  // A camera that looks at the model from dir and fills the picture with it.
  function fitted(dir, aspect, margin = 1.06) {
    const cam = new THREE.PerspectiveCamera(30, aspect, 0.1, 1000), s = modelSize, d = dir.clone().normalize();
    const mid = new THREE.Vector3(0, s.y / 2, 0), right = new THREE.Vector3(0, 1, 0).cross(d).normalize(), up = d.clone().cross(right);
    const t = Math.tan(THREE.MathUtils.degToRad(15));
    let far = 0;
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) {
      const c = new THREE.Vector3(x * s.x / 2, y * s.y / 2, z * s.z / 2);
      far = Math.max(far, c.dot(d) + Math.max(Math.abs(c.dot(up)) / t, Math.abs(c.dot(right)) / (t * aspect)) * margin);
    }
    cam.position.copy(mid).addScaledVector(d, far);
    cam.near = far / 100; cam.far = far * 10;
    cam.lookAt(mid);
    cam.updateProjectionMatrix();
    return cam;
  }
  // the small picture the list and the paint strip show from now on
  async function listPicture() {
    const about = shown;
    try {
      const data = drawAt(448 * 3, 280 * 3, fitted(new THREE.Vector3(0.95, 0.5, 1.15 * face), 1.6, 0.8), (c) => {
        // drawn three times as large and shrunk, or fine panel lines turn into specks
        const small = Object.assign(document.createElement("canvas"), { width: 448, height: 280 }), g = small.getContext("2d");
        g.imageSmoothingQuality = "high";
        g.drawImage(c, 0, 0, 448, 280);
        return small.toDataURL("image/png");   // the Windows app shows WebP only with an extra from the store
      }, { bare: true });
      const { url } = await api("/api/picture", { record: about.record, paint: about.paint || "", data });
      if (onPicture) onPicture({ record: about.record, paint: about.paint || "", url });
    } catch { /* the list does without */ }
  }
  const fileName = (more = "") => [shown.name || "model", shown.paintName, more].filter(Boolean).join(" ");
  async function savePicture() {
    if (!modelSize) return;
    const aspect = el.clientWidth / Math.max(el.clientHeight, 1), w = aspect >= 1 ? 3840 : Math.round(3840 * aspect), h = Math.round(w / aspect);
    const cam = camera.clone();
    try {
      const blob = await drawAt(w, h, cam, (c) => new Promise((r) => c.toBlob(r, "image/png")), { back: filmBack.value });
      const { path, url } = await api(`/api/capture?${new URLSearchParams({ name: fileName(), ending: "png" })}`, blob);
      saved("Picture saved", path, url);
    } catch (e) { message("Couldn't save the picture: " + e.message, true); }
  }
  const saved = (title, path, url) => { message(`${title}: ${path}`, true); if (onSaved) onSaved({ title, path, url }); };
  async function saveTurntable(seconds = 10, h = 1080) {
    if (filming) { filming = false; return; }
    if (!modelSize) return;
    const w = h * 16 / 9, fps = 30, frames = Math.round(seconds * fps), aspect = w / h;
    // once around at the height the view has now, always far enough away to fit
    const look = camera.position.clone().sub(controls.target).normalize();
    const pitch = Math.min(Math.max(Math.asin(look.y), -0.2), 1.2), start = Math.atan2(look.x, look.z);
    const dir = (a) => new THREE.Vector3(Math.sin(a) * Math.cos(pitch), Math.sin(pitch), Math.cos(a) * Math.cos(pitch));
    let far = 0;
    for (let a = 0; a < 24; a++) far = Math.max(far, fitted(dir(a * Math.PI / 12), aspect, 0.9).position.distanceTo(new THREE.Vector3(0, modelSize.y / 2, 0)));
    const cam = fitted(dir(start), aspect), mid = new THREE.Vector3(0, modelSize.y / 2, 0);
    filming = true;
    filmTurn.textContent = "Stop";
    const was = renderer.getPixelRatio();
    grid.visible = false;
    if (sizes) sizes.visible = false;
    try {
      renderer.setPixelRatio(1);
      renderer.setSize(w, h, false);
      scene.background = new THREE.Color(BACKS[filmBack.value] ?? BACKS.dark);   // a video has no see-through
      const blob = await record(renderer.domElement, { fps, frames,
        draw(i) {
          cam.position.copy(mid).addScaledVector(dir(start + 2 * Math.PI * i / frames), far);
          cam.lookAt(mid);
          renderer.render(scene, cam);
        },
        step(share) { message(`Making the video… ${Math.round(100 * share)}%`, true); return filming && !!modelSize; } });
      if (!blob) { sayResult(); return; }
      const { path, url } = await api(`/api/capture?${new URLSearchParams({ name: fileName("turntable"), ending: "mp4" })}`, blob);
      saved("Video saved", path, url);
    } catch (e) { message("Couldn't make the video: " + e.message, true); }
    finally {
      filming = false;
      filmTurn.textContent = "Turntable video";
      scene.background = null;
      grid.visible = true;
      if (sizes) sizes.visible = true;
      renderer.setPixelRatio(was);
      resize(); redraw();
    }
  }

  // Where the print's stand peg will go (from /api/print/peg): the socket drawn in
  // orange through the hull, the post down to the floor in see-through blue. In the
  // stand view the whole stand is drawn as the export builds it (base, post, at the
  // stand height) and the ship is turned onto it, display angle and all.
  let peg = null, floorY = 0, pendingPeg = null, lastPeg = null, standView = false, restPos = null;
  const STAND_COLOR = 0x5d636b, FRONT_COLOR = 0xc9ced6;
  function setStandView(on) {
    const was = standView;
    standView = !!on;
    drawSizes();
    applyCut();
    if (!loading) setPeg(lastPeg);
    if (was && !standView) resetView();
  }
  function unturn() {
    if (!current || !restPos) return;
    current.quaternion.identity();
    current.position.copy(restPos);
    current.updateMatrixWorld(true);
  }
  function setPeg(p) {
    if (loading) { pendingPeg = p; return; }  // drawn once the model is in
    if (peg) { peg.removeFromParent(); peg = null; }
    lastPeg = p;
    unturn();
    if (!p || !p.top || !current) { redraw(); return; }
    if (standView && p.base && p.post_bottom) { drawStand(p); return; }
    peg = new THREE.Group();
    const up = new THREE.Vector3(...(p.down || [0, -1, 0])).negate().normalize();
    const along = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), up);
    for (const t of (p.tops || [p.top])) {   // none: a figure that stands on the base without pins
      const top = new THREE.Vector3(...t);
      const socket = new THREE.Mesh(new THREE.CylinderGeometry(p.peg_r, p.peg_r, p.depth, 32),
        new THREE.MeshBasicMaterial({ color: 0xff7a1a, transparent: true, opacity: 0.85, depthTest: false }));
      socket.quaternion.copy(along);
      socket.position.copy(top).addScaledVector(up, p.depth / 2);
      socket.renderOrder = 10;
      const ring = new THREE.Mesh(new THREE.TorusGeometry(p.peg_r * 1.6, p.peg_r * 0.18, 12, 48),
        new THREE.MeshBasicMaterial({ color: 0xff7a1a, depthTest: false }));
      ring.quaternion.copy(along).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(1, 0, 0), Math.PI / 2));
      ring.position.copy(top);
      ring.renderOrder = 11;
      peg.add(socket, ring);
      if (p.stand === "peg" || p.stand === "attached") {
        const h = Math.max(0, top.y - floorY);
        if (h > 0) {
          const post = new THREE.Mesh(new THREE.CylinderGeometry(p.post_r, p.post_r, h, 32),
            new THREE.MeshBasicMaterial({ color: 0x3aa0ff, transparent: true, opacity: 0.35, depthWrite: false }));
          post.position.set(top.x, top.y - h / 2, top.z);
          peg.add(post);
        }
      }
    }
    current.add(peg);
    redraw();
  }

  // The ship on its stand: base and post (model coordinates, so they turn with it), then
  // the ship turned so the post stands upright and the base sits on the floor.
  function drawStand(p) {
    peg = new THREE.Group();
    const v = (a) => new THREE.Vector3(...a);
    const top = v(p.top), bottom = v(p.post_bottom);
    const down = v(p.down).normalize(), up = down.clone().negate();
    const along = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), up);
    const mat = new THREE.MeshStandardMaterial({ color: STAND_COLOR, roughness: 0.55, metalness: 0.1 });
    const simple = new THREE.Group();   // stand-in until the real stand mesh arrives
    peg.add(simple);
    const tops = p.tops || [p.top];
    const bottoms = p.post_bottoms && p.post_bottoms.length ? p.post_bottoms : [p.post_bottom];
    tops.forEach((t, i) => {
      const tp = v(t), bt = v(bottoms[i] || p.post_bottom), postH = tp.distanceTo(bt);
      if (postH > 0) {
        const post = new THREE.Mesh(new THREE.CylinderGeometry(p.post_r, p.post_r, postH, 40), mat);
        post.quaternion.copy(along);
        post.position.copy(tp).add(bt).multiplyScalar(0.5);
        simple.add(post);
      }
    });
    let baseBottom;
    if (p.base.shape === "rect") {
      const c = p.base.corners.map(v);            // 4 bottom corners, then 4 top
      const sx = c[1].clone().sub(c[0]), sy = c[3].clone().sub(c[0]), sz = c[4].clone().sub(c[0]);
      const box = new THREE.Mesh(new THREE.BoxGeometry(sx.length(), sz.length(), sy.length()), mat);
      const basis = new THREE.Matrix4().makeBasis(sx.clone().normalize(), sz.clone().normalize(), sy.clone().normalize().negate());
      box.quaternion.setFromRotationMatrix(basis);
      box.position.copy(c[0]).add(c[6]).multiplyScalar(0.5);
      simple.add(box);
      baseBottom = c[0].clone().add(c[2]).multiplyScalar(0.5);
      // the front edge (where the name plate goes) in a lighter strip
      const fw = sx.length(), ft = sz.length(), strip = Math.max(sy.length() * 0.06, p.post_r * 0.5);
      const edge = new THREE.Mesh(new THREE.BoxGeometry(fw * 1.002, ft * 1.01, strip),
        new THREE.MeshStandardMaterial({ color: FRONT_COLOR, roughness: 0.5 }));
      edge.quaternion.copy(box.quaternion);
      edge.position.copy(c[0]).add(c[5]).multiplyScalar(0.5).addScaledVector(sy.clone().normalize(), strip / 2 - strip * 0.01);
      simple.add(edge);
    } else {
      const b = v(p.base.bottom), t = v(p.base.top);
      const disc = new THREE.Mesh(new THREE.CylinderGeometry(p.base.r, p.base.r * 1.02, b.distanceTo(t), 64), mat);
      disc.quaternion.copy(along);
      disc.position.copy(b).add(t).multiplyScalar(0.5);
      simple.add(disc);
      baseBottom = b;
      // a tab on the front edge
      if (p.axes) {
        const front = new THREE.Vector3(...p.axes.y).normalize().negate();
        const tab = new THREE.Mesh(new THREE.BoxGeometry(p.base.r * 0.5, b.distanceTo(t) * 1.04, p.base.r * 0.12),
          new THREE.MeshStandardMaterial({ color: FRONT_COLOR, roughness: 0.5 }));
        tab.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(
          up.clone().cross(front).normalize(), up, front));
        tab.position.copy(b).add(t).multiplyScalar(0.5).addScaledVector(front, p.base.r * 0.98);
        simple.add(tab);
      }
    }
    if (p.axes) {
      // "FRONT" on the floor in front of the base
      const front = new THREE.Vector3(...p.axes.y).normalize().negate();
      const span = p.base.shape === "rect" ? new THREE.Vector3(...p.base.corners[1]).distanceTo(new THREE.Vector3(...p.base.corners[0]))
                                           : p.base.r * 2;
      const label = textLabel("FRONT", span * 0.1);
      const reach = p.base.shape === "rect" ? new THREE.Vector3(...p.base.corners[3]).distanceTo(new THREE.Vector3(...p.base.corners[0])) / 2
                                            : p.base.r;
      // lying on the floor in front of the base, reading left to right from the front
      const upz = new THREE.Vector3(...p.axes.z).normalize(), right = new THREE.Vector3(...p.axes.x).normalize();
      label.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, front.clone().negate(), upz));
      label.position.copy(baseBottom).addScaledVector(front, reach + span * 0.1).addScaledVector(upz, span * 0.002);
      peg.add(label);
    }
    peg.traverse((o) => { if (o.isMesh && !o.material.map) { o.castShadow = true; o.receiveShadow = true; } });
    current.add(peg);
    if (p.stand_url) {
      // the stand as the export builds it: plate, lettering, logo and the picked colors
      const mine = peg;
      new GLTFLoader().load(p.stand_url, (gltf) => {
        if (peg !== mine) return;   // the settings changed meanwhile
        gltf.scene.traverse((o) => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });
        simple.removeFromParent();
        mine.add(gltf.scene);
        renderer.shadowMap.needsUpdate = true;
        redraw();
      });
    }
    // turn the ship onto the stand as printed and face the stand's front: the stand's
    // right (the nose side) to screen right, its up to screen up, its front toward you
    if (p.axes) {
      const ax = v(p.axes.x).normalize(), ay = v(p.axes.y).normalize(), az = v(p.axes.z).normalize();
      const toModel = new THREE.Matrix4().makeBasis(ax, az, ay.negate());
      current.quaternion.setFromRotationMatrix(toModel).invert();
    } else {
      current.quaternion.setFromUnitVectors(down, new THREE.Vector3(0, -1, 0));
    }
    current.position.set(0, 0, 0).sub(baseBottom.clone().applyQuaternion(current.quaternion));
    current.updateMatrixWorld(true);
    const tb = tightBox(current), ctr = tb.getCenter(new THREE.Vector3()), sz = tb.getSize(new THREE.Vector3());
    const r = Math.max(sz.x, sz.y, sz.z) || 1;
    controls.target.copy(ctr);
    if (p.axes) camera.position.set(ctr.x + r * 0.15, ctr.y + r * 0.35, ctr.z + r * 1.7);  // from the front, a little above
    controls.update();
    renderer.shadowMap.needsUpdate = true;
    redraw();
  }

  function setTheme(dark) {
    gridColors = dark ? [0x8a8f98, 0x4a4f58] : [0x9aa0a8, 0xcfd3d8];
    setGrid(gridSize, gridDivs);
  }

  renderer.domElement.addEventListener("dblclick", resetView);
  drawCutBar();
  return { show, clear, resetView, setTheme, message, setPeg, setStandView, setCut, setSizing, savePicture, saveTurntable, get loaded() { return !!current; } };
}

// A flat text label (stand view: which side is the front), height in model units.
// shared by the browser page and the desktop app's pane, which have style sheets of their own
const CUTBAR_STYLE = `
.cutbar { position: absolute; left: 50%; top: 10px; transform: translateX(-50%); display: flex; flex-direction: column; align-items: center; gap: 6px;
  color: #e6e6e6; font-size: 13px; white-space: nowrap; max-width: calc(100% - 20px); }
.cutbar > div { position: relative; display: flex; align-items: center; gap: 4px; padding: 4px; border-radius: 8px; background: #1c1f24e6; border: 1px solid #3a3f47; }
.cutbar[hidden], .cutbar [hidden] { display: none !important; }
.cutbar button { all: unset; box-sizing: border-box; padding: 5px 10px; border-radius: 5px; cursor: pointer; }
.cutbar button:hover { background: #ffffff14; }
.cutbar button:focus-visible { outline: 2px solid #4cc2ff; }
.cutbar button[aria-pressed="true"] { background: #ffffff24; color: #fff; }
.cutbar input[type="range"] { width: clamp(70px, 18vw, 180px); margin: 0 6px; accent-color: #4cc2ff; }
.cutbar input[type="search"], .cutbar select { background: #2a2e35; color: inherit; border: 1px solid #4a4f58; border-radius: 5px; padding: 4px 8px; font: inherit; width: 170px; }
.cutbar select { width: auto; }
.cutbar span { min-width: 48px; font-variant-numeric: tabular-nums; }
.cutbar .sizelist { position: absolute; right: 0; top: calc(100% + 4px); display: flex; flex-direction: column; align-items: stretch; z-index: 5;
  width: 260px; padding: 4px; border-radius: 8px; background: #1c1f24; border: 1px solid #3a3f47; }
.cutbar .sizelist button { overflow: hidden; text-overflow: ellipsis; }`;

// A name or measure that always faces the viewer.
const TAG = 0.036;
function tag(text) {
  const c = document.createElement("canvas"), g = c.getContext("2d"), px = 64;
  g.font = `600 ${px}px "Segoe UI", sans-serif`;
  c.width = Math.ceil(g.measureText(text).width) + px * 0.8; c.height = px * 1.5;
  g.font = `600 ${px}px "Segoe UI", sans-serif`;
  g.fillStyle = "#1c1f24d9";
  g.beginPath(); g.roundRect(0, 0, c.width, c.height, px * 0.3); g.fill();
  g.fillStyle = "#ffffff"; g.textBaseline = "middle"; g.textAlign = "center";
  g.fillText(text, c.width / 2, c.height / 2 + px * 0.05);
  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map, depthTest: false, toneMapped: false, sizeAttenuation: false }));
  s.scale.set(TAG * c.width / c.height, TAG, 1);   // the same size on screen near and far
  s.renderOrder = 20;
  return s;
}

// A plain 1.8 m figure standing at ease, its feet at the origin.
function person() {
  const g = new THREE.Group(), skin = new THREE.MeshStandardMaterial({ color: 0xe8a33d, roughness: 0.7 });
  const part = (geo, x, y, z = 0, tilt = 0) => {
    const m = new THREE.Mesh(geo, skin);
    m.position.set(x, y, z); m.rotation.z = tilt; m.castShadow = true;
    g.add(m);
  };
  const head = new THREE.SphereGeometry(0.105, 24, 18);
  head.scale(0.88, 1.16, 1);
  part(head, 0, 1.678);
  part(new THREE.CylinderGeometry(0.052, 0.06, 0.1, 16), 0, 1.53);
  const chest = new THREE.CapsuleGeometry(0.15, 0.3, 8, 20), hips = new THREE.CapsuleGeometry(0.13, 0.1, 8, 20);
  chest.scale(1.25, 1, 0.78); hips.scale(1.22, 1, 0.85);
  part(chest, 0, 1.2); part(hips, 0, 0.94);
  for (const k of [-1, 1]) {
    part(new THREE.CapsuleGeometry(0.048, 0.24, 6, 14), k * 0.235, 1.27, 0, k * 0.12);
    part(new THREE.CapsuleGeometry(0.038, 0.26, 6, 14), k * 0.27, 0.98, 0.02, k * 0.05);
    part(new THREE.CapsuleGeometry(0.042, 0.06, 6, 12), k * 0.28, 0.8, 0.03);
    part(new THREE.CapsuleGeometry(0.075, 0.32, 6, 16), k * 0.095, 0.69);
    part(new THREE.CapsuleGeometry(0.052, 0.34, 6, 16), k * 0.1, 0.27);
    const foot = new THREE.CapsuleGeometry(0.045, 0.16, 6, 12);
    foot.rotateX(Math.PI / 2);
    part(foot, k * 0.105, 0.045, 0.05);
  }
  return g;
}

function textLabel(text, height) {
  const c = document.createElement("canvas");
  c.width = 512; c.height = 128;
  const g = c.getContext("2d");
  g.font = "bold 92px Segoe UI, Arial, sans-serif";
  g.textAlign = "center"; g.textBaseline = "middle";
  g.fillStyle = "#e8ebef";
  g.fillText(text, 256, 68);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const m = new THREE.Mesh(new THREE.PlaneGeometry(height * 4, height),
    new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false }));
  return m;
}

const MERGE_MIN_MESHES = 300;

function gpuName(renderer) {
  try {
    const gl = renderer.getContext(), ext = gl.getExtension("WEBGL_debug_renderer_info");
    return String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER));
  } catch { return ""; }
}

// Some parts hang on bones (the Prowler's wing feet, one of the Asgard's landing gear legs).
// three.js draws those where their bones are, whatever else the model does, so when the
// ship was centered on the grid they stayed behind and floated beside it. The viewer never
// moves a bone, so draw them as plain parts, fixed where the bones hold them.
function bakeSkins(root) {
  const skinned = [];
  root.traverse((o) => { if (o.isSkinnedMesh) skinned.push(o); });
  const v = new THREE.Vector3(), t = new THREE.Vector3();
  for (const o of skinned) {
    const g = o.geometry, pos = g.attributes.position;
    if (!pos) continue;
    // only the vertices its triangles use: the parts share huge vertex buffers
    const n = g.index ? g.index.count : pos.count;
    const at = new Map(), used = [], index = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      const k = g.index ? g.index.getX(i) : i;
      if (!at.has(k)) { at.set(k, used.length); used.push(k); }
      index[i] = at.get(k);
    }
    const geo = new THREE.BufferGeometry();
    for (const [name, a] of Object.entries(g.attributes)) {
      if (name === "skinIndex" || name === "skinWeight") continue;
      const s = a.itemSize, dst = new Float32Array(used.length * s);
      for (let j = 0; j < used.length; j++) {
        const k = used[j];
        for (let c = 0; c < s; c++) dst[j * s + c] = a.getComponent(k, c);
        if (name !== "position" && name !== "normal" && name !== "tangent") continue;
        v.fromBufferAttribute(pos, k);
        o.applyBoneTransform(k, v);
        if (name !== "position") {  // a direction: where its tip lands, less where its foot does
          t.fromBufferAttribute(pos, k);
          t.x += dst[j * s]; t.y += dst[j * s + 1]; t.z += dst[j * s + 2];
          o.applyBoneTransform(k, t);
          v.subVectors(t, v).normalize();
        }
        dst[j * s] = v.x; dst[j * s + 1] = v.y; dst[j * s + 2] = v.z;
      }
      geo.setAttribute(name, new THREE.BufferAttribute(dst, s));
    }
    geo.setIndex(new THREE.BufferAttribute(index, 1));
    const mesh = new THREE.Mesh(geo, o.material);
    mesh.name = o.name; mesh.visible = o.visible; mesh.userData = o.userData;
    mesh.position.copy(o.position); mesh.quaternion.copy(o.quaternion); mesh.scale.copy(o.scale);
    for (const c of [...o.children]) mesh.add(c);
    const up = o.parent;
    o.removeFromParent();
    up.add(mesh);
    mesh.updateMatrixWorld(true);
  }
}

// One mesh per material, in world space. The game's parts share huge vertex buffers
// (see tightGeometryBounds), so copy only the vertices each part's triangles use.
// Instanced meshes are kept as they are.
function mergeByMaterial(root) {
  const out = new THREE.Group();
  const groups = new Map();
  const keep = [];
  root.traverse((o) => {
    if (!o.isMesh || !o.visible) return;
    if (o.isInstancedMesh || Array.isArray(o.material) || !o.geometry.attributes.position) { keep.push(o); return; }
    if (!groups.has(o.material)) groups.set(o.material, []);
    groups.get(o.material).push(o);
  });
  const NAMES = ["position", "normal", "uv", "uv1", "tangent"];
  let mark = new Int32Array(0), stamp = new Int32Array(0), pass = 0;
  const v = new THREE.Vector3(), nm = new THREE.Matrix3();
  for (const [material, parts] of groups) {
    if (parts.length === 1) { keep.push(parts[0]); continue; }
    // every attribute any part has (the material may read a second uv set for its
    // occlusion map); parts without one get zeros
    const size = {};
    for (const p of parts) for (const n of NAMES) { const a = p.geometry.attributes[n]; if (a && !size[n]) size[n] = a.itemSize; }
    const names = NAMES.filter((n) => size[n]);
    // pass 1: which vertices each part uses
    const plans = [];
    let nv = 0, ni = 0;
    for (const p of parts) {
      const g = p.geometry, count = g.attributes.position.count;
      if (mark.length < count) { mark = new Int32Array(count); stamp = new Int32Array(count); }
      pass++;
      const src = g.index ? g.index.array : null, n = g.index ? g.index.count : count;
      const used = [];
      for (let i = 0; i < n; i++) {
        const k = src ? src[i] : i;
        if (stamp[k] !== pass) { stamp[k] = pass; mark[k] = used.length; used.push(k); }
      }
      plans.push({ p, used, n, src });
      nv += used.length; ni += n;
    }
    const arrays = Object.fromEntries(names.map((n) => [n, new Float32Array(nv * size[n])]));
    const index = nv > 65535 ? new Uint32Array(ni) : new Uint16Array(ni);
    let vo = 0, io = 0;
    // pass 2: copy, moved into world space
    for (const { p, used, n, src } of plans) {
      const g = p.geometry, w = p.matrixWorld;
      nm.getNormalMatrix(w);
      pass++;
      for (let j = 0; j < used.length; j++) { stamp[used[j]] = pass; mark[used[j]] = j; }
      for (let i = 0; i < n; i++) index[io + i] = vo + mark[src ? src[i] : i];
      for (const name of names) {
        const a = g.attributes[name], dst = arrays[name], s = size[name];
        if (!a || a.itemSize !== s) continue;  // a part without uvs: zeros
        for (let j = 0; j < used.length; j++) {
          const k = used[j], o = (vo + j) * s;
          if (name === "position") { v.fromBufferAttribute(a, k).applyMatrix4(w); dst[o] = v.x; dst[o + 1] = v.y; dst[o + 2] = v.z; }
          else if (name === "normal") { v.fromBufferAttribute(a, k).applyMatrix3(nm).normalize(); dst[o] = v.x; dst[o + 1] = v.y; dst[o + 2] = v.z; }
          else if (name === "tangent") { v.fromBufferAttribute(a, k).transformDirection(w); dst[o] = v.x; dst[o + 1] = v.y; dst[o + 2] = v.z; dst[o + 3] = a.getW(k); }
          else { for (let c = 0; c < s; c++) dst[o + c] = a.getComponent(k, c); }
        }
      }
      vo += used.length; io += n;
    }
    const geo = new THREE.BufferGeometry();
    for (const name of names) geo.setAttribute(name, new THREE.BufferAttribute(arrays[name], size[name]));
    geo.setIndex(new THREE.BufferAttribute(index, 1));
    geo.computeBoundingBox(); geo.computeBoundingSphere();
    geo.userData.tight = geo.boundingBox.clone();
    const mesh = new THREE.Mesh(geo, material);
    mesh.name = material.name;
    out.add(mesh);
  }
  for (const o of keep) {  // moved over with their world transform
    const m = o.matrixWorld.clone();
    o.removeFromParent();
    o.matrixAutoUpdate = false; o.matrix.copy(m);
    out.add(o);
  }
  return out;
}
const FLARE = /decal_?glow|glow_?decal|headlights?_glow/i;

// The export marks every material non-metallic, so steel and chrome look like grey
// plastic. The game's own material notes come along (surface type, layer files): bare
// metal gets its shine back. Decals come through mirror-smooth; give them a satin finish.
// Decals the export can't fill in: stencils (painted logos and serials, which come out
// as plain white squares) and text the game draws at run time (the ship's name).
function blank(m) {
  if (m.userData.emblem) return false;   // the palette's emblem, drawn with the paint
  const attrs = (m.userData.semantic && m.userData.semantic.authored_attributes) || [];
  const gen = (attrs.find((a) => a.name === "StringGenMask") || {}).value || "";
  // the HUD the game projects in front of the pilot: only its pixel grid comes through
  if ((attrs.find((a) => a.name === "Shader") || {}).value === "UIPlane") return true;
  // the ship's name and number, which the game writes at run time: the export has a blue
  // test pattern there (the long bars on the Asgard's hull). Screens are only switched off
  if (!m.userData.diffuse_tex && /decal/i.test((attrs.find((a) => a.name === "Shader") || {}).value || "")
      && (((m.userData.semantic || {}).texture_slots) || []).some((t) => t.slot === "TexSlot1" && /^\$RenderToTexture/i.test(t.path || t.source_path || ""))) return true;
  // the hull's insides the game shows only once it's shot through (the Railen's mirror-like
  // damage structure sits right under its skin and showed through as glitter)
  if (/(^|_)damage_internal/i.test(m.userData.source_name || m.name || "")) return true;
  // painted hull panels carry stencils too (the Guardian MX Wikelo War's camo): those stay
  if ((attrs.find((a) => a.name === "Shader") || {}).value === "HardSurface") return false;
  return !m.userData.diffuse_tex && /%STENCIL_MAP|%USE_RTT_UV_FOR_DIFFUSE/.test(gen);
}

const GLOW = 4;   // matched to the 600i's intake strips in the game
// decals and plating can carry a faint glow too (the 890 Jump's black grilles went gray with
// it turned up), so only what is named like a light gets it; the name starts after the ship's
const LAMP = /glow|light|lamp|emis|screen|holo|button|display|(^|_)(led|ui|hud)s?(_|$)/i;
const RAW_METAL =/(^|[_/ ])(steel|chrome|aluminium|aluminum|copper|brass|titanium|bare_metal|raw_steel|metal_raw)/i;
function tune(m) {
  if (!m.isMeshStandardMaterial || m.userData.tuned) return;
  m.userData.tuned = true;
  const ud = m.userData;
  const attrs = (ud.semantic && ud.semantic.authored_attributes) || [];
  const attr = (k) => (attrs.find((a) => a.name === k) || {}).value || "";
  const shader = attr("Shader"), surface = attr("SurfaceType");
  const layers = (ud.layers || []).map((l) => l.path || "").join(" ");
  const painted = /paint|plastic|rubber|fabric|leather|tile/i.test(m.name + " " + layers);
  if (shader === "DisplayScreen") {
    // screens show what the game draws at run time; the export only has their pixel
    // grid (a bright blue pattern), so show them switched off
    m.map = null; m.emissiveMap = null;
    m.color.setRGB(0.015, 0.016, 0.02); m.emissive.setRGB(0, 0, 0);
    m.metalness = 0; m.roughness = 0.15;
    m.needsUpdate = true;
  } else if (/decal/i.test(shader) || m.transparent) {
    m.roughness = Math.max(m.roughness, 0.45);
    if (/decal/i.test(shader)) {
      // decals lie right on the hull: pull them toward the camera or the two flicker
      // through each other (the Idris Sharktooth's mouth broke up on the port door)
      m.polygonOffset = true;
      m.polygonOffsetFactor = -2;
      m.polygonOffsetUnits = -4;
    }
  } else if (!painted && (RAW_METAL.test(m.name) || /\/metal\//i.test(layers))) {
    m.metalness = 0.85;
    m.roughness = Math.min(Math.max(m.roughness, 0.25), 0.55);
  } else if (/^metal/i.test(surface) && !painted) {
    m.metalness = 0.35;
  }
  // glowing strips come through no brighter than paint (the teal in the 600i's intakes looked
  // dark blue), so turn them up; black emissive stays black
  if (!isGlass(m) && LAMP.test(m.name.replace(/^.*_mtl_/i, ""))) m.emissiveIntensity = Math.max(m.emissiveIntensity, GLOW);
  if (ud.sheen) sheen(m, ud.sheen);
  m.needsUpdate = true;
}

// Paint that changes color with the angle it's seen at (the Prowler Torchbearer's red, the
// Railen's teal): the livery brings a small picture of those colors (_sheen_colors in
// paints.py), middle gray leaving the paint as it is. three.js's own iridescence only knows
// one rainbow, and turned the red Torchbearer teal and purple.
function sheen(m, { size, rgb, strength, reach, deep }) {
  const raw = atob(rgb), px = new Uint8Array(size * size * 4).fill(255);
  for (let i = 0; i < size * size; i++) for (let k = 0; k < 3; k++) px[4 * i + k] = raw.charCodeAt(3 * i + k);
  const map = new THREE.DataTexture(px, size, size);
  map.magFilter = map.minFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  m.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, { sheenColors: { value: map }, sheenStrength: { value: strength },
      sheenDepth: { value: deep ? 0.73 : 0.4545 },
      sheenReach: { value: new THREE.Vector2(reach[0], reach[1]) } });
    shader.fragmentShader = `uniform sampler2D sheenColors;\nuniform float sheenStrength;\nuniform vec2 sheenReach;\nuniform float sheenDepth;\n${shader.fragmentShader}`
      .replace("#include <lights_physical_fragment>", `
        float headOn = saturate(dot(normal, normalize(vViewPosition)));
        vec3 glow = pow(texture2D(sheenColors, clamp(headOn * sheenReach, 0.03, 0.97)).rgb, vec3(2.2));
        vec3 turned = pow(glow / 0.2176, vec3(sheenDepth));
        diffuseColor.rgb *= max(vec3(0.0), mix(vec3(1.0), turned, sheenStrength));
        diffuseColor.rgb += 0.06 * sheenStrength * (glow - min(glow.r, min(glow.g, glow.b)));
        #include <lights_physical_fragment>`);
  };
  m.customProgramCacheKey = () => "sheen";
}

// Windows that would look like the hull around them (the Alpha Wolf's are black on black,
// other ships have white on white) get the first of these tints that stands out there, the
// same ones the painted prints use (GLASS_COLORS in printprep.py).
const GLASS_TINTS = [0x1c2026, 0x4a6884, 0x96bed7, 0xc88c32];   // smoke, steel blue, pale blue, amber
const GLASS_DE = 25;          // how far apart two colors should be (CIE76)
const GLASS_DE_MIN = 15;      // near enough to that to pass over amber, which looks least like glass
const GLASS_AROUND = 0.3;     // meters around the glass that count
const GLASS_SHARE = 0.1;      // share of that surface a color needs to count
const GLASS_NAME = /glass|windshield|windscreen|(^|[_ ])windows?([_ ]|$)/i;   // as in printprep.py
const NOT_GLASS = /frit|frame|trim|seal|rubber|decal|glassfib|fib(er|re)glass|around|paint/i;
// what can't be seen from outside says nothing about the hull (HIDDEN_SURFACE in printprep.py)
const INSIDE = /internal|interior|(^|[_\s])dmg|damage|_int_|\/int_|cockpit_int/i;
const NOT_WINDOW = /mirror|(^|[^d])screen|holo|(^|_)hud(_|$)|monitor|rtt_/i;
function isGlass(m) {
  const family = (m.userData.semantic && m.userData.semantic.shader_family) || "";
  return m.isMeshStandardMaterial && !NOT_WINDOW.test(m.name)
    && (m.transmission > 0 || /glass/i.test(family) || (GLASS_NAME.test(m.name) && !NOT_GLASS.test(m.name)));
}

function lab(c) {   // from a linear color
  const f = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const x = f((0.4124 * c.r + 0.3576 * c.g + 0.1805 * c.b) / 0.95047), y = f(0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b),
    z = f((0.0193 * c.r + 0.1192 * c.g + 0.9505 * c.b) / 1.08883);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
}

function tintGlass(root) {
  const panes = [], rest = [], glass = new Set();
  root.traverse((o) => {
    if (!o.isMesh || !o.visible || Array.isArray(o.material) || !o.geometry.attributes.position) return;
    // (bolts and trim from the full model don't change what color a hull is: with them counted
    // the Taurus's dark canopy went bright blue)
    const small = o.userData.small_part;
    if (isGlass(o.material)) { if (!small) panes.push(o); glass.add(o.material); }
    else if (!small && !o.material.transparent && !INSIDE.test(`${o.name} ${o.material.name}`)) rest.push(o);
  });
  if (!panes.length) return;
  const cell = (v) => `${Math.floor(v.x / GLASS_AROUND)},${Math.floor(v.y / GLASS_AROUND)},${Math.floor(v.z / GLASS_AROUND)}`;
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), mid = new THREE.Vector3();
  // every so many triangles of a mesh is plenty: visit(corner a, middle, area)
  const triangles = (o, most, visit) => {
    const g = o.geometry, p = g.attributes.position, ix = g.index, n = Math.floor((ix ? ix.count : p.count) / 3);
    const step = Math.max(1, Math.floor(n / most));
    for (let t = 0; t < n; t += step) {
      const at = (k) => (ix ? ix.getX(3 * t + k) : 3 * t + k);
      a.fromBufferAttribute(p, at(0)).applyMatrix4(o.matrixWorld);
      b.fromBufferAttribute(p, at(1)).applyMatrix4(o.matrixWorld);
      c.fromBufferAttribute(p, at(2)).applyMatrix4(o.matrixWorld);
      mid.copy(a).add(b).add(c).divideScalar(3);
      visit(a, mid, b.sub(a).cross(c.sub(a)).length() * step);
    }
  };
  const cells = new Set(), box = new THREE.Box3();
  for (const o of panes) triangles(o, 4000, (p, m) => { for (const q of [p, m]) { cells.add(cell(q)); box.expandByPoint(q); } });
  box.expandByScalar(GLASS_AROUND);
  const near = new Map();   // material -> its area next to glass
  let total = 0;
  for (const o of rest) {
    const t = o.isSkinnedMesh ? null : tightGeometryBounds(o.geometry);
    if (t && !box.intersectsBox(t.clone().applyMatrix4(o.matrixWorld))) continue;
    triangles(o, 1000, (p, m, area) => {
      if (!cells.has(cell(m)) && !cells.has(cell(p))) return;
      near.set(o.material, (near.get(o.material) || 0) + area);
      total += area;
    });
  }
  // materials of one color count together
  const colors = new Map();
  for (const [m, area] of near) {
    // skin, camo and logos are images on a white material; those say what color they are
    const color = m.userData.shown_color ? new THREE.Color().fromArray(m.userData.shown_color) : m.color;
    const k = color.getHex();
    colors.set(k, { color, area: ((colors.get(k) || {}).area || 0) + area });
  }
  const around = [...colors.values()].filter((x) => x.area >= GLASS_SHARE * total).map((x) => lab(x.color));
  const apart = (color) => { const l = lab(color); return Math.min(...around.map((q) => Math.hypot(l[0] - q[0], l[1] - q[1], l[2] - q[2]))); };
  const tints = GLASS_TINTS.map((h) => new THREE.Color(h));
  const most = (list) => list.reduce((p, q) => (apart(q) > apart(p) ? q : p));
  let best = tints.find((t) => apart(t) >= GLASS_DE && t !== tints[3]) || most(tints.slice(0, 3));
  if (apart(best) < GLASS_DE_MIN) best = most(tints);
  for (const m of glass) {
    const clear = Math.min(m.color.r, m.color.g, m.color.b) > 0.9;
    if (!clear && apart(m.color) >= GLASS_DE) continue;
    m.color.copy(best);
    if (m.transmission > 0) {
      // a bright version of the tint over a clear pane: a little of it shows on the pane
      // itself, so it stands out over a dark cockpit, and the cockpit stays visible
      m.color.multiplyScalar(1 / Math.max(best.r, best.g, best.b, 0.25));
      m.transmission = Math.min(m.transmission, 0.85);
      if (m.attenuationColor) m.attenuationColor.setRGB(1, 1, 1);   // near black in the files
      m.roughness = Math.min(m.roughness, 0.15);
    }
    m.needsUpdate = true;
  }
}

// A photo studio for reflections: a dim room with a big soft light overhead and two
// strip lights at the sides, blurred into an environment map once at startup.
function studio() {
  const room = new THREE.Scene();
  const box = new THREE.Mesh(new THREE.BoxGeometry(10, 10, 10),
    new THREE.MeshBasicMaterial({ color: 0x3a3d42, side: THREE.BackSide }));
  room.add(box);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(10, 10), new THREE.MeshBasicMaterial({ color: 0x1c1d20 }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -4.99;
  room.add(floor);
  const panel = (w, h, color, pos, look) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide }));
    m.position.set(...pos); m.lookAt(...look);
    room.add(m);
  };
  panel(6, 6, new THREE.Color(5, 5, 5), [0, 4.9, 0], [0, 0, 0]);         // overhead softbox
  panel(1.2, 6, new THREE.Color(3, 3, 3.2), [-4.9, 1, 1], [0, 1, 1]);    // left strip
  panel(1.2, 6, new THREE.Color(2.4, 2.3, 2.2), [4.9, 1, -1], [0, 1, -1]); // right strip
  panel(5, 1.5, new THREE.Color(1.5, 1.5, 1.6), [0, 2, -4.9], [0, 2, 0]);  // back rim
  return room;
}

// The game's meshes share one vertex buffer between many parts, and three.js sizes each
// part by the whole buffer: every hull panel of an Idris claims the whole hull's span, so
// the model was framed (and culled) as if it were twice its size. Measure only the
// vertices each part's triangles use, and use that for framing and frustum culling.
function tightGeometryBounds(geo) {
  if (geo.userData.tight !== undefined) return geo.userData.tight;
  const pos = geo.attributes.position, idx = geo.index;
  let tight = null;
  if (pos && idx) {
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const a = idx.array, p = pos.array, st = pos.isInterleavedBufferAttribute ? pos.data.stride : 3,
      off = pos.isInterleavedBufferAttribute ? pos.offset : 0;
    if (!pos.normalized) {
      for (let i = 0; i < idx.count; i++) {
        const k = a[i] * st + off;
        for (let c = 0; c < 3; c++) { const v = p[k + c]; if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; }
      }
      if (lo[0] <= hi[0]) {
        tight = new THREE.Box3(new THREE.Vector3(...lo), new THREE.Vector3(...hi));
        geo.boundingBox = tight.clone();
        geo.boundingSphere = tight.getBoundingSphere(new THREE.Sphere());
      }
    }
  }
  geo.userData.tight = tight;
  return tight;
}

// The model's box for framing. Exports can carry a stray part far off the hull (a
// Carrack interior panel 100 m to the side), which framed the ship as a speck: parts
// whose middle is far beyond where nearly all the others sit are left out.
function tightBox(root) {
  const boxes = [];
  root.traverse((o) => {
    // (small parts sit on the hull, and a turned one's box can reach past it)
    if (!o.isMesh || !o.geometry || !o.visible || o.userData.small_part) return;
    const t = tightGeometryBounds(o.geometry);
    boxes.push(t ? t.clone().applyMatrix4(o.matrixWorld) : new THREE.Box3().setFromObject(o));
  });
  const box = new THREE.Box3();
  if (!boxes.length) return box;
  const centers = boxes.map((b) => b.getCenter(new THREE.Vector3()));
  const mid = (k) => centers.map((c) => c[k]).sort((a, b) => a - b)[centers.length >> 1];
  const m = new THREE.Vector3(mid("x"), mid("y"), mid("z"));
  const dist = centers.map((c) => c.distanceTo(m));
  const limit = strayLimit(dist);
  boxes.forEach((b, i) => { if (dist[i] <= limit) box.union(b); });
  return box;
}

// How far from the model's middle a part can sit and still belong to it: stray parts
// are a few odd ones beyond a clear gap. A long ship's engines (the Javelin's, 200 m
// back) run on continuously from the hull and stay in.
function strayLimit(dist) {
  if (dist.length < 20) return Infinity;
  const d = dist.slice().sort((a, b) => a - b);
  const gap = Math.max(5, 0.6 * d[Math.floor(d.length * 0.9)]);
  for (let i = Math.floor(d.length * 0.9); i < d.length; i++)
    if (d[i] - d[i - 1] > gap) return d[i - 1] + 1e-6;
  return Infinity;
}
