// The 3D model viewer, shared by the browser page (app.js) and the desktop app's
// viewer pane (viewer.html).
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

export function createViewer(el, { onMessage } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  // past 2x a 4K screen pays four times the pixels for no visible gain
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // film-style tone mapping: bright panels roll off instead of clipping to white
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = EXPOSURE;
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
  scene.add(new THREE.HemisphereLight(0xffffff, 0x445566, 0.2));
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
  let current = null, gridSize = 10, gridDivs = 10, home = null, loadSeq = 0, loading = false;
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
  let dirty = true;
  const redraw = () => { dirty = true; };
  controls.addEventListener("change", redraw);
  // The nearest distance drawn grows with the distance to the ship: what lies just under the
  // hull is then told from the hull from afar too (the 890 Jump's damage layer, 3 cm below
  // its skin, came through in black patches). The floor's grid counts, or it would be cut off.
  let reach = null;   // everything drawn on and around the ship
  const edge = new THREE.Vector3();
  function fitNear() {
    if (!current) return;
    if (!reach) {
      reach = new THREE.Box3();
      current.updateMatrixWorld(true);
      current.traverse((o) => {
        if (!o.isMesh || !o.geometry || !o.visible) return;
        const t = tightGeometryBounds(o.geometry);
        reach.union(t ? t.clone().applyMatrix4(o.matrixWorld) : new THREE.Box3().setFromObject(o));
      });
    }
    const size = camera.far / 100, half = gridSize / 2, p = camera.position;
    const ship = reach.distanceToPoint(p);
    const ground = edge.set(Math.min(Math.max(p.x, -half), half), 0, Math.min(Math.max(p.z, -half), half)).distanceTo(p);
    const near = Math.max(size / 2000, Math.min(ship / 2, size / 1000), Math.min(ship, ground) / 2);
    if (Math.abs(near - camera.near) < 0.01 * camera.near) return;
    camera.near = near;
    camera.updateProjectionMatrix();
  }
  (function loop() {
    requestAnimationFrame(loop);
    if (controls.update()) dirty = true;  // still easing after a drag
    if (!dirty) return;
    dirty = false;
    fitNear();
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
    renderer.shadowMap.needsUpdate = true;  // or the model's shadow stays behind
    redraw();
  }

  function resetView() {
    if (!home) return;
    camera.position.copy(home.pos);
    controls.target.copy(home.target);
    redraw();
  }

  function show(url, tries = 3) {
    const seq = ++loadSeq;
    loading = true; pendingPeg = null;
    message("Loading model…");
    new GLTFLoader().load(url, (gltf) => {
      if (seq !== loadSeq) return;  // a newer request replaced this one
      loading = false;
      if (current) scene.remove(current);
      current = gltf.scene;
      // Ships carry their in-game light fixtures (77 on a Gladius, 5000+ on an Idris). three.js
      // compiles every light into every material's shader, which stalls or fails and leaves only
      // the grid on screen, so drop them and rely on the viewer's own lighting.
      const lights = [];
      let meshes = 0;
      // COLOR_0 holds the game's tint/wear masks, not paint; drawn as color it turns ships purple.
      // Game meshes are full of one-sided panels (the Alpha Wolf's nozzle petals face inward):
      // seen from behind they vanish, so draw both sides.
      current.traverse((o) => {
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
      current.updateMatrixWorld(true);
      bakeSkins(current);
      // measured part by part, before the parts are merged, so stray bits can be left out
      const box = tightBox(current);
      if (box.isEmpty()) { message("The exported model has no visible geometry."); return; }
      tintGlass(current);
      renderer.toneMappingExposure = EXPOSURE * adapt(current);
      // A ship is thousands of separate parts (26,000 on a Carrack), one draw call each:
      // big ships crawled. Parts that share a material become one mesh.
      if (meshes > MERGE_MIN_MESHES) current = mergeByMaterial(current);
      current.traverse((o) => { if (o.isMesh) { o.castShadow = ![].concat(o.material).some((m) => m.userData.emblem); o.receiveShadow = true; } });
      scene.add(current);
      reach = null;
      const size = box.getSize(new THREE.Vector3()), center = box.getCenter(new THREE.Vector3());
      floorY = box.min.y;
      peg = null;
      const r = Math.max(size.x, size.y, size.z) || 1;
      current.position.sub(new THREE.Vector3(center.x, box.min.y, center.z));
      restPos = current.position.clone();
      lastPeg = null;
      const step = Math.pow(10, Math.floor(Math.log10(r)));
      setGrid(Math.ceil(r * 1.5 / step) * step, Math.ceil(r * 1.5 / step));
      camera.position.set(r * 1.1, r * 0.7, r * 1.3);
      controls.target.set(0, size.y / 2, 0);
      home = { pos: camera.position.clone(), target: controls.target.clone() };
      camera.near = r / 1000; camera.far = r * 100; camera.updateProjectionMatrix();
      // sun and its shadow box sized to the model (it sits on the floor at y = 0)
      sun.position.set(r * 0.6, r * 1.6, r * 0.9);
      sun.target.position.set(0, size.y / 2, 0);
      Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: r * 0.1, far: r * 4 });
      sun.shadow.camera.updateProjectionMatrix();
      sun.castShadow = true;
      floor.scale.set(r * 3, r * 3, 1);
      floor.visible = true;
      renderer.shadowMap.needsUpdate = true;
      redraw();
      message(`${size.x.toFixed(1)} × ${size.y.toFixed(1)} × ${size.z.toFixed(1)} m`, true);
      if (pendingPeg) { const p = pendingPeg; pendingPeg = null; setPeg(p); }
    }, (p) => { if (seq === loadSeq && p.total) message(`Downloading model… ${Math.round(100 * p.loaded / p.total)}%`); },
    (err) => {
      if (seq !== loadSeq) return;
      // a lost connection to the engine (no answer at all, unlike a missing file): ask again
      if (tries > 1 && !err.response && err instanceof TypeError) {
        setTimeout(() => {
          if (seq !== loadSeq) return;
          const p = pendingPeg;
          show(url, tries - 1);
          pendingPeg = p;
        }, 500);
        return;
      }
      loading = false;
      message("Could not load model: " + (err.message || err));
    });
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
    reach = null;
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
        reach = null;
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

  renderer.domElement.addEventListener("dblclick", resetView);  return { show, clear, resetView, setTheme, message, setPeg, setStandView, get loaded() { return !!current; } };
}

// A flat text label (stand view: which side is the front), height in model units.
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
// Where a light's texture is see-through, the game doesn't make it glow (AlphaGlowCutoff): the
// pale line on the 600i's nose came out white.
function shineWhereMarked(m) {
  const more = Math.max(1, GLOW / Math.max(m.emissiveIntensity, 1e-3)).toFixed(3);
  m.onBeforeCompile = (shader) => {
    shader.fragmentShader = shader.fragmentShader.replace("#include <emissivemap_fragment>",
      `#include <emissivemap_fragment>
      if (texture2D(emissiveMap, vEmissiveMapUv).a > 0.0172) totalEmissiveRadiance *= ${more};`);
  };
  m.customProgramCacheKey = () => `shine ${more}`;
}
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
  if (ud.game_look) {
    // lit as in the game already: paint, shine and smoothness apart (paintlook.py)
  } else if (shader === "DisplayScreen") {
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
  const name = m.name.replace(/^.*_mtl_/i, ""), least = Math.min(m.color.r, m.color.g, m.color.b), most = Math.max(m.color.r, m.color.g, m.color.b);
  if (isGlass(m)) { /* windows don't glow */ }
  else if (/(thruster|engine)s?_glow/i.test(name) && !m.emissive.getHex() && least < 0.8 * most) {
    // nozzles the game lights only in flight: deep in their holes the blue grids were black
    m.emissive.copy(m.color).multiplyScalar(0.1);
    m.emissiveMap = null;
  } else if (LAMP.test(name) && m.emissiveMap) shineWhereMarked(m);
  else if (LAMP.test(name)) m.emissiveIntensity = Math.max(m.emissiveIntensity, GLOW);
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
  if (m.userData.game_look) return shineSheen(m, map, strength, reach);
  m.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, { sheenColors: { value: map }, sheenStrength: { value: strength },
      sheenDepth: { value: deep ? 0.73 : 0.4545 },
      sheenReach: { value: new THREE.Vector2(reach[0], reach[1]) } });
    shader.fragmentShader = `uniform sampler2D sheenColors;\nuniform float sheenStrength;\nuniform vec2 sheenReach;\nuniform float sheenDepth;\n${shader.fragmentShader}`
      .replace("#include <lights_physical_fragment>", `
        float headOn = saturate(dot(normal, normalize(vViewPosition)));
        vec3 glow = pow(texture2D(sheenColors, clamp(headOn * sheenReach, 0.03, 0.97)).rgb, vec3(2.2));
        vec3 turned = pow(glow / 0.2176, vec3(sheenDepth));
        vec3 own = diffuseColor.rgb / max(max(diffuseColor.r, max(diffuseColor.g, diffuseColor.b)), 1e-4);
        diffuseColor.rgb *= max(vec3(0.0), mix(vec3(1.0), turned, sheenStrength));
        diffuseColor.rgb += 0.06 * sheenStrength * own * (glow - min(glow.r, min(glow.g, glow.b)));
        #include <lights_physical_fragment>`);
  };
  m.customProgramCacheKey = () => "sheen";
}

// The same where the paint and its shine are apart (paintlook.py): the game turns only the
// shine, up to three times as strong in the gradient's own color. The gradient's far corner
// is the surface seen head on, and it runs to the near one toward the edges.
function shineSheen(m, map, strength, reach) {
  m.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, { sheenColors: { value: map }, sheenStrength: { value: strength },
      sheenReach: { value: new THREE.Vector2(reach[0], reach[1]) } });
    shader.fragmentShader = `uniform sampler2D sheenColors;\nuniform float sheenStrength;\nuniform vec2 sheenReach;\n${shader.fragmentShader}`
      .replace("#include <lights_physical_fragment>", `#include <lights_physical_fragment>
        float facing = saturate(dot(normal, normalize(vViewPosition)));
        vec2 at = (1.0 - 0.7071 * sqrt(1.0 - facing * facing)) * sheenReach;
        vec3 turn = pow(texture2D(sheenColors, clamp(at, 0.03, 0.97)).rgb, vec3(2.2));
        material.specularColor *= max(vec3(0.0), 1.0 + 3.0 * sheenStrength * (turn - 0.25));`);
  };
  m.customProgramCacheKey = () => "shine-sheen";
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
// ships with a separate material file for the outside (the 600i): the rooms behind the glass are
// in the other one, and their floors and furniture turned its black nose window blue
const OUTSIDE = /_exterior_mtl_/i;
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
  if (panes.some((o) => OUTSIDE.test(o.material.name)))
    for (const list of [panes, rest]) list.splice(0, list.length, ...list.filter((o) => OUTSIDE.test(o.material.name)));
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

// The game's camera opens up for dark things as an eye does, which is why a black ship with a
// teal shine looks teal there and not black. How much brighter to show a model: nothing for
// one of everyday colors, up to ADAPT_MOST for the darkest paints.
const EXPOSURE = 0.85;
const ADAPT_FROM = 0.12;      // paint reflecting less light than this on average (0-1) is brought up
const ADAPT_POWER = 0.4;      // how far the camera goes along: 1 would show every model equally bright
const ADAPT_MOST = 1.9;
function adapt(root) {
  let light = 0, total = 0;
  root.traverse((o) => {
    const shown = o.isMesh && o.visible && !Array.isArray(o.material) && o.material.userData.game_look && o.material.userData.shown_color;
    const box = shown && !INSIDE.test(`${o.name} ${o.material.name}`) && tightGeometryBounds(o.geometry);
    if (!box) return;
    // the size of its box stands in for a part's surface: cheap, and only the average counts
    const s = box.getSize(new THREE.Vector3()).multiplyScalar(o.matrixWorld.getMaxScaleOnAxis());
    const area = s.x * s.y + s.y * s.z + s.z * s.x;
    light += area * (0.2126 * shown[0] + 0.7152 * shown[1] + 0.0722 * shown[2]);
    total += area;
  });
  if (!total) return 1;
  return Math.min(ADAPT_MOST, Math.max(1, Math.pow(ADAPT_FROM / Math.max(light / total, 1e-3), ADAPT_POWER)));
}

// A photo studio for reflections: a dim room with a big soft light overhead and two
// strip lights at the sides, blurred into an environment map once at startup.
function studio() {
  const room = new THREE.Scene();
  const box = new THREE.Mesh(new THREE.BoxGeometry(10, 10, 10),
    new THREE.MeshBasicMaterial({ color: new THREE.Color(0.4, 0.405, 0.415), side: THREE.BackSide }));
  room.add(box);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(10, 10), new THREE.MeshBasicMaterial({ color: new THREE.Color(0.15, 0.15, 0.155) }));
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
