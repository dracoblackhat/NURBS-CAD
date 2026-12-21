// 3D viewport: instant lathe preview from the flowpath contours, and the
// exact B-Rep tessellation (GLB) once it has been built on the server.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const CUT = /casing|duct|shroud|lip|nozzle|vabi|liner/;
const ROW_COLORS = { fan: 0x3d6fa5, hpc: 0x5a9bd4, hpt: 0xd9622b, lpt: 0xe0a030 };

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.localClippingEnabled = true;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0f1318);
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 500);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener('change', () => this.render());
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x30363f, 1.5));
    for (const [x, y, z, i] of [[3, 4, 5, 2.2], [-4, 2, -3, 1.1], [0, -5, 2, 0.6]]) {
      const l = new THREE.DirectionalLight(0xffffff, i);
      l.position.set(x, y, z);
      this.scene.add(l);
    }
    this.preview = new THREE.Group();
    this.brep = new THREE.Group();
    this.streams = new THREE.Group();
    this.scene.add(this.preview, this.brep, this.streams);
    this.wire = false;
    this.plane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 0);
    this.cut = true;
    this.showBlades = true;
    this.fitted = false;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
  }

  resize() {
    const p = this.canvas.parentElement;
    this.renderer.setSize(p.clientWidth, p.clientHeight, false);
    this.camera.aspect = p.clientWidth / Math.max(p.clientHeight, 1);
    this.camera.updateProjectionMatrix();
    this.render();
  }

  render() { this.renderer.render(this.scene, this.camera); }

  material(color, cuttable, metal = 0.55) {
    return new THREE.MeshStandardMaterial({
      color, metalness: metal, roughness: 0.45, side: THREE.DoubleSide,
      clippingPlanes: cuttable && this.cut ? [this.plane] : [], wireframe: this.wire,
    });
  }

  clear(group) {
    group.traverse(o => { o.geometry?.dispose(); o.material?.dispose?.(); });
    group.clear();
  }

  // geom: response of /api/propulsion/geometry (metres, x = engine axis)
  setPreview(geom) {
    this.clear(this.preview);
    this.clear(this.brep);
    this.fitted = this.fitted && Math.abs((this.lastLength || 0) / (geom.extent.x_max - geom.extent.x_min) - 1) < 0.25;
    this.lastLength = geom.extent.x_max - geom.extent.x_min;
    for (const b of geom.bodies) {
      const loop = (b.loop || b.outer).slice();
      if (b.loop) { /* closed section given directly */ }
      else if (b.inner) loop.push(...b.inner.slice().reverse());
      else {
        const [xa] = b.outer[0], [xb] = b.outer[b.outer.length - 1];
        loop.push([xb, 0], [xa, 0]);
      }
      loop.push(loop[0]);
      const pts = loop.map(([x, r]) => new THREE.Vector2(Math.max(r, 0), x));
      const g = new THREE.LatheGeometry(pts, 96);
      const m = new THREE.Mesh(g, this.material(b.color, CUT.test(b.name)));
      m.rotation.z = -Math.PI / 2;           // lathe axis (y) -> engine axis (x)
      m.userData.cuttable = CUT.test(b.name);
      this.preview.add(m);
    }
    const mat4 = new THREE.Matrix4(), rot = new THREE.Matrix4(), loc = new THREE.Matrix4();
    for (const r of geom.rows) {
      const rh = (r.r_hub[0] + r.r_hub[1]) / 2, rt = (r.r_tip[0] + r.r_tip[1]) / 2;
      const h = (rt - rh) * 0.98, st = r.stagger * Math.PI / 180;
      const chord = r.cax / Math.max(Math.cos(st), 0.4);
      const g = new THREE.BoxGeometry(chord, h, Math.max(chord * r.tc * 0.8, 0.0015));
      const mesh = new THREE.InstancedMesh(g, this.material(ROW_COLORS[r.component], false, 0.7), r.count);
      loc.makeRotationY(-st).setPosition(r.x0 + r.cax / 2, (rh + rt) / 2, 0);
      for (let i = 0; i < r.count; i++) {
        rot.makeRotationX(2 * Math.PI * i / r.count);
        mesh.setMatrixAt(i, mat4.multiplyMatrices(rot, loc));
      }
      mesh.userData.blade = true;
      mesh.visible = this.showBlades;
      this.preview.add(mesh);
    }
    this.preview.visible = true;
    if (!this.fitted) { this.fit(); this.fitted = true; }
    this.render();
  }

  async setBrep(url) {
    const gltf = await new GLTFLoader().loadAsync(url);
    this.clear(this.brep);
    const root = gltf.scene;
    root.traverse(o => {
      if (!o.isMesh) return;
      let name = '';
      for (let q = o; q; q = q.parent) name += ' ' + q.name;
      const cuttable = CUT.test(name);
      const blade = /rotor|stator|vane|blisk|adaptive_fan/.test(name);
      const color = o.material.color ? o.material.color.clone() : new THREE.Color(0x999999);
      o.material = this.material(color, cuttable, blade ? 0.7 : 0.55);
      o.userData.cuttable = cuttable;
      o.userData.blade = blade;
      o.visible = !blade || this.showBlades;
      if (!o.geometry.attributes.normal) o.geometry.computeVertexNormals();
    });
    // the exporter may write millimetres or metres; normalise to metres
    const box = new THREE.Box3().setFromObject(root);
    const ref = new THREE.Box3().setFromObject(this.preview);
    const k = (ref.max.x - ref.min.x) / (box.max.x - box.min.x);
    if (isFinite(k) && Math.abs(k - 1) > 0.05) root.scale.setScalar(k);
    this.brep.add(root);
    this.preview.visible = false;
    this.render();
  }

  setCut(on) {
    this.cut = on;
    for (const g of [this.preview, this.brep, this.streams]) g.traverse(o => {
      if (o.isMesh && o.userData.cuttable) { o.material.clippingPlanes = on ? [this.plane] : []; o.material.needsUpdate = true; }
    });
    this.render();
  }

  setWire(on) {
    this.wire = on;
    for (const g of [this.preview, this.brep]) g.traverse(o => {
      if (o.isMesh) { o.material.wireframe = on; o.material.needsUpdate = true; }
    });
    this.render();
  }

  // streams: flowpath.streams of /solve; show: 'none', 'all' or one stream key.
  // Each gas channel becomes a translucent glowing body of revolution.
  setStreams(streams, show) {
    this.clear(this.streams);
    for (const [key, s] of Object.entries(streams || {})) {
      if (show === 'none' || (show !== 'all' && show !== key)) continue;
      for (const pg of s.polygons) {
        const pts = pg.concat([pg[0]]).map(([x, r]) => new THREE.Vector2(Math.max(r, 0), x));
        const m = new THREE.Mesh(new THREE.LatheGeometry(pts, 72), new THREE.MeshBasicMaterial({
          color: s.color, transparent: true, opacity: show === 'all' ? 0.3 : 0.5, side: THREE.DoubleSide,
          depthWrite: false, clippingPlanes: this.cut ? [this.plane] : [] }));
        m.rotation.z = -Math.PI / 2;
        m.userData.cuttable = true;
        m.renderOrder = 2;
        this.streams.add(m);
      }
    }
    this.render();
  }

  setBlades(on) {
    this.showBlades = on;
    for (const g of [this.preview, this.brep]) g.traverse(o => { if (o.userData.blade) o.visible = on; });
    this.render();
  }

  fit() {
    const box = new THREE.Box3().setFromObject(this.preview.visible ? this.preview : this.brep);
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3()), s = box.getSize(new THREE.Vector3()).length();
    this.controls.target.copy(c);
    this.camera.position.copy(c).add(new THREE.Vector3(-0.55, 0.38, 0.85).multiplyScalar(s * 1.75));
    this.camera.near = s / 200; this.camera.far = s * 20;
    this.camera.updateProjectionMatrix();
    this.controls.update();
    this.render();
  }
}
