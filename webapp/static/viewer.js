// three.js 3D viewer: models (tessellated B-Rep), control nets, keep-in volumes, blueprint curves.
import * as THREE from './vendor/three-bundle.min.js';

export class Viewer {
  constructor(el) {
    this.el = el;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    this.renderer.setClearColor(0x0f1419);
    el.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(40, 1, 0.1, 1e7);
    this.camera.up.set(0, 0, 1);
    this.camera.position.set(800, -900, 600);
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.scene.add(new THREE.HemisphereLight(0xdde8ff, 0x202830, 1.6));
    const d1 = new THREE.DirectionalLight(0xffffff, 1.6); d1.position.set(1, -1, 2); this.scene.add(d1);
    const d2 = new THREE.DirectionalLight(0xffffff, 0.5); d2.position.set(-1, 1, -1); this.scene.add(d2);
    this.axes = new THREE.AxesHelper(100); this.scene.add(this.axes);
    this.grid = null;
    this.models = new Map(); // id -> {group, mesh, wire, color}
    this.keepGroup = new THREE.Group(); this.scene.add(this.keepGroup);
    this.bpGroup = new THREE.Group(); this.scene.add(this.bpGroup);
    this.netGroup = new THREE.Group(); this.scene.add(this.netGroup);
    this.wire = false;
    new ResizeObserver(() => this.resize()).observe(el);
    this.resize();
    const loop = () => { this.controls.update(); this.renderer.render(this.scene, this.camera); requestAnimationFrame(loop); };
    loop();
  }

  resize() {
    const w = this.el.clientWidth || 1, h = this.el.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  setModel(id, mesh, color, { opacity = 1 } = {}) {
    this.removeModel(id);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(mesh.positions, 3));
    g.setIndex(mesh.indices);
    g.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({
      color, metalness: 0.25, roughness: 0.55, side: THREE.DoubleSide,
      transparent: opacity < 1, opacity, depthWrite: opacity >= 1,
    });
    const m = new THREE.Mesh(g, mat);
    const wire = new THREE.LineSegments(new THREE.WireframeGeometry(g), new THREE.LineBasicMaterial({ color: 0x9fb3c8, transparent: true, opacity: 0.35 }));
    wire.visible = this.wire;
    const group = new THREE.Group(); group.add(m); group.add(wire);
    this.scene.add(group);
    this.models.set(id, { group, mesh: m, wire, bbox: mesh.bbox });
    this.updateGrid();
  }

  removeModel(id) {
    const e = this.models.get(id); if (!e) return;
    this.scene.remove(e.group);
    e.group.traverse((o) => { o.geometry && o.geometry.dispose(); o.material && o.material.dispose(); });
    this.models.delete(id);
  }

  setVisible(id, v) { const e = this.models.get(id); if (e) e.group.visible = v; }
  setOpacity(id, op) {
    const e = this.models.get(id); if (!e) return;
    e.mesh.material.transparent = op < 1; e.mesh.material.opacity = op; e.mesh.material.depthWrite = op >= 1; e.mesh.material.needsUpdate = true;
  }
  setWire(on) { this.wire = on; for (const e of this.models.values()) e.wire.visible = on; }

  bounds() {
    const b = new THREE.Box3();
    for (const e of this.models.values()) if (e.group.visible) b.expandByObject(e.group);
    if (this.bpGroup.visible) b.expandByObject(this.bpGroup);
    return b.isEmpty() ? new THREE.Box3(new THREE.Vector3(-500, -500, -500), new THREE.Vector3(500, 500, 500)) : b;
  }

  updateGrid() {
    const b = this.bounds(); const s = b.getSize(new THREE.Vector3()); const size = Math.max(s.x, s.y, s.z) * 2;
    if (this.grid) this.scene.remove(this.grid);
    const step = Math.pow(10, Math.floor(Math.log10(size / 10)));
    const n = Math.max(2, Math.round(size / step));
    this.grid = new THREE.GridHelper(n * step, n, 0x33414e, 0x222b34);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.position.set((b.min.x + b.max.x) / 2, (b.min.y + b.max.y) / 2, b.min.z);
    this.scene.add(this.grid);
    this.axes.scale.setScalar(size / 8 / 100);
  }

  fit(dir = null) {
    const b = this.bounds(); const c = b.getCenter(new THREE.Vector3()); const r = b.getSize(new THREE.Vector3()).length() / 2 || 1;
    const d = dir || this.camera.position.clone().sub(this.controls.target).normalize();
    const dist = r / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * 1.1;
    this.controls.target.copy(c);
    this.camera.position.copy(c.clone().add(d.multiplyScalar(dist)));
    this.camera.near = dist / 1000; this.camera.far = dist * 100; this.camera.updateProjectionMatrix();
  }

  view(name) {
    const dirs = { top: [0, 0, 1], side: [0, -1, 0], front: [1, 0, 0] };
    const v = new THREE.Vector3(...dirs[name]);
    if (name === 'top') v.add(new THREE.Vector3(0, -1e-3, 0)).normalize();
    this.fit(v);
  }

  showControlNet(nets) {
    this.netGroup.clear();
    if (!nets) return;
    for (const n of nets) {
      const [nu, nv] = n.shape, P = n.points;
      const pts = [];
      for (let i = 0; i < nu; i++) for (let j = 0; j < nv - 1; j++) pts.push(...P[i * nv + j], ...P[i * nv + j + 1]);
      for (let j = 0; j < nv; j++) for (let i = 0; i < nu - 1; i++) pts.push(...P[i * nv + j], ...P[(i + 1) * nv + j]);
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
      this.netGroup.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xf5b74a, transparent: true, opacity: 0.7 })));
      const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.Float32BufferAttribute(P.flat(), 3));
      this.netGroup.add(new THREE.Points(pg, new THREE.PointsMaterial({ color: 0xf5b74a, size: 4, sizeAttenuation: false })));
    }
  }

  showKeepIns(list) {
    this.keepGroup.clear();
    const mat = () => new THREE.MeshBasicMaterial({ color: 0xff6b6b, transparent: true, opacity: 0.22, depthWrite: false });
    const edge = (geo, obj) => { const l = new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: 0xff6b6b })); obj.add(l); };
    for (const k of list) {
      let o;
      if (k.type === 'box' && k.center && k.half_size) {
        const geo = new THREE.BoxGeometry(2 * k.half_size[0], 2 * k.half_size[1], 2 * k.half_size[2]);
        o = new THREE.Mesh(geo, mat()); edge(geo, o); o.position.set(...k.center);
      } else if (k.type === 'sphere' && k.center && k.radius) {
        o = new THREE.Mesh(new THREE.SphereGeometry(k.radius, 32, 16), mat()); o.position.set(...k.center);
      } else if (k.type === 'cylinder' && k.a && k.b && k.radius) {
        const a = new THREE.Vector3(...k.a), b = new THREE.Vector3(...k.b), len = a.distanceTo(b);
        const geo = new THREE.CylinderGeometry(k.radius, k.radius, len, 32);
        o = new THREE.Mesh(geo, mat()); edge(geo, o);
        o.position.copy(a.clone().add(b).multiplyScalar(0.5));
        o.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), b.clone().sub(a).normalize());
      } else if (k.type === 'auto' && k.bbox) {
        const [x0, y0, z0, x1, y1, z1] = k.bbox, f = k.frac;
        const geo = new THREE.BoxGeometry((x1 - x0) * f, (y1 - y0) * f, (z1 - z0) * f);
        o = new THREE.Mesh(geo, mat()); edge(geo, o); o.position.set((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2);
      }
      if (o) this.keepGroup.add(o);
    }
  }

  showBlueprintCurves(curves) {
    this.bpGroup.clear();
    const colors = { top: 0x3aa0ff, side: 0x3ccf8e, front: 0xe05ad6 };
    for (const c of curves) {
      const pts = c.samples3d.flat();
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
      this.bpGroup.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color: colors[c.view] || 0xffffff })));
    }
    this.updateGrid();
  }
}
