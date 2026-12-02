// Three.js preview of an environment package: depth mesh + fallback sphere, camera at the capture origin.
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const MAX_TRANSLATION = 0.3; // matches config render.max_translation

// tanh soft clamp: small moves pass through, large ones saturate at the limit (spec §8.3)
export function softClamp(v, max) {
  const len = v.length();
  if (len < 1e-9) return v;
  return v.multiplyScalar(max * Math.tanh(len / max) / len);
}

export function createViewer(el) {
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(70, 16 / 9, 0.01, 50);
  camera.rotation.order = 'YXZ';
  const loader = new GLTFLoader();
  let root = null;
  let yaw = 0, pitch = 0, yawOffset = 0;
  const offset = new THREE.Vector3();   // user-requested translation (keys)
  let externalPose = null;              // {q: THREE.Quaternion, p: THREE.Vector3} from the live pose feed

  function resize() {
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(el);

  let drag = null;
  el.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY }; el.setPointerCapture(e.pointerId); });
  el.addEventListener('pointerup', () => { drag = null; });
  el.addEventListener('pointermove', e => {
    if (!drag) return;
    yaw += (e.clientX - drag.x) * 0.004;
    pitch = THREE.MathUtils.clamp(pitch + (e.clientY - drag.y) * 0.004, -1.5, 1.5);
    drag = { x: e.clientX, y: e.clientY };
  });
  const keys = new Set();
  el.addEventListener('keydown', e => {
    keys.add(e.key.toLowerCase());
    if (e.key.toLowerCase() === 'r') { yaw = pitch = 0; offset.set(0, 0, 0); }
  });
  el.addEventListener('keyup', e => keys.delete(e.key.toLowerCase()));

  function step(dt) {
    const move = new THREE.Vector3(
      (keys.has('d') || keys.has('arrowright')) - (keys.has('a') || keys.has('arrowleft')), 0,
      (keys.has('s') || keys.has('arrowdown')) - (keys.has('w') || keys.has('arrowup')));
    if (move.lengthSq()) {
      move.applyAxisAngle(new THREE.Vector3(0, 1, 0), yaw + yawOffset).multiplyScalar(dt * 0.4);
      offset.add(move);
      softClamp(offset, MAX_TRANSLATION * 1.5); // keep the raw offset bounded so release feels immediate
    }
    if (externalPose) {
      camera.quaternion.copy(externalPose.q);
      camera.position.copy(externalPose.p);
    } else {
      // drag "grabs" the scene; positive yaw turns left, the same sense as settings.yaw_offset_deg
      camera.rotation.set(pitch, yaw + yawOffset, 0);
      camera.position.copy(softClamp(offset.clone(), MAX_TRANSLATION));
    }
  }

  let last = performance.now();
  renderer.setAnimationLoop(now => {
    step(Math.min((now - last) / 1000, 0.1));
    last = now;
    renderer.render(scene, camera);
  });

  return {
    async load(envId, settings = {}) {
      const gltf = await loader.loadAsync(`/env/${envId}/scene/depth_mesh.glb?t=${Date.now()}`);
      if (root) {
        scene.remove(root);
        root.traverse(o => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose(); });
      }
      root = gltf.scene;
      // unlit: the panorama already contains the room's lighting
      root.traverse(o => {
        if (o.isMesh) o.material = new THREE.MeshBasicMaterial({ map: o.material.map, side: THREE.DoubleSide });
      });
      scene.add(root);
      yawOffset = THREE.MathUtils.degToRad(settings.yaw_offset_deg || 0);
      pitch = THREE.MathUtils.degToRad(settings.default_pitch_deg || 0);
      yaw = 0;
      offset.set(0, 0, 0);
    },
    setPose(pose) { externalPose = pose; },
  };
}
