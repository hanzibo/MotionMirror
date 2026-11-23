import { Color, GridHelper, HemisphereLight, PerspectiveCamera, Scene, Vector3, WebGLRenderer } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { createRetargeter } from './retarget.js';

const modelStatus = document.getElementById('model');
const poseStatus = document.getElementById('pose');

function readModel(url) {
  return new Promise((resolve, reject) => {
    // Qt WebEngine supports local-file XHR. Chromium fetch rejects file: URLs.
    const request = new XMLHttpRequest();
    request.open('GET', url);
    request.responseType = 'arraybuffer';
    request.onload = () => request.response?.byteLength ? resolve(request.response) : reject(new Error('文件为空'));
    request.onerror = () => reject(new Error('无法读取模型文件'));
    request.send();
  });
}

function start(bridge) {
  const canvas = document.getElementById('stage');
  const renderer = new WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(1);
  const scene = new Scene();
  scene.background = new Color(0x171b23);
  scene.add(new HemisphereLight(0xfff9ed, 0x74819d, 2.4));
  scene.add(new GridHelper(5, 20, 0x455064, 0x2d3544));
  const camera = new PerspectiveCamera(34, 1, 0.05, 30);
  const controls = new OrbitControls(camera, canvas);
  controls.minDistance = 0.5;
  controls.maxDistance = 10;
  function reset(height = 1.7) {
    controls.target.set(0, height / 2, 0);
    camera.position.set(0, height / 2, height * 2.25);
    controls.update();
  }
  let height = 1.7;
  reset();
  document.getElementById('reset').onclick = () => reset(height);
  function resize() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  const loader = new GLTFLoader();
  // Secondary hair/accessory physics is unnecessary for the motion comparison.
  loader.register((parser) => new VRMLoaderPlugin(parser, { springBonePlugin: { name: 'VRMSpringBoneLoaderPlugin', afterRoot() {} } }));
  let avatar;
  let retarget;
  let rotations = {};
  const neutral = document.getElementById('hand-neutral');
  neutral.onchange = () => retarget?.(rotations, neutral.value);
  let loadId = 0;
  let sequence = -1;
  let inFlight = false;
  async function load(url) {
    const id = ++loadId;
    if (!url) {
      modelStatus.textContent = '请选择 VRM 模型';
      return;
    }
    modelStatus.textContent = '正在加载 VRM…';
    let gltf;
    try {
      const bytes = await readModel(url);
      if (id !== loadId) return;
      gltf = await loader.parseAsync(bytes, new URL('.', url).href);
      if (id !== loadId) {
        VRMUtils.deepDispose(gltf.scene);
        return;
      }
      const vrm = gltf.userData.vrm;
      if (!vrm) throw new Error('文件缺少 VRM 人体定义');
      const apply = createRetargeter(vrm);
      height = vrm.humanoid.getRawBoneNode('head').getWorldPosition(new Vector3()).y * 1.12;
      if (avatar) {
        scene.remove(avatar.scene);
        VRMUtils.deepDispose(avatar.scene);
      }
      VRMUtils.rotateVRM0(vrm);
      scene.add(vrm.scene);
      avatar = vrm;
      retarget = apply;
      retarget(rotations, neutral.value);
      sequence = -1;
      reset(Math.max(0.5, height));
      // Skinned meshes use their rest-pose bounds, which can clip moved limbs.
      avatar.scene.traverse((object) => { if (object.isSkinnedMesh) object.frustumCulled = false; });
      modelStatus.textContent = 'VRM 已加载';
    } catch (error) {
      if (gltf) VRMUtils.deepDispose(gltf.scene);
      if (id === loadId) modelStatus.textContent = `加载失败：${error.message}`;
    }
  }

  bridge.modelChanged.connect(load);
  bridge.modelUrl(load);
  let lastPaint = 0;
  function tick(now) {
    requestAnimationFrame(tick);
    if (document.hidden || now - lastPaint < 32) return;
    const dt = Math.min(0.1, (now - lastPaint) / 1000);
    lastPaint = now;
    if (retarget && !inFlight) {
      inFlight = true;
      bridge.latest(sequence, (raw) => {
        inFlight = false;
        if (!raw) return;
        const frame = JSON.parse(raw);
        sequence = frame.seq;
        if (frame.rotations) {
          rotations = frame.rotations;
          retarget(rotations, neutral.value);
        }
        poseStatus.textContent = [frame.source, frame.status].filter(Boolean).join(' · ');
      });
    }
    avatar?.update(dt);
    renderer.render(scene, camera);
  }
  requestAnimationFrame(tick);
}

try {
  if (!globalThis.qt?.webChannelTransport || typeof QWebChannel === 'undefined') {
    throw new Error('请从 WT901 的「动捕预览」打开');
  }
  new QWebChannel(qt.webChannelTransport, (channel) => {
    try { start(channel.objects.poseBridge); }
    catch (error) { modelStatus.textContent = error.message; }
  });
} catch (error) {
  modelStatus.textContent = error.message;
}
