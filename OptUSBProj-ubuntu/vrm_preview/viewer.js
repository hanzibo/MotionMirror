import { CanvasTexture, Color, DirectionalLight, GridHelper, Group, HemisphereLight, Mesh, MeshBasicMaterial, PerspectiveCamera, PlaneGeometry, Scene, Vector3, WebGLRenderer } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { createRetargeter } from './retarget.js';
import { createStageMotion, readStage } from './stage.js';
import { parseReplay, replaySampler } from './replay.js';
import { createFootLock, createLiveFootLock } from './foot_lock.js';
import { createFootGrounding } from './foot_ground.js';
import { createLiveMotion } from './live_motion.js';

const modelStatus = document.getElementById('model');
const poseStatus = document.getElementById('pose');

function readAsset(url) {
  return new Promise((resolve, reject) => {
    // Qt WebEngine supports local-file XHR. Chromium fetch rejects file: URLs.
    const request = new XMLHttpRequest();
    request.open('GET', url);
    request.responseType = 'arraybuffer';
    request.onload = () => request.response?.byteLength ? resolve(request.response) : reject(new Error('文件为空'));
    request.onerror = () => reject(new Error('无法读取文件'));
    request.send();
  });
}

function makeContactShadow() {
  const image = document.createElement('canvas');
  image.width = image.height = 64;
  const ctx = image.getContext('2d');
  const fade = ctx.createRadialGradient(32, 32, 3, 32, 32, 32);
  fade.addColorStop(0, 'rgba(30,21,30,0.40)');
  fade.addColorStop(1, 'rgba(30,21,30,0)');
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, 64, 64);
  const shadow = new Mesh(new PlaneGeometry(1.04, 0.85), new MeshBasicMaterial({
    map: new CanvasTexture(image), transparent: true, depthWrite: false, polygonOffset: true,
    polygonOffsetFactor: -1, polygonOffsetUnits: -1,
  }));
  shadow.rotation.x = -Math.PI / 2;
  return shadow;
}

function start(bridge) {
  const canvas = document.getElementById('stage');
  const renderer = new WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(1);
  const scene = new Scene();
  const comparisonLight = new HemisphereLight(0xfff9ed, 0x74819d, 2.4);
  const grid = new GridHelper(5, 20, 0x455064, 0x2d3544);
  const actor = new Group();
  const studioLights = new Group();
  studioLights.add(new HemisphereLight(0xfffaf5, 0xbfb0ba, 1.85));
  for (const [color, intensity, position] of [
    [0xfff3e9, 0.95, [-1.3, 0.8, 3]],
    [0xfff8f5, 0.62, [0.8, -0.6, 3]],
    [0xc8d7ff, 0.30, [1.5, 1, -2]],
  ]) {
    const light = new DirectionalLight(color, intensity);
    light.position.set(...position);
    studioLights.add(light, light.target);
  }
  actor.add(studioLights);
  const contact = makeContactShadow();
  contact.layers.set(1);
  const roomLighting = new Group();
  const windowLight = new DirectionalLight(0xffe8cf, 1.05);
  windowLight.position.set(-2, 5, 4);
  roomLighting.add(windowLight, new HemisphereLight(0xfff3e2, 0x847487, 1.55));
  roomLighting.traverse((node) => node.layers.set(1));
  scene.add(comparisonLight, roomLighting, contact, actor, grid);
  const camera = new PerspectiveCamera(34, 1, 0.05, 100);
  const controls = new OrbitControls(camera, canvas);
  controls.minDistance = 0.5;
  controls.maxDistance = 10;
  controls.maxPolarAngle = Math.PI * 0.49;
  const movement = createStageMotion(canvas, actor, camera, controls);
  let height = 1.7;
  let portrait = false;
  function reset() {
    movement.placeView(height, portrait);
  }
  reset();
  document.getElementById('reset').onclick = () => {
    portrait = false;
    portraitButton.setAttribute('aria-pressed', 'false');
    reset();
  };
  function resize() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  }
  new ResizeObserver(resize).observe(canvas);
  resize();

  const loader = new GLTFLoader();
  loader.register((parser) => new VRMLoaderPlugin(parser));
  let avatar;
  let springBones;
  let blinkNames = [];
  let smileName;
  let blinkAt = Infinity;
  let smiling = false;
  let smileWeight = 0;
  let retarget;
  let rotations = {};
  let sequence = -1;
  const mode = document.getElementById('mode');
  const demoControls = document.getElementById('demo-controls');
  const roomControls = document.getElementById('room-controls');
  const sceneStatus = document.getElementById('scene-status');
  const home = document.getElementById('home');
  const replayControls = document.getElementById('replay-controls');
  const replaySlider = document.getElementById('replay-time');
  const replayPlay = document.getElementById('replay-play');
  const replayClock = document.getElementById('replay-clock');
  const replayError = document.getElementById('replay-error');
  const replayLock = document.getElementById('replay-lock');
  const portraitButton = document.getElementById('portrait');
  const smileButton = document.getElementById('smile');
  const springs = document.getElementById('springs');
  const liveControls = document.getElementById('live-controls');
  const liveTiming = document.getElementById('live-timing');
  const liveFps = document.getElementById('live-fps');
  const liveSaveStatus = document.getElementById('live-save-status');
  const liveLock = document.getElementById('live-lock');
  const liveMotion = createLiveMotion();
  let liveFootLock;
  let footGrounding;
  let liveMode = false;
  let liveGeneration = 0;
  let livePending;
  let liveScale = 0.8;
  let fpsStart = 0;
  let fpsFrames = 0;
  let fpsBalance = 0;
  const neutral = document.getElementById('hand-neutral');
  const isDemo = () => mode.value !== 'tracking';
  const isLive = () => mode.value === 'live';
  const isRoom = () => mode.value === 'room' || isLive();
  const roomLoader = new GLTFLoader();
  const defaultRoom = new URL('scenes/afternoon-studio.glb', document.baseURI).href;
  let room;
  let roomRequest = 0;
  let loadingRoom = false;
  let replay;
  let replayRequest = 0;
  let replayTime = 0;
  let replayPlaying = false;
  let footLock;
  const replayActive = () => mode.value === 'room' && Boolean(replay);

  function updateFootLock() {
    const hasSupport = replay && Object.values(replay.support).some((spans) => spans.length > 0);
    footLock = hasSupport && avatar ? createFootLock(avatar.humanoid, actor, retarget, replay) : undefined;
    document.getElementById('replay-support').hidden = !hasSupport;
  }

  function pauseReplay() {
    replayPlaying = false;
    replayPlay.textContent = '播放';
  }

  function updateReplayUI() {
    const active = replayActive();
    replayControls.hidden = !active;
    document.getElementById('walking-help').hidden = active || isLive();
    home.hidden = active || isLive();
    if (!active) pauseReplay();
    if (!active && replay) {
      poseStatus.textContent = '';
      sequence = -1;
    }
  }

  async function loadReplay(url) {
    if (!url) return;
    const request = ++replayRequest;
    replayError.hidden = true;
    try {
      const bytes = await readAsset(url);
      if (request !== replayRequest) return;
      if (bytes.byteLength > 32 * 1024 * 1024) throw new Error('回放文件超过 32 MiB');
      const data = parseReplay(JSON.parse(new TextDecoder().decode(bytes)));
      replay = { ...data, sample: replaySampler(data) };
      updateFootLock();
      replayTime = 0;
      pauseReplay();
      replaySlider.max = String(data.duration);
      replaySlider.step = 'any';
      mode.value = 'room';
      updateMode();
    } catch (error) {
      if (request !== replayRequest) return;
      replayError.textContent = `回放打开失败：${error.message}`;
      replayError.hidden = false;
    }
  }

  replayPlay.onclick = () => {
    if (replayPlaying) {
      pauseReplay();
    } else {
      if (replayTime >= replay.duration) replayTime = 0;
      replayPlaying = true;
      replayPlay.textContent = '暂停';
    }
  };
  replaySlider.oninput = () => {
    pauseReplay();
    replayTime = Number(replaySlider.value);
  };
  document.getElementById('replay-close').onclick = () => {
    ++replayRequest;
    replayError.hidden = true;
    replay = undefined;
    updateFootLock();
    movement.reset();
    sequence = -1;
    poseStatus.textContent = '';
    updateReplayUI();
    reset();
  };

  function showRoom() {
    const active = isRoom() && Boolean(room);
    if (room) room.root.visible = active;
    contact.visible = active && Boolean(avatar);
    roomLighting.visible = active;
    home.disabled = !active;
    controls.enablePan = !active;
    movement.use(active ? room.options : undefined);
    liveFootLock?.reset();
    footGrounding?.reset();
    reset();
  }

  async function loadRoom(url) {
    const id = ++roomRequest;
    loadingRoom = true;
    sceneStatus.textContent = '正在加载布景…';
    let gltf;
    try {
      const bytes = await readAsset(url);
      if (id !== roomRequest) return;
      gltf = await roomLoader.parseAsync(bytes, new URL('.', url).href);
      if (id !== roomRequest) {
        VRMUtils.deepDispose(gltf.scene);
        return;
      }
      const options = readStage(gltf.scene);
      if (room) {
        room.root.removeFromParent();
        VRMUtils.deepDispose(room.root);
      }
      room = { root: gltf.scene, options };
      scene.add(room.root);
      showRoom();
      sceneStatus.textContent = url === defaultRoom ? '午后工作室' : decodeURIComponent(new URL(url).pathname.split('/').pop());
    } catch (error) {
      if (gltf && room?.root !== gltf.scene) VRMUtils.deepDispose(gltf.scene);
      if (id === roomRequest) sceneStatus.textContent = `布景加载失败：${error.message}`;
    } finally {
      if (id === roomRequest) loadingRoom = false;
    }
  }

  home.onclick = () => { movement.reset(); reset(); canvas.focus(); };
  document.getElementById('live-calibrate').onclick = () => {
    ++liveGeneration;
    livePending = undefined;
    liveTiming.textContent = '';
    liveSaveStatus.hidden = true;
    liveMotion.reset();
    bridge.calibrateLive();
  };
  document.getElementById('live-save').onclick = () => bridge.saveLiveTrace((status) => {
    liveSaveStatus.textContent = status;
    liveSaveStatus.hidden = false;
  });
  liveLock.onchange = () => {
    liveFootLock?.reset();
  };
  bridge.sceneChanged.connect((url) => {
    if (!isLive()) mode.value = 'room';
    loadRoom(url);
    updateMode();
  });

  function updateSpringBones() {
    if (!avatar || !springBones) return;
    const active = isDemo() && springs.checked;
    if (active === Boolean(avatar.springBoneManager)) return;
    avatar.scene.updateMatrixWorld(true);
    springBones.reset();
    // Keep the normal VRM update path for expressions, materials and constraints.
    avatar.springBoneManager = active ? springBones : undefined;
  }

  function resetExpression() {
    smiling = false;
    smileWeight = 0;
    smileButton.setAttribute('aria-pressed', 'false');
    blinkAt = performance.now() + 1600;
    const expressions = avatar?.expressionManager;
    if (smileName) expressions.setValue(smileName, 0);
    for (const name of blinkNames) expressions.setValue(name, 0);
  }

  function updateMode() {
    const demo = isDemo();
    if (liveMode !== isLive()) {
      liveMode = isLive();
      ++liveGeneration;
      sequence = -1;
      livePending = undefined;
      liveMotion.reset();
      liveTiming.textContent = '';
      liveFps.textContent = '';
      liveScale = 0.8;
      fpsStart = fpsFrames = fpsBalance = 0;
      bridge.setLiveEnabled(liveMode);
    }
    demoControls.hidden = !demo;
    roomControls.hidden = !isRoom();
    liveControls.hidden = !liveMode;
    updateReplayUI();
    scene.background = new Color(isRoom() ? 0x343c45 : demo ? 0x393044 : 0x171b23);
    comparisonLight.visible = grid.visible = !demo;
    studioLights.visible = demo;
    renderer.setPixelRatio(isLive() ? liveScale : demo ? Math.min(window.devicePixelRatio || 1, 1.5) : 1);
    if (!demo) {
      portrait = false;
      portraitButton.setAttribute('aria-pressed', 'false');
    }
    showRoom();
    if (isRoom() && !room && !loadingRoom) loadRoom(defaultRoom);
    retarget?.(rotations, neutral.value);
    resetExpression();
    updateSpringBones();
  }
  mode.onchange = updateMode;
  springs.onchange = updateSpringBones;
  smileButton.onclick = () => {
    smiling = !smiling;
    smileButton.setAttribute('aria-pressed', String(smiling));
  };
  portraitButton.onclick = () => {
    portrait = !portrait;
    portraitButton.setAttribute('aria-pressed', String(portrait));
    reset();
  };
  smileButton.disabled = springs.disabled = true;
  updateMode();

  function animateExpression(now, dt) {
    if (!isDemo() || !avatar?.expressionManager) return;
    const expressions = avatar.expressionManager;
    const elapsed = now - blinkAt;
    if (elapsed >= 180) blinkAt = now + 2600 + Math.random() * 2400;
    const blink = elapsed > 0 && elapsed < 180 ? Math.sin(Math.PI * elapsed / 180) : 0;
    for (const name of blinkNames) expressions.setValue(name, blink);
    if (smileName) {
      smileWeight += ((smiling ? 0.75 : 0) - smileWeight) * (1 - Math.exp(-12 * dt));
      expressions.setValue(smileName, smileWeight);
    }
  }

  neutral.onchange = () => retarget?.(rotations, neutral.value);
  let loadId = 0;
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
      const bytes = await readAsset(url);
      if (id !== loadId) return;
      gltf = await loader.parseAsync(bytes, new URL('.', url).href);
      if (id !== loadId) {
        VRMUtils.deepDispose(gltf.scene);
        return;
      }
      const vrm = gltf.userData.vrm;
      if (!vrm) throw new Error('文件缺少 VRM 人体定义');
      const apply = createRetargeter(vrm);
      height = Math.max(0.5, vrm.humanoid.getRawBoneNode('head').getWorldPosition(new Vector3()).y * 1.12);
      if (avatar) {
        avatar.scene.removeFromParent();
        VRMUtils.deepDispose(avatar.scene);
      }
      VRMUtils.rotateVRM0(vrm);
      actor.add(vrm.scene);
      avatar = vrm;
      liveFootLock = createLiveFootLock(vrm.humanoid, actor);
      footGrounding = createFootGrounding(vrm.scene, vrm.humanoid, actor);
      springBones = vrm.springBoneManager;
      springs.disabled = !springBones?.joints.size;
      const expressions = vrm.expressionManager;
      blinkNames = expressions?.getExpression('blink') ? ['blink'] :
        ['blinkLeft', 'blinkRight'].filter((name) => expressions?.getExpression(name));
      smileName = expressions?.getExpression('happy') ? 'happy' : null;
      smileButton.disabled = !smileName;
      resetExpression();
      updateSpringBones();
      retarget = apply;
      updateFootLock();
      retarget(rotations, neutral.value);
      sequence = -1;
      reset();
      contact.visible = isRoom() && Boolean(room);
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
  bridge.replayChanged.connect(loadReplay);
  bridge.replayUrl(loadReplay);
  function acknowledgeLive(seq, rendered) {
    if (livePending !== seq) return;
    livePending = undefined;
    const generation = liveGeneration;
    bridge.liveConsumed(seq, rendered, (message) => {
      if (message && generation === liveGeneration) liveTiming.textContent = message;
    });
  }
  bridge.liveChanged.connect((raw) => {
    if (!isLive()) return;
    const packet = JSON.parse(raw);
    livePending = packet.seq;
    liveMotion.receive(packet);
    const supported = packet.frame?.support.map((locked, side) => locked ? (side === 0 ? '左' : '右') : '').filter(Boolean);
    const status = packet.status || (liveLock.checked && supported?.length
      ? `实时跟随 · 锁定${supported.join('、')}脚` : '实时跟随');
    if (poseStatus.textContent !== status) poseStatus.textContent = status;
    if (!packet.frame || document.hidden || !room || !avatar) acknowledgeLive(packet.seq, false);
  });
  document.addEventListener('visibilitychange', () => {
    fpsStart = fpsFrames = fpsBalance = 0;
    if (document.hidden && livePending !== undefined) acknowledgeLive(livePending, false);
  });

  function updateLiveFps(now) {
    if (!fpsStart) {
      fpsStart = now;
      return;
    }
    fpsFrames++;
    const interval = now - fpsStart;
    if (interval < 1000) return;
    const fps = 1000 * fpsFrames / interval;
    fpsStart = now;
    fpsFrames = 0;
    if (fps < 48) fpsBalance = Math.min(0, fpsBalance) - 1;
    else if (fps > 56) fpsBalance = Math.max(0, fpsBalance) + 1;
    else fpsBalance = 0;
    const previous = liveScale;
    if (fpsBalance <= -2) liveScale = Math.max(0.65, liveScale - 0.1);
    if (fpsBalance >= 4) liveScale = Math.min(1, liveScale + 0.1);
    if (Math.abs(previous - liveScale) > 0.001) {
      renderer.setPixelRatio(liveScale);
      fpsBalance = 0;
    }
    liveFps.textContent = `画面 ${Math.round(fps)} FPS · 渲染比例 ${Math.round(liveScale * 100)}%`;
  }

  function render() {
    if (!isRoom() || !room) {
      renderer.render(scene, camera);
      return;
    }
    // Retain the room depth when drawing the avatar, but use its own portrait lighting.
    camera.layers.set(1);
    renderer.render(scene, camera);
    const background = scene.background;
    scene.background = null;
    renderer.autoClear = false;
    camera.layers.set(0);
    renderer.render(scene, camera);
    renderer.autoClear = true;
    scene.background = background;
  }

  let lastPaint = 0;
  let lastPoll = 0;
  let roomPose;
  function tick(now) {
    requestAnimationFrame(tick);
    if (document.hidden || (!isRoom() && now - lastPaint < 32)) return;
    const dt = Math.min(0.1, (now - lastPaint) / 1000);
    lastPaint = now;
    if (!isLive() && retarget && !inFlight && now - lastPoll >= 32) {
      lastPoll = now;
      inFlight = true;
      const generation = liveGeneration;
      const receive = (raw) => {
        inFlight = false;
        if (!raw || generation !== liveGeneration) return;
        const frame = JSON.parse(raw);
        sequence = frame.seq;
        if (frame.rotations) {
          rotations = frame.rotations;
          if (!isRoom()) retarget(rotations, neutral.value);
        }
        if (!replayActive()) poseStatus.textContent = [frame.source, frame.status].filter(Boolean).join(' · ');
      };
      bridge.latest(sequence, receive);
    }
    let renderedSequence;
    if (isRoom()) {
      let frame;
      if (isLive()) {
        if (room && avatar) renderedSequence = liveMotion.update(dt);
        frame = liveMotion.frame;
      } else if (replayActive()) {
        if (replayPlaying && room && avatar) {
          replayTime = Math.min(replay.duration, replayTime + dt);
          if (replayTime >= replay.duration) pauseReplay();
        }
        replaySlider.value = replayTime;
        replayClock.textContent = `${replayTime.toFixed(2)} / ${replay.duration.toFixed(2)} 秒`;
        frame = replay.sample(replayTime);
        poseStatus.textContent = `${replay.name}${frame.held ? ' · 缺帧，保持姿态' : ''}`;
      }
      const verticalOffset = isLive() && liveFootLock ? frame.pelvisHeight * liveFootLock.standingHeight : 0;
      movement.update(dt, height, portrait, frame, verticalOffset);
      const sample = frame?.rotations ?? movement.samplePose(rotations);
      if (sample !== rotations || sample !== roomPose) retarget?.(sample, neutral.value);
      if (isLive() && room) {
        if (frame.resetContact) {
          liveFootLock?.reset();
          footGrounding?.reset();
        }
        const contactDt = liveMotion.tracking ? dt : 0;
        const lockOffsets = liveLock.checked
          ? liveFootLock?.targets(frame.support, contactDt, movement.floorY) : undefined;
        footGrounding?.apply(movement.floorY, contactDt, lockOffsets, frame.support);
        frame.resetContact = false;
      } else if (frame && room && !frame.held && replayLock.checked) {
        footLock?.(replayTime, frame, neutral.value);
      }
      roomPose = sample;
      contact.position.copy(actor.position);
      contact.position.y = movement.floorY + 0.026;
    } else {
      roomPose = undefined;
      controls.update();
    }
    animateExpression(now, dt);
    avatar?.update(dt);
    render();
    if (isLive() && room && avatar) updateLiveFps(now);
    if (renderedSequence !== undefined) acknowledgeLive(renderedSequence, true);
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
