import { Box3, MathUtils, Quaternion, Ray, Vector3 } from 'three';

const up = new Vector3(0, 1, 0);
const pitchAxis = new Vector3(0, 1, 0); // WT901's left axis in forward-left-up coordinates.
const zeroRotation = new Quaternion();
const radius = 0.28;
const walkSpeed = 1.25;
const keys = new Map([
  ['KeyW', 'forward'], ['ArrowUp', 'forward'], ['KeyS', 'back'], ['ArrowDown', 'back'],
  ['KeyA', 'left'], ['ArrowLeft', 'left'], ['KeyD', 'right'], ['ArrowRight', 'right'],
]);

export function readStage(root) {
  root.updateMatrixWorld(true);
  const floor = new Box3();
  const visuals = new Box3();
  const obstacles = [];
  let spawn;
  let explicitSpawn = false;
  root.traverse((node) => {
    if (node.isLight) node.visible = false;
    if (node.name === 'SPAWN') {
      spawn = node.getWorldPosition(new Vector3());
      explicitSpawn = true;
    }
    if (node.isMesh && /^COL_/i.test(node.name)) {
      const bounds = new Box3().setFromObject(node);
      if (node.name.toLowerCase() === 'col_floor') floor.union(bounds);
      else obstacles.push(bounds);
      node.visible = false;
    } else if (node.isMesh) {
      node.layers.set(1);
      visuals.union(new Box3().setFromObject(node));
    }
  });
  const explicitFloor = !floor.isEmpty();
  if (!explicitFloor) floor.copy(visuals);
  if (floor.isEmpty() || floor.max.x - floor.min.x < 2 * radius ||
      floor.max.z - floor.min.z < 2 * radius) throw new Error('场景缺少可行走地面');
  const floorY = spawn?.y ?? (explicitFloor ? floor.max.y : floor.min.y);
  spawn ??= floor.getCenter(new Vector3());
  const walls = obstacles.filter((box) => box.min.y <= floorY + 1.6 && box.max.y > floorY + 0.02);
  function canStand(x, z) {
    if (x < floor.min.x + radius || x > floor.max.x - radius ||
        z < floor.min.z + radius || z > floor.max.z - radius) return false;
    return walls.every(({ min, max }) =>
      x <= min.x - radius || x >= max.x + radius || z <= min.z - radius || z >= max.z + radius);
  }
  if (!canStand(spawn.x, spawn.z)) {
    if (explicitSpawn) throw new Error('SPAWN 位于障碍物内或超出地面');
    const center = spawn.clone();
    search: for (const z of [0.5, 0.25, 0.75, 0.1, 0.9]) {
      for (const x of [0.5, 0.25, 0.75, 0.1, 0.9]) {
        center.x = MathUtils.lerp(floor.min.x, floor.max.x, x);
        center.z = MathUtils.lerp(floor.min.z, floor.max.z, z);
        if (canStand(center.x, center.z)) {
          spawn.copy(center);
          break search;
        }
      }
    }
    if (!canStand(spawn.x, spawn.z)) throw new Error('未找到可用出生点，请在地面上添加 SPAWN');
  }
  spawn.y = floorY;
  return { spawn, canStand, obstacles: walls };
}

export function createStageMotion(canvas, actor, camera, controls) {
  const held = new Set();
  const direction = new Vector3();
  const forward = new Vector3();
  const right = new Vector3();
  const delta = new Vector3();
  const previous = new Vector3();
  const followTarget = new Vector3();
  const viewRay = new Ray();
  const hit = new Vector3();
  const walkAngles = new Quaternion();
  const trackedRotation = new Quaternion();
  const zeroPosition = new Vector3();
  const pose = {};
  const legSamples = {};
  let stage;
  let phase = 0;
  let weight = 0;
  let facing = 0;
  let viewRadius = 0;
  let viewClipped = false;

  canvas.addEventListener('pointerdown', () => canvas.focus({ preventScroll: true }));
  canvas.addEventListener('keydown', (event) => {
    if (!stage || !keys.has(event.code) || event.ctrlKey || event.altKey || event.metaKey) return;
    event.preventDefault();
    held.add(event.code);
  });
  window.addEventListener('keyup', (event) => held.delete(event.code));
  canvas.addEventListener('blur', () => held.clear());
  window.addEventListener('blur', () => held.clear());
  document.addEventListener('visibilitychange', () => held.clear());

  function reset() {
    held.clear();
    phase = weight = facing = 0;
    viewClipped = false;
    actor.position.copy(stage?.spawn ?? zeroPosition);
    actor.rotation.y = 0;
  }

  function placeView(height, portrait) {
    const center = height * (portrait ? 0.78 : stage ? 0.53 : 0.5);
    controls.target.copy(actor.position).addScaledVector(up, center);
    camera.position.copy(controls.target).add(stage
      ? new Vector3(height * (portrait ? 0.13 : 0.68), height * (portrait ? 0.03 : 0.61), height * (portrait ? 1.2 : 2.5))
      : new Vector3(0, 0, Math.max(0.5, height * (portrait ? 1.12 : 2.25))));
    viewClipped = false;
    controls.update();
  }

  function walk(dt) {
    camera.getWorldDirection(forward);
    forward.y = 0;
    if (forward.lengthSq() < 1e-6) forward.set(0, 0, -1);
    forward.normalize();
    right.crossVectors(forward, up);
    direction.set(0, 0, 0);
    for (const action of new Set(Array.from(held, (key) => keys.get(key)))) {
      if (action === 'forward') direction.add(forward);
      if (action === 'back') direction.sub(forward);
      if (action === 'left') direction.sub(right);
      if (action === 'right') direction.add(right);
    }
    previous.copy(actor.position);
    const step = dt * walkSpeed;
    if (direction.lengthSq() && step) {
      direction.normalize();
      // Axis decisions allow sliding along a wall. Short steps prevent tunneling.
      const steps = Math.ceil(step / 0.04);
      delta.copy(direction).multiplyScalar(step / steps);
      for (let i = 0; i < steps; i++) {
        const p = actor.position;
        if (stage.canStand(p.x + delta.x, p.z)) p.x += delta.x;
        if (stage.canStand(p.x, p.z + delta.z)) p.z += delta.z;
      }
      const target = Math.atan2(direction.x, direction.z);
      const turn = MathUtils.euclideanModulo(target - facing + Math.PI, 2 * Math.PI) - Math.PI;
      facing += turn * (1 - Math.exp(-12 * dt));
      actor.rotation.y = facing;
    }
    const distance = previous.distanceTo(actor.position);
    phase = (phase + distance * Math.PI * 2 / 0.92) % (Math.PI * 2);
    weight = MathUtils.damp(weight, step > 0 ? MathUtils.clamp(distance / step, 0, 1) : 0, 11, dt);
  }

  function update(dt, height, portrait, replay, verticalOffset = 0) {
    if (!stage) return;
    if (viewClipped) {
      camera.position.sub(controls.target).setLength(viewRadius).add(controls.target);
      viewClipped = false;
    }
    if (replay) {
      // Offline diagnosis displays recorded travel directly, including overlap with furniture.
      actor.position.copy(stage.spawn);
      actor.position.x += replay.x;
      actor.position.y += verticalOffset;
      actor.position.z += replay.z;
      actor.rotation.y = replay.yaw;
      held.clear();
    } else {
      walk(dt);
    }
    followTarget.copy(actor.position).addScaledVector(up, height * (portrait ? 0.78 : 0.53));
    delta.copy(followTarget).sub(controls.target).multiplyScalar(1 - Math.exp(-9 * dt));
    controls.target.add(delta);
    camera.position.add(delta);
    controls.update();

    viewRay.origin.copy(controls.target);
    viewRay.direction.copy(camera.position).sub(viewRay.origin);
    viewRadius = viewRay.direction.length();
    viewRay.direction.normalize();
    let safeDistance = viewRadius;
    for (const box of stage.obstacles) {
      if (viewRay.intersectBox(box, hit)) {
        safeDistance = Math.min(safeDistance, Math.max(0.12, hit.distanceTo(viewRay.origin) - 0.10));
      }
    }
    if (safeDistance < viewRadius) {
      viewRay.at(safeDistance, camera.position);
      viewClipped = true;
    }
  }

  function samplePose(tracked) {
    if (weight < 0.002) return tracked;
    for (const name of Object.keys(pose)) delete pose[name];
    Object.assign(pose, tracked);
    for (const [side, angle] of [['left', phase], ['right', phase + Math.PI]]) {
      const stride = Math.sin(angle);
      const knee = Math.max(0, Math.cos(angle)) * 0.60;
      const thigh = -0.32 * stride;
      for (const [part, pitch] of [['thigh', thigh], ['calf', thigh + knee], ['foot', 0.10 * stride]]) {
        const name = `${side}_${part}`;
        const sample = tracked[name];
        walkAngles.setFromAxisAngle(pitchAxis, pitch);
        if (sample) trackedRotation.fromArray(sample);
        else trackedRotation.copy(zeroRotation);
        pose[name] = trackedRotation.slerp(walkAngles, weight).toArray(legSamples[name] ??= []);
      }
    }
    return pose;
  }

  return {
    get floorY() { return stage?.spawn.y ?? 0; },
    use(stageOptions) {
      if (stage === stageOptions) return;
      stage = stageOptions;
      reset();
    },
    reset, placeView, update, samplePose,
  };
}
