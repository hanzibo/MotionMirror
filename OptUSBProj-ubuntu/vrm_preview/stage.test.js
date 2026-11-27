import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { Group, PerspectiveCamera, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { createStageMotion, readStage } from './stage.js';

function loadStage() {
  const file = readFileSync(new URL('./scenes/afternoon-studio.glb', import.meta.url));
  return new GLTFLoader().parseAsync(Uint8Array.from(file).buffer, '');
}

test('studio GLB supplies a valid spawn, boundaries and invisible collision boxes', async () => {
  const { scene } = await loadStage();
  const stage = readStage(scene);
  assert.ok(stage.spawn.distanceTo(new Vector3(0, 0, 0.9)) < 1e-5);
  assert.equal(stage.obstacles.length, 7);
  assert.equal(scene.getObjectByName('COL_floor').visible, false);
  assert.equal(stage.canStand(0, 0), true);
  assert.equal(stage.canStand(0.38, -3.03), false); // sofa
  assert.equal(stage.canStand(5.3, 0), false);
});

test('movement stops at furniture and blends the legs without replacing tracked hand rotations', async () => {
  const { scene } = await loadStage();
  globalThis.window = new EventTarget();
  globalThis.document = new EventTarget();
  const canvas = new EventTarget();
  const camera = new PerspectiveCamera();
  const controls = { target: new Vector3(), update() { camera.lookAt(this.target); } };
  const actor = new Group();
  const motion = createStageMotion(canvas, actor, camera, controls);
  motion.use(readStage(scene));
  controls.target.copy(actor.position).add(new Vector3(0, 1, 0));
  camera.position.copy(controls.target).add(new Vector3(0, 1, 4));
  controls.update();
  const input = (type, code, target) =>
    target.dispatchEvent(Object.assign(new Event(type), { code }));
  input('keydown', 'KeyW', canvas);
  for (let frame = 0; frame < 50; frame++) motion.update(1/60, 1.7, false);
  assert.ok(actor.position.z < 0);
  const tracking = { left_hand: [0, 0.3, 0, 0.954], left_thigh: [0, 0, 0, 1] };
  const walking = motion.samplePose(tracking);
  assert.equal(walking.left_hand, tracking.left_hand);
  assert.notDeepEqual(walking.left_thigh, tracking.left_thigh);
  for (let frame = 0; frame < 180; frame++) motion.update(1/60, 1.7, false);
  assert.ok(actor.position.z < -2.2 && actor.position.z > -2.3, String(actor.position.z));
  input('keyup', 'KeyW', window);
  for (let frame = 0; frame < 70; frame++) motion.update(1/60, 1.7, false);
  assert.equal(motion.samplePose(tracking), tracking);
  motion.reset();
  assert.ok(actor.position.distanceTo(new Vector3(0, 0, 0.9)) < 1e-5);
  const frame = { x: 0.2, z: 0.3, yaw: 0.1 };
  motion.update(1/60, 1.7, false, frame, -0.25);
  assert.ok(actor.position.distanceTo(new Vector3(0.2, motion.floorY - 0.25, 1.2)) < 1e-5);
  motion.update(1/60, 1.7, false, frame);
  assert.equal(actor.position.y, motion.floorY);
});
