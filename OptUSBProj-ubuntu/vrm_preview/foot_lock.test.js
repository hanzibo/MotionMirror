import assert from 'node:assert/strict';
import test from 'node:test';
import { Group, Vector3 } from 'three';
import { createFootLock, createLiveFootLock } from './foot_lock.js';
import { createFootGrounding } from './foot_ground.js';
import { replaySampler } from './replay.js';

test('anchors the support toe independent of seek order and preserves foot orientation', () => {
  const actor = new Group();
  const bones = {};
  for (const side of ['left', 'right']) {
    let parent = actor;
    for (const [name, x, y, z] of [
      ['UpperLeg', side === 'left' ? -0.2 : 0.2, 0.85, 0],
      ['LowerLeg', 0, -0.4, 0.08], ['Foot', 0, -0.4, -0.08], ['Toes', 0, -0.04, 0.15],
    ]) {
      const bone = new Group();
      bone.position.set(x, y, z);
      parent.add(bone);
      parent = bone;
      bones[side + name] = bone;
    }
  }
  const frames = Array.from({ length: 11 }, (_, i) => [i / 10, i / 100, 0, 0]);
  const replay = { support: { left: [[0, 1]], right: [] }, sample: replaySampler({ frames, parts: [] }) };
  const humanoid = { getNormalizedBoneNode: (name) => bones[name] };
  const retarget = () => Object.values(bones).forEach((bone) => bone.quaternion.identity());
  const lock = createFootLock(humanoid, actor, retarget, replay);
  function sampleAt(time) {
    const frame = replay.sample(time);
    actor.position.x = frame.x;
    retarget();
    lock(time, frame, 'forward');
    const direction = new Vector3(0, 0, 1);
    bones.leftFoot.getWorldDirection(direction);
    assert.ok(direction.distanceTo(new Vector3(0, 0, 1)) < 1e-8);
    assert.equal(actor.position.x, frame.x);
    return bones.leftToes.getWorldPosition(new Vector3());
  }
  const late = sampleAt(0.8);
  assert.ok(late.distanceTo(sampleAt(0.2)) < 1e-8);
  assert.ok(Math.abs(late.x + 0.15) < 1e-8);
  assert.ok(Math.abs(sampleAt(0).x + 0.2) < 1e-8);
  assert.ok(Math.abs(sampleAt(1).x + 0.1) < 1e-8);
});

test('live crouch plants both feet on a raised floor and releases the lifted foot', () => {
  const actor = new Group();
  const hips = new Group();
  hips.position.y = 0.85;
  actor.add(hips);
  const bones = { hips };
  for (const side of ['left', 'right']) {
    let parent = hips;
    for (const [name, x, y, z] of [
      ['UpperLeg', side === 'left' ? -0.15 : 0.15, 0, 0],
      ['LowerLeg', 0, -0.4, 0], ['Foot', 0, -0.4, 0], ['Toes', 0, -0.05, 0.15],
    ]) {
      const bone = new Group();
      bone.position.set(x, y, z);
      parent.add(bone);
      parent = bone;
      bones[side + name] = bone;
    }
  }
  const floor = 0.42;
  const toeY = (side) => bones[side + 'Toes'].getWorldPosition(new Vector3()).y;
  const humanoid = { getNormalizedBoneNode: (name) => bones[name], update() {} };
  const lock = createLiveFootLock(humanoid, actor);
  const grounding = createFootGrounding(actor, humanoid, actor);
  function pose(drop, supported, lifted = false, dt = 0.12) {
    actor.position.y = floor - drop;
    for (const side of ['left', 'right']) {
      const angle = lifted && side === 'left' ? 1.1 : drop ? Math.PI / 4 : 0;
      bones[side + 'UpperLeg'].rotation.x = -angle;
      bones[side + 'LowerLeg'].rotation.x = 2 * angle;
      bones[side + 'Foot'].rotation.x = -angle;
    }
    const uncorrectedLeftY = toeY('left');
    const offsets = lock.targets(supported, dt, floor);
    grounding.apply(floor, dt, offsets, supported);
    return uncorrectedLeftY;
  }
  assert.ok(Math.abs(lock.standingHeight - 0.85) < 1e-8);
  pose(0, [true, true]);
  pose(0.18, [true, true]);
  for (const side of ['left', 'right']) assert.ok(Math.abs(toeY(side) - floor) < 1e-5);
  assert.ok(Math.abs(hips.getWorldPosition(new Vector3()).y - (floor + 0.85 - 0.18)) < 1e-8);
  const swingY = pose(0.18, [false, true], true, 1 / 60);
  assert.ok(swingY > floor + 0.1);
  assert.ok(Math.abs(toeY('left') - swingY) < 1e-5);
  assert.ok(Math.abs(toeY('right') - floor) < 1e-5);
  pose(0, [true, true]);
  for (const side of ['left', 'right']) assert.ok(Math.abs(toeY(side) - floor) < 1e-5);
});
