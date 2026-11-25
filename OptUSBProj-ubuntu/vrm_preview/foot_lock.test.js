import assert from 'node:assert/strict';
import test from 'node:test';
import { Group, Vector3 } from 'three';
import { createFootLock } from './foot_lock.js';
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
