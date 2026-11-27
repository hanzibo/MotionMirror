import assert from 'node:assert/strict';
import test from 'node:test';
import {
  Bone, BufferGeometry, Float32BufferAttribute, Group, Skeleton, SkinnedMesh,
  Uint16BufferAttribute, Vector3,
} from 'three';
import { createFootGrounding } from './foot_ground.js';

function rig() {
  const actor = new Group();
  const hips = new Bone();
  hips.position.y = 0.85;
  actor.add(hips);
  const bones = { hips };
  for (const side of ['left', 'right']) {
    let parent = hips;
    for (const [name, x, y, z] of [
      ['UpperLeg', side === 'left' ? -0.15 : 0.15, 0, 0],
      ['LowerLeg', 0, -0.4, 0], ['Foot', 0, -0.4, 0], ['Toes', 0, 0, 0.1],
    ]) {
      const bone = new Bone();
      bone.position.set(x, y, z);
      parent.add(bone);
      bones[side + name] = bone;
      parent = bone;
    }
  }
  const geometry = new BufferGeometry();
  geometry.setAttribute('position', new Float32BufferAttribute([
    -0.15, 0, -0.05, -0.15, 0, 0.16, 0.15, 0, -0.05, 0.15, 0, 0.16,
  ], 3));
  geometry.setAttribute('skinIndex', new Uint16BufferAttribute([
    0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0,
  ], 4));
  geometry.setAttribute('skinWeight', new Float32BufferAttribute([
    1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
  ], 4));
  const mesh = new SkinnedMesh(geometry);
  actor.add(mesh);
  actor.updateMatrixWorld(true);
  mesh.bind(new Skeleton([bones.leftFoot, bones.leftToes, bones.rightFoot, bones.rightToes]));
  const getBone = (name) => bones[name];
  const humanoid = { getNormalizedBoneNode: getBone, getRawBoneNode: getBone, update() {} };
  const grounding = createFootGrounding(actor, humanoid, actor);
  function vertices() {
    actor.updateMatrixWorld(true);
    return Array.from({ length: 4 }, (_, i) =>
      mesh.getVertexPosition(i, new Vector3()).applyMatrix4(mesh.matrixWorld));
  }
  return { actor, bones, grounding, vertices };
}

test('corrects a skinned toe below raised floor and preserves a clear swing foot', () => {
  const { actor, bones, grounding, vertices } = rig();
  const floor = 0.42;
  actor.position.y = floor;
  bones.leftToes.rotation.x = Math.PI / 2;
  bones.rightUpperLeg.rotation.x = -0.9;
  const before = vertices();
  assert.ok(before[1].y < floor);
  assert.ok(before[1].y < before[0].y);
  assert.ok(before[2].y > floor && before[3].y > floor);
  grounding.apply(floor, 1 / 60);
  const after = vertices();
  assert.ok(Math.abs(after[1].y - floor) < 1e-5);
  assert.ok(Math.abs(after[1].z - before[1].z) < 1e-5);
  assert.ok(after[2].distanceTo(before[2]) < 1e-8 && after[3].distanceTo(before[3]) < 1e-8);
  assert.equal(actor.position.y, floor);
});

test('uses a vertical pelvis correction when both ankle targets are beyond reach', () => {
  const { actor, grounding, vertices } = rig();
  actor.position.set(0.7, -1.8, -0.1);
  grounding.apply(0, 1 / 60);
  assert.ok(actor.position.y > -1.8);
  assert.equal(actor.position.x, 0.7);
  assert.equal(actor.position.z, -0.1);
  assert.ok(Math.min(...vertices().map((point) => point.y)) >= -0.001);
});

test('tiny changes around a straight knee do not flip the ground correction', () => {
  const { actor, bones, grounding, vertices } = rig();
  const point = new Vector3();
  const kneePositions = [];
  for (const angle of [-0.002, 0.002, -0.002]) {
    actor.position.y = -0.02;
    bones.leftUpperLeg.rotation.x = angle;
    bones.leftLowerLeg.rotation.x = -2 * angle;
    bones.leftFoot.rotation.x = angle;
    grounding.apply(0, 1 / 60);
    kneePositions.push(bones.leftLowerLeg.getWorldPosition(point).z);
    assert.ok(Math.min(...vertices().slice(0, 2).map((vertex) => vertex.y)) >= -0.001);
  }
  assert.ok(kneePositions.every((z) => z > 0));
  assert.ok(Math.max(...kneePositions) - Math.min(...kneePositions) < 0.002);
});

test('double support absorbs millimetre pelvis noise near extension without knee flexion', () => {
  const { actor, bones, grounding, vertices } = rig();
  for (const drop of [0.003, 0, 0.004, 0.001]) {
    actor.position.y = -drop;
    for (const side of ['left', 'right']) {
      for (const name of ['UpperLeg', 'LowerLeg', 'Foot']) bones[side + name].quaternion.identity();
    }
    grounding.apply(0, 1 / 60, [], [true, true]);
    assert.ok(Math.abs(actor.position.y) < 1e-6);
    assert.ok(bones.leftLowerLeg.quaternion.angleTo(bones.rightLowerLeg.quaternion) < 1e-6);
    assert.ok(Math.abs(bones.leftLowerLeg.rotation.x) < 1e-6);
    assert.ok(vertices().every((point) => Math.abs(point.y) < 1e-6));
  }
});
