import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Object3D, Quaternion, Vector3 } from 'three';
import { createRetargeter } from './retarget.js';

for (const version of ['0', '1']) {
  test(`VRM ${version}: neutral, handedness and absolute segment rotations`, () => {
    const root = new Object3D();
    const bones = {};
    function add(name, parent, x, y, z = 0) {
      const node = new Object3D();
      node.position.set(x, y, z);
      parent.add(node);
      bones[name] = node;
      return node;
    }
    const hips = add('hips', root, 0, 1, 0);
    const spine = add('spine', hips, 0, .2, 0);
    const chest = add('chest', spine, 0, .2, 0);
    add('head', chest, 0, .3, 0);
    const facing = version === '0' ? -1 : 1;
    for (const [side, x] of [['left', facing], ['right', -facing]]) {
      const shoulder = add(side + 'Shoulder', chest, x * .12, 0, 0);
      const upper = add(side + 'UpperArm', shoulder, x * .06, 0, 0);
      const forearm = add(side + 'LowerArm', upper, x * .25, 0, 0);
      const hand = add(side + 'Hand', forearm, x * .22, 0, 0);
      add(side + 'IndexProximal', hand, x * .08, -.03, .02);
      add(side + 'LittleProximal', hand, x * .06, .02, -.02);
      const thigh = add(side + 'UpperLeg', hips, x * .1, 0, 0);
      const calf = add(side + 'LowerLeg', thigh, 0, -.4, 0);
      add(side + 'Foot', calf, 0, -.4, 0);
    }
    const vrm = { meta: { metaVersion: version }, humanoid: {
      normalizedHumanBonesRoot: root, getNormalizedBoneNode: (bone) => bones[bone],
    } };
    const apply = createRetargeter(vrm);
    const neutral = [0, 0, 0, 1];
    const frontRaise = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), -Math.PI / 2).toArray();
    function direction(from, to) {
      return bones[to].getWorldPosition(new Vector3())
        .sub(bones[from].getWorldPosition(new Vector3())).normalize();
    }
    const down = new Vector3(0, -1, 0);
    const forward = new Vector3(0, 0, facing);
    apply({});
    assert.ok(direction('leftUpperArm', 'leftLowerArm').distanceTo(down) < 1e-6);
    assert.ok(direction('rightUpperArm', 'rightLowerArm').distanceTo(down) < 1e-6);

    const pos = (name) => bones[name].getWorldPosition(new Vector3());
    function palm(side) {
      const index = pos(side + 'IndexProximal');
      const little = pos(side + 'LittleProximal');
      const along = index.clone().lerp(little, 0.5).sub(pos(side + 'Hand')).normalize();
      const dorsal = index.sub(little).cross(along).normalize().multiplyScalar(side === 'left' ? 1 : -1);
      return { along, dorsal };
    }
    for (const side of ['left', 'right']) {
      assert.ok(palm(side).along.distanceTo(down) < 1e-6);
      assert.ok(palm(side).dorsal.distanceTo(forward) < 1e-6);
    }
    apply({}, 'inward');
    assert.ok(palm('left').dorsal.distanceTo(new Vector3(facing, 0, 0)) < 1e-6);
    assert.ok(palm('right').dorsal.distanceTo(new Vector3(-facing, 0, 0)) < 1e-6);

    // The hand IMU is an absolute delta, even when the SAM forearm rotates separately.
    for (const [axis, targetAxis] of [
      [new Vector3(0, 1, 0), new Vector3(facing, 0, 0)],
      [new Vector3(1, 0, 0), forward],
      [new Vector3(0, 0, 1), new Vector3(0, 1, 0)],
    ]) {
      const wristMotion = new Quaternion().setFromAxisAngle(axis, 0.55).toArray();
      apply({ left_upper_arm: frontRaise, left_forearm: frontRaise, left_hand: wristMotion,
        right_forearm: frontRaise, right_hand: wristMotion });
      for (const side of ['left', 'right']) {
        assert.ok(palm(side).along.distanceTo(down.clone().applyAxisAngle(targetAxis, 0.55)) < 1e-6);
        assert.ok(palm(side).dorsal.distanceTo(forward.clone().applyAxisAngle(targetAxis, 0.55)) < 1e-6);
      }
    }

    apply({ torso: frontRaise, left_upper_arm: frontRaise, left_forearm: neutral,
      right_upper_arm: neutral, right_forearm: neutral });
    assert.ok(direction('leftUpperArm', 'leftLowerArm').distanceTo(forward) < 1e-6);
    assert.ok(direction('leftLowerArm', 'leftHand').distanceTo(down) < 1e-6);
    assert.ok(direction('rightUpperArm', 'rightLowerArm').distanceTo(down) < 1e-6);
  });
}
