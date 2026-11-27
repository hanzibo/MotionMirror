import assert from 'node:assert/strict';
import test from 'node:test';
import { createLiveMotion } from './live_motion.js';

test('holds the displayed pose during loss and eases toward the recovered target', () => {
  const motion = createLiveMotion();
  const packet = (seq, x, resumed) => ({
    seq, frame: { x, z: 0, yaw: 0.2, pelvis_height: -x, support: [false, false], resumed,
      rotations: { pelvis: [0, 0, 1, 0] } },
  });
  motion.receive(packet(1, 0.1, false));
  assert.equal(motion.update(0.016), 1);
  assert.equal(motion.update(0.016), undefined);
  const frozen = JSON.stringify(motion.frame);
  motion.receive({ seq: 2, frame: null });
  motion.update(0.1);
  assert.equal(JSON.stringify(motion.frame), frozen);
  const before = motion.frame.x;
  const beforeHeight = motion.frame.pelvisHeight;
  motion.receive(packet(3, 0.3, true));
  assert.equal(motion.update(0.016), 3);
  assert.ok(motion.frame.x > before && motion.frame.x < 0.3);
  assert.ok(motion.frame.pelvisHeight < beforeHeight && motion.frame.pelvisHeight > -0.3);
  motion.reset();
  assert.equal(motion.frame.x, 0);
  assert.equal(motion.frame.pelvisHeight, 0);
  assert.deepEqual(motion.frame.rotations, {});
});
