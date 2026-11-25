import assert from 'node:assert/strict';
import test from 'node:test';
import { parseReplay, replaySampler } from './replay.js';

function example() {
  return {
    schema: 'wt901_vrm_replay_v1',
    name: '录制',
    parts: ['pelvis'],
    frames: [
      [0, 0, 0, 0, 0, 0, 0, 1],
      [0.2, 2, 4, 1, 0, 0, 0, -1],
      [0.6, 6, 8, 2, 0, 0, 1, 0],
    ],
  };
}

test('interpolates the latest continuous interval using the shortest rotation', () => {
  const sample = replaySampler(parseReplay(example()));
  const midpoint = sample(0.1);
  assert.deepEqual([midpoint.x, midpoint.z, midpoint.yaw, midpoint.held], [1, 2, 0.5, false]);
  assert.equal(Math.abs(midpoint.rotations.pelvis[3]), 1);
});

test('holds through a gap and resumes at the next recorded frame', () => {
  const sample = replaySampler(parseReplay(example()));
  assert.equal(sample(0.4).x, 2);
  assert.equal(sample(0.4).held, true);
  assert.equal(sample(0.6).x, 6);
  assert.equal(sample(0.6).held, false);
});

test('rejects nonmonotonic times and invalid rotations', () => {
  const input = example();
  input.frames[2][0] = 0.2;
  assert.throws(() => parseReplay(input), /时间戳/);
  input.frames[2][0] = 0.6;
  input.frames[2][6] = 0;
  assert.throws(() => parseReplay(input), /四元数/);
});

test('loads old files and validates optional support spans', () => {
  const input = example();
  assert.deepEqual(parseReplay(input).support, { left: [], right: [] });
  input.support = { left: [[0.1, 0.4]] };
  assert.deepEqual(parseReplay(input).support.left, [[0.1, 0.4]]);
  input.support.left.push([0.3, 0.5]);
  assert.throws(() => parseReplay(input), /支撑脚/);
});
