import { Quaternion } from 'three';

const maxGap = 0.25;

export function parseReplay(data) {
  const { schema, name, parts, frames } = data ?? {};
  if (schema !== 'wt901_vrm_replay_v1' || typeof name !== 'string' || !name ||
      !Array.isArray(parts) || !parts.length || parts.length > 32 ||
      parts.some((part) => typeof part !== 'string' || !/^[a-z_]+$/.test(part)) ||
      new Set(parts).size !== parts.length || !Array.isArray(frames) ||
      frames.length < 2 || frames.length > 30000) throw new Error('无效的 WT901 回放文件');

  let previous = -1;
  for (const row of frames) {
    if (!Array.isArray(row) || row.length !== 4 + parts.length * 4 ||
        !row.every(Number.isFinite) || row[0] <= previous || row[0] < 0 ||
        Math.abs(row[1]) > 30 || Math.abs(row[2]) > 30) throw new Error('回放帧或时间戳无效');
    for (let i = 4; i < row.length; i += 4) {
      if (Math.abs(Math.hypot(row[i], row[i + 1], row[i + 2], row[i + 3]) - 1) > 0.01)
        throw new Error('回放四元数无效');
    }
    previous = row[0];
  }
  if (frames[0][0] !== 0) throw new Error('回放应从 0 秒开始');
  const support = {};
  for (const side of ['left', 'right']) {
    const spans = data.support?.[side] ?? [];
    if (!Array.isArray(spans) || spans.length > frames.length) throw new Error('支撑脚时间段无效');
    let end = -1;
    for (const span of spans) {
      if (!Array.isArray(span) || span.length !== 2 || !span.every(Number.isFinite) ||
          span[0] < 0 || span[0] <= end || span[1] <= span[0] || span[1] > previous)
        throw new Error('支撑脚时间段无效');
      end = span[1];
    }
    support[side] = spans;
  }
  return { name, parts, frames, duration: previous, support };
}

export function replaySampler({ frames, parts }) {
  const output = { x: 0, z: 0, yaw: 0, held: false,
    rotations: Object.fromEntries(parts.map((name) => [name, [0, 0, 0, 1]])) };
  const first = new Quaternion();
  const next = new Quaternion();
  return (time) => {
    let lo = 0;
    let hi = frames.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (frames[mid][0] <= time) lo = mid;
      else hi = mid;
    }
    const ended = time >= frames[hi][0];
    const a = frames[ended ? hi : lo];
    const b = frames[hi];
    const gap = b[0] - a[0];
    output.held = gap > maxGap && time > a[0];
    const mix = gap > 0 && !output.held ? Math.max(0, (time - a[0]) / gap) : 0;
    output.x = a[1] + mix * (b[1] - a[1]);
    output.z = a[2] + mix * (b[2] - a[2]);
    output.yaw = a[3] + mix * (b[3] - a[3]); // Exporter unwraps yaw before writing.
    for (let i = 0; i < parts.length; i++) {
      const offset = 4 + 4 * i;
      first.fromArray(a, offset).slerp(next.fromArray(b, offset), mix)
        .normalize().toArray(output.rotations[parts[i]]);
    }
    return output;
  };
}
