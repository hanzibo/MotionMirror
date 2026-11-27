import { Quaternion } from 'three';

export function createLiveMotion() {
  const from = new Quaternion();
  const to = new Quaternion();
  const frame = { x: 0, z: 0, yaw: 0, pelvisHeight: 0, rotations: {}, support: [false, false] };
  let target;
  let acknowledged;
  let blendTime = 0.04;

  return {
    frame,
    get tracking() { return Boolean(target); },
    receive(packet) {
      target = packet.frame ? { ...packet.frame, seq: packet.seq } : undefined;
      if (target?.resumed) {
        blendTime = 0.13;
      }
    },
    update(dt) {
      if (!target) return undefined;
      for (const key of ['x', 'z', 'yaw']) {
        frame[key] += (target[key] - frame[key]) * (1 - Math.exp(-dt / 0.065));
      }
      const weight = 1 - Math.exp(-dt / blendTime);
      // Use the same response as the leg rotations, including after a dropout.
      frame.pelvisHeight += ((target.pelvis_height ?? 0) - frame.pelvisHeight) * weight;
      for (const [part, rotation] of Object.entries(target.rotations)) {
        const output = frame.rotations[part] ??= [0, 0, 0, 1];
        from.fromArray(output).slerp(to.fromArray(rotation), weight).normalize().toArray(output);
      }
      blendTime = Math.max(0.04, blendTime - dt * 0.20);
      frame.support = target.support;
      if (acknowledged === target.seq) return undefined;
      acknowledged = target.seq;
      return target.seq;
    },
    reset() {
      target = undefined;
      acknowledged = undefined;
      blendTime = 0.04;
      Object.assign(frame, { x: 0, z: 0, yaw: 0, pelvisHeight: 0, rotations: {}, support: [false, false],
        resetContact: true });
    },
  };
}
