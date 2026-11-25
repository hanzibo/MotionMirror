import { Quaternion, Vector3 } from 'three';

function findSpan(spans, time) {
  let lo = 0;
  let hi = spans.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (spans[mid][1] < time) lo = mid + 1;
    else hi = mid;
  }
  const span = spans[lo];
  return span && time >= span[0] ? span : undefined;
}

function smoothstep(x) {
  const u = Math.max(0, Math.min(1, x));
  return u * u * (3 - 2 * u);
}

// Apply a world-space rotation to a bone with a local-space quaternion.
function turnBone(node, rotation) {
  const parent = node.parent.getWorldQuaternion(new Quaternion());
  node.quaternion.premultiply(parent.clone().invert().multiply(rotation).multiply(parent));
}

function solveLeg({ hip, knee, ankle, contact }, anchor, weight) {
  const a = hip.getWorldPosition(new Vector3());
  const b = knee.getWorldPosition(new Vector3());
  const c = ankle.getWorldPosition(new Vector3());
  const upper = b.clone().sub(a);
  const lower = c.clone().sub(b);
  const l1 = upper.length();
  const l2 = lower.length();
  const original = c.clone().sub(a);
  if (Math.min(l1, l2, original.length()) < 1e-5) return;

  const current = contact.getWorldPosition(new Vector3());
  const offset = anchor.clone().sub(current);
  offset.y = 0;
  offset.clampLength(0, 0.10).multiplyScalar(weight);
  if (offset.lengthSq() < 1e-10) return;

  const target = original.clone().add(offset);
  const axis = target.clone().normalize();
  const distance = Math.max(Math.abs(l1 - l2) + 1e-5, Math.min(target.length(), l1 + l2 - 1e-5));
  const forward = original.normalize();
  // Keep the original knee's bend direction as the ankle target moves.
  const bend = upper.clone().addScaledVector(forward, -upper.dot(forward));
  if (bend.lengthSq() < 1e-8) return;
  bend.applyQuaternion(new Quaternion().setFromUnitVectors(forward, axis));
  const along = (l1 * l1 - l2 * l2 + distance * distance) / (2 * distance);
  const desiredUpper = axis.clone().multiplyScalar(along)
    .add(bend.setLength(Math.sqrt(Math.max(0, l1 * l1 - along * along))));
  const desiredLower = axis.multiplyScalar(distance).sub(desiredUpper).normalize();
  const footRotation = ankle.getWorldQuaternion(new Quaternion());
  turnBone(hip, new Quaternion().setFromUnitVectors(upper.normalize(), desiredUpper.normalize()));
  const rotatedLower = ankle.getWorldPosition(new Vector3()).sub(knee.getWorldPosition(new Vector3()));
  turnBone(knee, new Quaternion().setFromUnitVectors(rotatedLower.normalize(), desiredLower));
  ankle.quaternion.copy(ankle.parent.getWorldQuaternion(new Quaternion()).invert().multiply(footRotation));
}

export function createFootLock(humanoid, actor, retarget, replay) {
  const sample = replay.sample;
  const legs = ['left', 'right'].map((side) => {
    const bone = (name) => humanoid.getNormalizedBoneNode(side + name);
    const ankle = bone('Foot');
    return { hip: bone('UpperLeg'), knee: bone('LowerLeg'), ankle,
      contact: bone('Toes') ?? ankle, spans: replay.support[side], anchors: new Map() };
  });
  return (time, frame, neutral) => {
    // The sampler reuses its result object. Snapshot its root coordinates before sampling anchors.
    const baseX = actor.position.x - frame.x;
    const baseZ = actor.position.z - frame.z;
    const targets = [];
    let sampledAnchor = false;
    for (const leg of legs) {
      const span = findSpan(leg.spans, time);
      if (!span) continue;
      const fade = Math.min(0.12, (span[1] - span[0]) * 0.4);
      const weight = smoothstep((time - span[0]) / fade) * smoothstep((span[1] - time) / fade);
      if (weight <= 0) continue;
      if (!leg.anchors.has(span)) {
        // Compute from the middle of the recorded support, independent of seek order.
        const pose = sample((span[0] + span[1]) * 0.5);
        actor.position.x = baseX + pose.x;
        actor.position.z = baseZ + pose.z;
        actor.rotation.y = pose.yaw;
        retarget(pose.rotations, neutral);
        sampledAnchor = true;
        const anchor = leg.contact.getWorldPosition(new Vector3());
        anchor.x -= baseX;
        anchor.z -= baseZ;
        leg.anchors.set(span, anchor);
      }
      targets.push([leg, leg.anchors.get(span), weight]);
    }

    if (sampledAnchor) {
      const pose = sample(time);
      actor.position.x = baseX + pose.x;
      actor.position.z = baseZ + pose.z;
      actor.rotation.y = pose.yaw;
      retarget(pose.rotations, neutral);
    }
    for (const [leg, anchor, weight] of targets) {
      solveLeg(leg, new Vector3(anchor.x + baseX, 0, anchor.z + baseZ), weight);
    }
  };
}

export function createLiveFootLock(humanoid) {
  const legs = ['left', 'right'].map((side) => {
    const bone = (name) => humanoid.getNormalizedBoneNode(side + name);
    const ankle = bone('Foot');
    return { hip: bone('UpperLeg'), knee: bone('LowerLeg'), ankle,
      contact: bone('Toes') ?? ankle, anchor: null, weight: 0 };
  });
  return (supported, dt, reset) => {
    for (const [i, leg] of legs.entries()) {
      if (reset) {
        leg.anchor = null;
        leg.weight = 0;
      }
      if (supported[i] && leg.anchor === null) leg.anchor = leg.contact.getWorldPosition(new Vector3());
      const step = Math.min(1, dt / 0.12);
      leg.weight = supported[i] ? Math.min(1, leg.weight + step) : Math.max(0, leg.weight - step);
      if (leg.weight > 0 && leg.anchor) solveLeg(leg, leg.anchor, smoothstep(leg.weight));
      if (leg.weight === 0 && !supported[i]) leg.anchor = null;
    }
  };
}
