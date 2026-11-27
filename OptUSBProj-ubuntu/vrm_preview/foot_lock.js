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

function contactOffset(leg, anchor, weight, useHeight) {
  const current = leg.contact.getWorldPosition(new Vector3());
  const offset = anchor.clone().sub(current);
  const vertical = offset.y;
  offset.y = 0;
  offset.clampLength(0, 0.10);
  offset.y = useHeight ? vertical : 0;
  return offset.multiplyScalar(weight);
}

export function moveAnkle({ hip, knee, ankle }, offset, forwardHint) {
  if (offset.lengthSq() < 1e-10) return;
  const a = hip.getWorldPosition(new Vector3());
  const b = knee.getWorldPosition(new Vector3());
  const c = ankle.getWorldPosition(new Vector3());
  const upper = b.clone().sub(a);
  const lower = c.clone().sub(b);
  const l1 = upper.length();
  const l2 = lower.length();
  const original = c.clone().sub(a);
  if (Math.min(l1, l2, original.length()) < 1e-5) return;

  const target = original.clone().add(offset);
  if (target.lengthSq() < 1e-10) return;
  const axis = target.clone().normalize();
  const distance = Math.max(Math.abs(l1 - l2) + 1e-5, Math.min(target.length(), l1 + l2 - 1e-5));
  const forward = original.normalize();
  // A nearly straight leg has no reliable knee plane. Small input errors can
  // reverse it, then be amplified when the ankle correction bends the leg.
  const bend = upper.clone().addScaledVector(forward, -upper.dot(forward));
  if (forwardHint) {
    const hint = forwardHint.clone().addScaledVector(forward, -forwardHint.dot(forward));
    if (hint.lengthSq() > 1e-8) {
      const bendFraction = bend.length() / (l1 + l2);
      const measuredWeight = smoothstep((bendFraction - 0.012) / 0.028);
      // Keep a forward bend near extension, then recover the measured plane
      // as the out-of-line knee displacement becomes large enough to trust.
      if (measuredWeight < 1) {
        hint.normalize();
        bend.normalize().lerp(hint, 1 - measuredWeight);
        if (bend.lengthSq() < 1e-8) bend.copy(hint);
      }
    }
  }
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
      const target = new Vector3(anchor.x + baseX, 0, anchor.z + baseZ);
      moveAnkle(leg, contactOffset(leg, target, weight, false));
    }
  };
}

export function createLiveFootLock(humanoid, actor) {
  // Measure the model once in its standing pose, before applying tracked rotations.
  const originY = actor.getWorldPosition(new Vector3()).y;
  const hipY = humanoid.getNormalizedBoneNode('hips').getWorldPosition(new Vector3()).y;
  const legs = ['left', 'right'].map((side) => {
    const bone = (name) => humanoid.getNormalizedBoneNode(side + name);
    const ankle = bone('Foot');
    const contact = bone('Toes') ?? ankle;
    return { hip: bone('UpperLeg'), knee: bone('LowerLeg'), ankle,
      contact, referenceY: contact.getWorldPosition(new Vector3()).y - originY,
      anchor: null, weight: 0 };
  });
  const standingHeight = Math.max(0, hipY - originY - (legs[0].referenceY + legs[1].referenceY) / 2);
  return {
    standingHeight,
    reset() {
      for (const leg of legs) {
        leg.anchor = null;
        leg.weight = 0;
      }
    },
    targets(supported, dt, floorY) {
      return legs.map((leg, i) => {
        const step = Math.min(1, dt / (supported[i] ? 0.12 : 0.045));
        if (supported[i] && leg.anchor === null) leg.anchor = leg.contact.getWorldPosition(new Vector3());
        leg.weight = supported[i] ? Math.min(1, leg.weight + step) : Math.max(0, leg.weight - step);
        if (leg.weight > 0 && leg.anchor) {
          leg.anchor.y = floorY + leg.referenceY;
          // During release only the horizontal correction fades. The planted
          // height must not pull a confirmed swing foot back toward the floor.
          return contactOffset(leg, leg.anchor, smoothstep(leg.weight), supported[i]);
        }
        if (leg.weight === 0 && !supported[i]) leg.anchor = null;
        return null;
      });
    },
  };
}
