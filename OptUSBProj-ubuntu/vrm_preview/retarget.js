import { Matrix4, Quaternion, Vector3 } from 'three';

const binding = { pelvis: 'hips', torso: 'chest', head: 'head' };
for (const side of ['left', 'right']) {
  for (const [part, bone] of Object.entries({
    upper_arm: 'UpperArm', forearm: 'LowerArm', hand: 'Hand',
    thigh: 'UpperLeg', calf: 'LowerLeg', foot: 'Foot',
  })) binding[`${side}_${part}`] = side + bone;
}

function palmFrame(dorsal, along) {
  const side = new Vector3().crossVectors(dorsal, along);
  return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(dorsal, along, side));
}

export function createRetargeter(vrm) {
  const humanoid = vrm.humanoid;
  const root = humanoid.normalizedHumanBonesRoot;
  const nodes = new Map();
  for (const [part, bone] of Object.entries(binding)) {
    const node = humanoid.getNormalizedBoneNode(bone) ??
      (part === 'torso' ? humanoid.getNormalizedBoneNode('spine') : null);
    if (!node) throw new Error(`VRM 缺少人体骨骼 ${bone}`);
    nodes.set(node, part);
  }

  // Work in the rig's native coordinates, before the viewer rotates VRM 0.x.
  const facing = vrm.meta.metaVersion === '0' ? -1 : 1;
  const forward = new Vector3(0, 0, facing);
  const up = new Vector3(0, 1, 0);
  const down = up.clone().negate();
  const left = new Vector3(facing, 0, 0);
  const basis = new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(forward, left, up));
  const inverseBasis = basis.clone().invert();

  const handReferences = new Map();
  for (const side of ['left', 'right']) {
    const upper = humanoid.getNormalizedBoneNode(side + 'UpperArm');
    const elbow = humanoid.getNormalizedBoneNode(side + 'LowerArm');
    const wrist = humanoid.getNormalizedBoneNode(side + 'Hand');
    root.updateWorldMatrix(true, true);
    const armDirection = elbow.getWorldPosition(new Vector3())
      .sub(upper.getWorldPosition(new Vector3())).normalize();
    const swing = new Quaternion().setFromUnitVectors(armDirection, down);
    const parent = upper.parent.getWorldQuaternion(new Quaternion());
    upper.quaternion.premultiply(parent.clone().invert().multiply(swing).multiply(parent));

    const index = humanoid.getNormalizedBoneNode(side + 'IndexProximal');
    const little = humanoid.getNormalizedBoneNode(side + 'LittleProximal');
    if (!index || !little) continue;
    const indexPosition = index.getWorldPosition(new Vector3());
    const littlePosition = little.getWorldPosition(new Vector3());
    const along = indexPosition.clone().lerp(littlePosition, 0.5)
      .sub(wrist.getWorldPosition(new Vector3()));
    const across = indexPosition.sub(littlePosition);
    const dorsal = across.cross(along).multiplyScalar(side === 'left' ? 1 : -1);
    if (along.lengthSq() < 1e-10 || dorsal.lengthSq() < 1e-12) continue;
    const palm = palmFrame(dorsal.normalize(), along.normalize());
    const wristWorld = wrist.getWorldQuaternion(new Quaternion());
    const outward = left.clone().multiplyScalar(side === 'left' ? 1 : -1);
    handReferences.set(wrist, {
      forward: palmFrame(forward, down).multiply(palm.clone().invert()).multiply(wristWorld),
      inward: palmFrame(outward, down).multiply(palm.clone().invert()).multiply(wristWorld),
    });
  }

  // Cache the arms-down reference, including intermediate VRM bones.
  const bones = [];
  const entries = new Map();
  root.traverse((node) => {
    if (node === root) return;
    const parent = entries.get(node.parent);
    const local = node.quaternion.clone();
    const reference = parent ? parent.reference.clone().multiply(local) : local.clone();
    const entry = { node, parent, local, reference, world: reference.clone(), part: nodes.get(node) };
    entries.set(node, entry);
    bones.push(entry);
  });
  const delta = new Quaternion();
  const inverseParentReference = new Quaternion();
  return (rotations, handNeutral = 'forward') => {
    for (const { node, parent, local, reference, world, part } of bones) {
      const value = rotations[part];
      const handReference = handReferences.get(node)?.[handNeutral];
      if (value || handReference) {
        world.copy(handReference ?? reference);
        if (value) {
          delta.fromArray(value).premultiply(basis).multiply(inverseBasis);
          world.premultiply(delta);
        } else if (parent) {
          // With no tracked hand, apply the same reference offset relative to its parent.
          world.premultiply(inverseParentReference.copy(parent.reference).invert()).premultiply(parent.world);
        }
        if (parent) node.quaternion.copy(parent.world).invert().multiply(world);
        else node.quaternion.copy(world);
      } else {
        node.quaternion.copy(local);
        if (parent) world.copy(parent.world).multiply(local);
        else world.copy(local);
      }
    }
  };
}
