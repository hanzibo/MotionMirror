import { Matrix4, Quaternion, Vector3 } from 'three';

const binding = { pelvis: 'hips', torso: 'chest', head: 'head' };
for (const side of ['left', 'right']) {
  for (const [part, bone] of Object.entries({
    upper_arm: 'UpperArm', forearm: 'LowerArm', hand: 'Hand',
    thigh: 'UpperLeg', calf: 'LowerLeg', foot: 'Foot',
  })) binding[`${side}_${part}`] = side + bone;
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

    // If finger roots exist, point the thumb side forward in the arms-down reference.
    const thumb = humanoid.getNormalizedBoneNode(side + 'ThumbMetacarpal');
    const little = humanoid.getNormalizedBoneNode(side + 'LittleProximal');
    if (thumb && little) {
      const palmAcross = thumb.getWorldPosition(new Vector3())
        .sub(little.getWorldPosition(new Vector3())).projectOnPlane(down);
      if (palmAcross.lengthSq() > 1e-8) {
        palmAcross.normalize();
        const angle = Math.atan2(down.dot(palmAcross.clone().cross(forward)), palmAcross.dot(forward));
        const twist = new Quaternion().setFromAxisAngle(down, angle);
        const wristParent = wrist.parent.getWorldQuaternion(new Quaternion());
        wrist.quaternion.premultiply(wristParent.clone().invert().multiply(twist).multiply(wristParent));
      }
    }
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
  return (rotations) => {
    for (const { node, parent, local, reference, world, part } of bones) {
      const value = rotations[part];
      if (value) {
        delta.fromArray(value).premultiply(basis).multiply(inverseBasis);
        world.copy(delta).multiply(reference);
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
