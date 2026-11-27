import { Vector3 } from 'three';
import { moveAnkle } from './foot_lock.js';

const sides = ['left', 'right'];
const directions = [];
for (const x of [-1, 0, 1]) {
  for (const y of [-1, 0, 1]) {
    for (const z of [-1, 0, 1]) {
      if (x || y || z) directions.push(new Vector3(x, y, z));
    }
  }
}

// Cache real skinned surface points at the extremes of each shoe in the rest pose.
// Keeping the original mesh and vertex index also preserves toe skinning at run time.
function findSoleSamples(scene, humanoid, actor) {
  const samples = sides.map(() => Array(directions.length).fill(null));
  const point = new Vector3();
  scene.traverseVisible((mesh) => {
    if (!mesh.isSkinnedMesh) return;
    const indices = mesh.geometry.getAttribute('skinIndex');
    const weights = mesh.geometry.getAttribute('skinWeight');
    if (!indices || !weights) return;
    for (const [sideIndex, side] of sides.entries()) {
      const foot = humanoid.getRawBoneNode(side + 'Foot');
      const toes = humanoid.getRawBoneNode(side + 'Toes');
      const footIndex = mesh.skeleton.bones.indexOf(foot);
      const toeIndex = mesh.skeleton.bones.indexOf(toes);
      if (footIndex < 0 && toeIndex < 0) continue;
      for (let index = 0; index < indices.count; index++) {
        let influence = 0;
        for (let slot = 0; slot < 4; slot++) {
          const bone = indices.getComponent(index, slot);
          if (bone === footIndex || bone === toeIndex) influence += weights.getComponent(index, slot);
        }
        if (influence <= 0.6) continue;
        mesh.getVertexPosition(index, point).applyMatrix4(mesh.matrixWorld);
        actor.worldToLocal(point);
        let sample;
        for (const [i, direction] of directions.entries()) {
          const reach = point.dot(direction);
          if (!samples[sideIndex][i] || reach > samples[sideIndex][i].reach) {
            sample ??= { mesh, index };
            samples[sideIndex][i] = { sample, reach };
          }
        }
      }
    }
  });
  return samples.map((extrema) => {
    const unique = new Map();
    for (const entry of extrema) {
      if (!entry) continue;
      const { sample } = entry;
      unique.set(sample.mesh.id + ':' + sample.index, sample);
    }
    return [...unique.values()];
  });
}

export function createFootGrounding(scene, humanoid, actor) {
  const point = new Vector3();
  const offset = new Vector3();
  const forward = new Vector3();
  const tolerance = 0.001;
  let standingLift = 0;
  function syncSkin() {
    humanoid.update();
    actor.updateMatrixWorld(true);
  }
  syncSkin();
  const samples = findSoleSamples(scene, humanoid, actor);
  const originY = actor.getWorldPosition(point).y;
  const legs = sides.map((side, i) => {
    const bone = (name) => humanoid.getNormalizedBoneNode(side + name);
    const ankle = bone('Foot');
    const contact = bone('Toes') ?? ankle;
    const restHeight = contact.getWorldPosition(point).y - originY;
    const minHeight = () => {
      if (samples[i].length === 0) return contact.getWorldPosition(point).y - restHeight;
      let min = Infinity;
      for (const { mesh, index } of samples[i]) {
        mesh.getVertexPosition(index, point).applyMatrix4(mesh.matrixWorld);
        min = Math.min(min, point.y);
      }
      return min;
    };
    return { hip: bone('UpperLeg'), knee: bone('LowerLeg'), ankle, minHeight, lift: 0,
      target: new Vector3() };
  });

  function extension(leg) {
    const hip = leg.hip.getWorldPosition(new Vector3());
    const knee = leg.knee.getWorldPosition(new Vector3());
    const ankle = leg.ankle.getWorldPosition(new Vector3());
    return ankle.distanceTo(hip) / (hip.distanceTo(knee) + knee.distanceTo(ankle));
  }

  return {
    reset() {
      for (const leg of legs) leg.lift = 0;
      standingLift = 0;
    },
    apply(floorY, dt, lockOffsets = [], support = []) {
      syncSkin();
      actor.getWorldDirection(forward);
      for (const [i, leg] of legs.entries()) {
        const depth = floorY - leg.minHeight();
        // Keep a planted foot at the floor. Fade residual lift only on a
        // swing foot, within a small band around the floor.
        const residual = support[i] ? 0 : Math.min(leg.lift * Math.exp(-dt / 0.05), depth + 0.012);
        leg.lift = Math.max(0, depth, residual);
        const lock = lockOffsets[i];
        const floorOffset = leg.lift > 0 ? leg.lift : depth;
        leg.target.set(lock?.x ?? 0, Math.max(lock?.y ?? 0, floorOffset), lock?.z ?? 0);
      }
      // A common vertical offset can keep both near-straight legs from having
      // to bend sharply for the same small drop in the observed pelvis.
      const doubleSupport = support[0] && support[1];
      const straight = doubleSupport
        ? Math.max(0, Math.min(1, (Math.min(...legs.map(extension)) - 0.985) / 0.012))
        : 0;
      const preferredLift = Math.min(0.02, Math.max(0, Math.min(...legs.map((leg) => leg.target.y)))) * straight;
      const maxStep = Math.max(0, dt) * 0.30;
      standingLift += Math.max(-maxStep, Math.min(maxStep, preferredLift - standingLift));
      actor.position.y += standingLift;
      let moved = false;
      for (const leg of legs) {
        leg.target.y -= standingLift;
        if (leg.target.lengthSq() <= tolerance * tolerance) continue;
        moveAnkle(leg, leg.target, forward);
        moved = true;
      }
      if (!moved) return;

      syncSkin();
      const clearances = legs.map((leg) => leg.minHeight() - floorY);
      const rootLift = -Math.min(...clearances);
      if (rootLift <= tolerance) return;
      // When the leg cannot reach the requested target, raise the pelvis only
      // by the remaining penetration. Preserve the other foot where reachable.
      actor.position.y += rootLift;
      for (const [i, leg] of legs.entries()) {
        const lowering = Math.min(rootLift, clearances[i] + rootLift);
        if (lowering > tolerance) moveAnkle(leg, offset.set(0, -lowering, 0), forward);
      }
      syncSkin();
      const residual = floorY - Math.min(...legs.map((leg) => leg.minHeight()));
      if (residual > tolerance) actor.position.y += residual;
    },
  };
}
