import json, subprocess, types, time
import numpy as np
from pathlib import Path
from optusbproj_ubuntu.scene_robot_model import SceneArm
import argparse
parser=argparse.ArgumentParser(description='Paired CPU-only IK benchmark; no camera or simulator connection')
parser.add_argument('--scene-log', type=Path, required=True)
parser.add_argument('--baseline-ref', default='c1f24e67bd41cb907a312fa58a331afa28be0403')
parser.add_argument('--output', type=Path, default=Path('/tmp/wt901_scene_ik_pair.json'))
args=parser.parse_args()
root=Path(__file__).resolve().parents[2]
code=subprocess.check_output(['git','show',args.baseline_ref+':OptUSBProj-ubuntu/optusbproj_ubuntu/scene_robot_model.py'],cwd=root,text=True)
old=types.ModuleType('optusbproj_ubuntu._paired_scene_baseline');old.__package__='optusbproj_ubuntu';exec(code,old.__dict__)
c=json.loads(args.scene_log.open().readline())['config']
rng=np.random.default_rng(20261112);cases=[]
models={name:{s:cls(c['scene']['arms'][s],*map(np.asarray,c['preview_limits'][s])) for s in ('left','right')} for name,cls in [('baseline',old.SceneArm),('analytic',SceneArm)]}
for i in range(24):
    case={}
    for side,m in models['analytic'].items():
        prev=np.clip(m.neutral+rng.uniform(-.4,.4,6),m.lower+.05,m.upper-.05)
        truth=np.clip(prev+rng.uniform(-.2,.2,6),m.lower+.001,m.upper-.001)
        s,e,w=m.points(truth)
        case[side]=(prev,[(e-s)/m.lengths[0],(w-e)/m.lengths[1]],m.tool_frame(truth)[:3,:3],(e,w),{k:m.segment_frame(truth,k)[:3,:3] for k in ('upper_arm','forearm')})
    cases.append(case)
rows=[]
for mode in ('staged','joint'):
    timing={n:[] for n in models};max_diff=0.
    def run(name,case):
        result={};start=time.perf_counter()
        for side,(prev,directions,R,positions,segments) in case.items():
            result[side]=models[name][side].fit(directions,prev,np.deg2rad([6,6,6,6,12,12]),R,positions=positions,segment_rotations=segments,solver_mode=mode)[0]
        return result,(time.perf_counter()-start)*1000
    for name in models:run(name,cases[0])
    for rep in range(2):
        for i,case in enumerate(cases):
            order=('baseline','analytic') if (i+rep)%2==0 else ('analytic','baseline')
            result={}
            for name in order:
                result[name],t=run(name,case);timing[name].append(t)
            max_diff=max(max_diff,max(np.max(np.abs(result['analytic'][s]-result['baseline'][s])) for s in case))
    for name,ts in timing.items():
        rows.append(dict(mode=mode,backend=name,n=len(ts),median_ms=float(np.median(ts)),p95_ms=float(np.percentile(ts,95)),max_ms=max(ts),max_paired_joint_difference_deg=float(np.rad2deg(max_diff))))
print(json.dumps(rows,indent=2))
args.output.write_text(json.dumps(rows,indent=2))
