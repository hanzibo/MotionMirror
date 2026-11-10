#!/usr/bin/env python3
"""Reachable FK-generated motion and multi-initialization IK probes; offline only."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from compare_x1_retarget import PROJECT, experiment, PoEArmKinematics, fit_arm
from optusbproj_ubuntu.core.retarget import _angle_degrees


def solve(model, e, w, previous, bend, step, mode):
    if mode == 'baseline':
        q, _, _, ok = fit_arm(model,e,w,previous,human_bend_deg=bend,max_step_rad=step)
        return q,ok
    return experiment(model,e,w,previous,bend,step,mode)


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    urdf=PROJECT.parent/'urdf-model/pkg_robot_model/urdf/pkg_robot_model.urdf'
    results={}; trajectories=[]; branches=[]
    for side in ('left','right'):
        model=PoEArmKinematics(urdf,side)
        def truth(t):return np.array([.25,-.2,.1,.7+.2*np.sin(2*np.pi*1.2*t),0.,0.])
        for hz in (20,10):
            for mode in ('baseline','no_straight','no_straight_weak_zero'):
                prev=truth(0); errors=[]; qs=[]; failed=0
                for tick in range(121):
                    t=tick*.05
                    # Integer tick division avoids floating point boundary aliasing.
                    sampled=(tick//(20//hz))*(20//hz)*.05
                    target_q=truth(sampled)
                    shoulder,e,w=model.points(target_q)
                    bend=_angle_degrees(e-shoulder,w-e)
                    q,ok=solve(model,e,w,prev,bend,np.deg2rad(6),mode)
                    if not ok:q=prev.copy();failed+=1
                    _,re,rw=model.points(q)
                    _,_,truew=model.points(truth(t))
                    errors.append([np.linalg.norm(re-e)*1000,np.linalg.norm(rw-w)*1000,np.linalg.norm(rw-truew)*1000])
                    qs.append(q.copy());prev=q.copy()
                    trajectories.append(dict(side=side,hz=hz,mode=mode,time_s=t,
                        **{f'q{i+1}_deg':float(v) for i,v in enumerate(np.rad2deg(q))}))
                errors=np.array(errors);qs=np.array(qs)
                results[f'{side}_{hz}_{mode}']=dict(
                    elbow_p95_mm=float(np.percentile(errors[:,0],95)),
                    held_wrist_p95_mm=float(np.percentile(errors[:,1],95)),
                    current_wrist_p95_mm=float(np.percentile(errors[:,2],95)),failed=failed,
                    upstream_travel_deg=np.rad2deg(np.abs(np.diff(qs[:,:3],axis=0)).sum(axis=0)).tolist())
        # Same exact reachable target, varied seed; previous==seed by design.
        # Thus this probes warm-start + continuity-prior dependence, not solely local minima.
        target=truth(.2);shoulder,e,w=model.points(target)
        bend=_angle_degrees(e-shoulder,w-e)
        seeds=np.random.default_rng(920).uniform(-.6,.6,(12,6))
        for mode in ('baseline','no_straight','no_straight_weak_zero'):
            for seed in range(12):
                previous=target+seeds[seed]
                q,ok=solve(model,e,w,previous,bend,np.pi,mode)
                _,re,rw=model.points(q)
                branches.append(dict(side=side,mode=mode,seed=seed,success=ok,
                    elbow_mm=float(np.linalg.norm(re-e)*1000),wrist_mm=float(np.linalg.norm(rw-w)*1000),
                    q_deg=np.rad2deg(q).tolist()))
    (output/'summary.json').write_text(json.dumps(dict(
        scope='Synthetic reachable trajectories, no raw SAM, no ROS or hardware',
        motion_hz=1.2,control_hz=20,results=results,multi_seed=branches),indent=2)+'\n')
    with (output/'trajectories.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(trajectories[0]));writer.writeheader();writer.writerows(trajectories)
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    run(p.parse_args().output)
