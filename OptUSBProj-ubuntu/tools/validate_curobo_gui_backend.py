#!/usr/bin/env python3
"""Offline SAM-cache -> actual GUI SceneSolver GPU adapter. Never opens devices."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parent)]
from compare_curobo import rest_transforms
from optusbproj_ubuntu.curobo_experiment import models_and_axes
from optusbproj_ubuntu.scene_robot_solver import SceneSolver
from optusbproj_ubuntu.scene_robot_state import sides_from_transforms
from optusbproj_ubuntu.sam_visual_preview import reference, transforms
from optusbproj_ubuntu.rotation_one_euro import RotationOneEuro,DEFAULT_ROTATION_FILTER


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Refusing to overwrite report')
    rows=[json.loads(s) for s in (a.cache/'frames.jsonl').read_text().splitlines()]
    models,axes=models_and_axes();rest=rest_transforms();solver=SceneSolver(models,axes,rest)
    previous={s:m.neutral.copy() for s,m in models.items()}
    filtering=RotationOneEuro(*DEFAULT_ROTATION_FILTER);ref=None;records=[]
    try:
        for row in rows:
            with np.load(a.cache/row['pose'],allow_pickle=False) as data:
                estimate=SimpleNamespace(captured_mono_ns=row['captured_mono_ns'],diagnostics={
                    'raw_mhr70':data['pred_keypoints_3d'],'raw_mhr127_rotations':data['pred_global_rots']})
            if ref is None:ref=reference(estimate)
            world=transforms(estimate,ref,filtering)
            sample=dict(sides=sides_from_transforms(world,('left','right'),('left','right')),
                task='positions',scale='segments',solver_mode='curobo',segment_orientation=True,segment_weight=.15,
                palm_offsets={s:dict(enabled=True,axis='z',degrees=90.) for s in models})
            start=time.monotonic();result=solver.solve(sample,previous,120.,240.,.05)
            records.append(dict(ms=(time.monotonic()-start)*1000,q={s:q.tolist() for s,q in result.targets.items()},errors=result.errors))
            previous=result.targets
        times=[r['ms'] for r in records[1:]]
        report=dict(scope='Offline cached SAM -> GUI GPU adapter; no simulator/serial/camera, no pacing',
                    frames=len(records),cold_first_ms=records[0]['ms'],
                    warm_ms=dict(zip(('median','p95','max'),np.percentile(times,[50,95,100]).tolist())),rows=records)
        a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2))
        print(json.dumps({k:v for k,v in report.items() if k!='rows'}))
    finally:solver.close()

if __name__=='__main__':main()
