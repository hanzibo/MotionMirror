"""Paired offline replay: identical targets/seeds, local solver versus process.

No camera, Qt, serial, timing-deadline relaxation or physical output. This tests
numerics and IPC cost, not GUI contention under a live SAM workload.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .real_robot_arm import ArmLimits
from .real_robot_bilateral import BilateralIK, BilateralLimits
from .real_robot_shared import SharedArmIK
from .real_robot_protocol import encode
from .real_robot_process_ik import ProcessIK


def payload(row):
    def side(raw):
        points=np.asarray(raw['points'],dtype=float)
        return dict(points=points, hand=np.asarray(raw['hand'],dtype=float),
                    directions=[(b-a)/np.linalg.norm(b-a) for a,b in zip(points,points[1:])],
                    rotations={k:np.asarray(v,dtype=float) for k,v in raw['segments'].items()})
    if 'human_sides' in row:return {k:side(v) for k,v in row['human_sides'].items()}
    return side(dict(points=row['human_points'], hand=row['human_hand'],segments=row['human_segments']))


def stats(values):
    return dict(zip(('p50','p95','max'),map(float,np.percentile(values,[50,95,100]))))


def replay(path, count=120, legacy_palms=None):
    with path.open() as stream:rows=[json.loads(line) for line in stream]
    start=next(r for r in rows if r['event']=='dry_run_started')
    inputs=[r for r in rows if r['event']=='dry_run_input']
    if not inputs:raise ValueError('No recorded inputs')
    palms=start.get('palms')
    if palms is None:
        if legacy_palms is None:raise ValueError('Old record lacks palm flags; explicitly specify --legacy-palms on/off')
        palms=dict(left=legacy_palms,right=legacy_palms)
    base=encode([90.]*15,[0]*10)
    def factory():
        if 'left' in start['limits']:
            limits=BilateralLimits(**{s:ArmLimits(**v) for s,v in start['limits'].items()})
            return BilateralIK(base,limits,palms=palms,offsets=start['palm_offsets'],task_config=start['task_config'])
        return SharedArmIK(base,ArmLimits(**start['limits']),palm=palms['left'],
                           offset=start['palm_offsets']['left'],task_config=start['task_config'])
    local=factory()
    began=time.perf_counter();remote=ProcessIK.from_solver(factory())
    startup=(time.perf_counter()-began)*1000
    local_ms=[];remote_ms=[];child_ms=[];difference=[]
    try:
        # Identical warmup and state history; sampling spans the whole recording.
        for _ in range(3):
            local.solve(payload(inputs[0]));remote.solve(payload(inputs[0]))
        selected=np.linspace(0,len(inputs)-1,min(count,len(inputs)),dtype=int)
        for i,index in enumerate(selected):
            item=payload(inputs[index]);answers={}
            # Alternate order to reduce paired order/thermal bias.
            for name,solver,measurements in ((('local',local,local_ms),('process',remote,remote_ms))
                    if i%2==0 else (('process',remote,remote_ms),('local',local,local_ms))):
                began=time.perf_counter();answers[name]=solver.solve(item)
                measurements.append((time.perf_counter()-began)*1000)
            difference.append(float(np.max(np.abs(np.asarray(answers['local']['target'])-answers['process']['target']))))
            np.testing.assert_allclose(answers['local']['target'],answers['process']['target'],atol=1e-7,rtol=0)
            child_ms.append(remote.last_solve_timing['wall_ms'])
    finally:remote.close()
    return dict(samples=len(selected), startup_ms=startup, local_solve_ms=stats(local_ms),
                process_roundtrip_ms=stats(remote_ms), child_solve_ms=stats(child_ms),
                max_target_difference_degrees=max(difference), palms=palms,
                scope='offline paired numeric/IPC replay; no live SAM/Qt/robot',
                original_input_deadlines_replayed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording',type=Path,help='events.jsonl or its parent directory')
    parser.add_argument('--samples',type=int,default=120)
    parser.add_argument('--legacy-palms',choices=('on','off'))
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.samples<1:parser.error('--samples must be positive')
    path=args.recording/'events.jsonl' if args.recording.is_dir() else args.recording
    report=replay(path,args.samples,None if args.legacy_palms is None else args.legacy_palms=='on')
    text=json.dumps(report,indent=2,ensure_ascii=False)
    if args.output:args.output.write_text(text+'\n',encoding='utf-8')
    print(text)


if __name__=='__main__':main()
