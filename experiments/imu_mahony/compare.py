#!/usr/bin/env python3
"""Same-input tilt comparison; no yaw truth or dynamic accuracy claim."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.imu_mahony.mahony import MahonyIMU
from wt901_viz.madgwick import MadgwickBackend
from wt901_viz.imu_backends import MahonyBackend, VQFBackend, vqf_available
from experiments.imu_vqf.compare import read_samples, resample, quat_wxyz_to_rotation
from wt901_viz.so3_filter import AdaptiveTiltFilter


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


def angle(a,b):
    return np.rad2deg(np.arccos(np.clip(np.sum(a*b,axis=-1),-1,1)))


def stats(v):
    return {k:float(x) for k,x in zip(('min','median','p95','max'),np.percentile(v,[0,50,95,100]))}


def analyze(path):
    t,raw,dt,host,manifest=read_samples(path)
    if np.any(dt<=0): raise ValueError('Non-monotonic input requires explicit clock handling')
    start_s=manifest['neutral_seconds_each']; end_s=start_s+manifest['movement_seconds']
    total=end_s+manifest.get('end_neutral_seconds',start_s)
    a,b=(t>=start_s-2)&(t<start_s),(t>=total-2)&(t<total)
    start_up=unit(np.mean(raw[a,4:7],axis=0)); end_up=unit(np.mean(raw[b,4:7],axis=0))
    local=AdaptiveTiltFilter()
    filters={'current':local}
    for kp,ki in ((.8,0),(1,0),(1,.3),(2,.3),(4,.3),(.5,.1),(1,.1),(2,.1)):
        filters[f'mahony_kp{kp:g}_ki{ki:g}']=MahonyIMU(kp,ki)
    filters['gui_mahony']=MahonyBackend()
    filters['gui_madgwick']=MadgwickBackend()
    for beta in (.033, .05):
        filters[f'madgwick_beta{beta:g}']=MadgwickBackend(beta=beta)
    if vqf_available():
        # Same causal adapter as GUI: no interpolation across >200ms gaps.
        filters['gui_vqf']=VQFBackend()
    metrics={}; series={}; bias_series={}
    for name,f in filters.items():
        pred=[]; biases=[]; cost=[]
        for stamp,row in zip(t,raw):
            begin=time.perf_counter_ns()
            if name=='current':
                out=f.update(float(stamp-t[0]),tuple(row[1:4]),tuple(row[4:7])); R=out.rotation
                u=f.neutral_up
                bias=np.asarray(out.gyro_bias_dps)
            else:
                R=f.update(float(stamp-t[0]),row[1:4],row[4:7]); u=f.up; bias=np.rad2deg(f.bias)
            cost.append((time.perf_counter_ns()-begin)/1000)
            pred.append(R.T@u if u is not None else [np.nan]*3); biases.append(bias)
        p=np.array(pred); biases=np.array(biases)
        ref=unit(np.mean(p[a],axis=0)); last=unit(np.mean(p[b],axis=0))
        residual=angle(p,end_up); jitter=angle(p[b],last)
        movement=(t>=start_s)&(t<end_s)
        static_start=(t>=end_s)&(t<total)
        # First threshold crossing held for >=0.5 device seconds, not crossing alone.
        settle=None
        for i in np.flatnonzero(static_start):
            window=(t>=t[i])&(t<=t[i]+.5)
            if t[-1]-t[i]>=.5 and np.max(residual[window])<1.0:
                settle=float(t[i]-end_s); break
        metrics[name]={'return_tilt_deg':float(angle(ref,last)),
            'end_static_residual_deg':stats(residual[b]),
            'end_static_jitter_rms_deg':float(np.sqrt(np.mean(jitter**2))),
            'first_half_second_end_residual_median_deg':float(np.median(residual[(t>=end_s)&(t<end_s+.5)])),
            'settle_below_1deg_hold_0_5s_s':settle,
            'final_bias_dps':biases[-1].tolist(), 'update_us':stats(cost),
            'held_long_gaps':getattr(f,'gap_count',None),
            'dynamic_difference_from_current_deg':None if name=='current' else stats(angle(p[movement],series['current'][movement]))}
        series[name]=p; bias_series[name]=biases
    output=path/'mahony_comparison'; output.mkdir(exist_ok=True)
    report={'recording':str(path),'timebase':manifest['analysis_timebase'],'samples':len(t),
        'device_interval_ms':stats(dt*1000),'host_interval_ms':stats(host*1000),
        'gaps_over_30ms':int(sum(dt>.030001)),
        'physical_start_end_acc_direction_difference_deg':float(angle(start_up,end_up)),
        'end_static_acc_angular_spread_deg':stats(angle(unit(raw[b,4:7]),end_up)),
        'initial_static_gyro_p95_dps':float(np.percentile(np.linalg.norm(raw[a,1:4],axis=1),95)),
        'current_bias_ready':local.bias_ready,'current_gravity_ready':local.neutral_up is not None,
        'device_settings_at_start':manifest.get('device_settings_at_start'),
        'method':'gui_madgwick uses original normalized-gradient six-axis equations, beta=0.1; beta=0.033/0.05 are exploratory. All Madgwick trials hold >200ms gaps. Native device timestamps for current/raw Mahony. gui_mahony uses Kp=1 Ki=0 and holds >200ms gaps. gui_vqf uses the same causal uniform-grid adapter as GUI and holds >200ms gaps, with no extrapolation. No magnetometer, vision or RPY. Parameter sweep is exploratory, not held-out validation.',
        'metrics':metrics}
    # Supplementary uniform same-input VQF comparison, kept distinct from native clock run.
    try:
        from vqf import VQF
        grid,measure,hz=resample(t,raw,dt,None,manifest['analysis_timebase'])
        vqf=VQF(1/hz); vectors=[]
        for row in measure:
            vqf.update(np.deg2rad(row[:3]),row[3:]*9.80665)
            vectors.append(quat_wxyz_to_rotation(vqf.getQuat6D()).T@np.array([0,0,1.]))
        p=np.array(vectors); sa=(grid>=start_s-2)&(grid<start_s); sb=(grid>=total-2)&(grid<total)
        report['supplementary_vqf_uniform']={'hz':hz,'return_tilt_deg':float(angle(unit(np.mean(p[sa],axis=0)),unit(np.mean(p[sb],axis=0)))),'end_static_residual_deg':stats(angle(p[sb],end_up)), 'note':'Uniform interpolation only; not native-timestamp comparison.'}
    except ImportError: report['supplementary_vqf_uniform']=None
    (output/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    names=list(series)
    with (output/'timeseries.csv').open('w',newline='') as handle:
        writer=csv.writer(handle); writer.writerow(['elapsed_s','acc_norm_g']+[n+s for n in names for s in ('_up_x','_up_y','_up_z','_bias_x_dps','_bias_y_dps','_bias_z_dps')])
        for i,stamp in enumerate(t): writer.writerow([stamp,np.linalg.norm(raw[i,4:7])]+[x for n in names for x in np.r_[series[n][i],bias_series[n][i]]])
    # Standalone plot of final static residual, plus movement disagreement. No external plotting dependencies.
    colors=['#2563eb','#dc2626','#f97316','#16a34a','#9333ea','#0891b2','#a16207','#be185d','#475569','#222222','#0d9488','#7c3aed','#c2410c','#4d7c0f']
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="850"><rect width="100%" height="100%" fill="white"/>']
    for panel,(title,mask,xmin,xmax,ymax,values) in enumerate([
        ('Final static gravity-direction residual (deg)',t>=end_s,end_s,total,max(1.,max(float(np.max(angle(p[t>=end_s],end_up))) for p in series.values()))*1.05,{n:angle(p,end_up) for n,p in series.items()}),
        ('Difference from current during motion (deg), NOT accuracy',np.isfinite(series['current']).all(axis=1),0,total,max(1.,max(float(np.nanmax(angle(p,series['current']))) for p in series.values()))*1.05,{n:angle(p,series['current']) for n,p in series.items()})]):
        top=45+panel*300
        svg.append(f'<text x="65" y="{top-12}" font-size="18">{title}</text><path d="M65 {top} V{top+220} H1150" stroke="#333" fill="none"/>')
        for j in range(5):
            y=top+220-j*55
            svg.append(f'<text x="8" y="{y}" font-size="12">{j*ymax/4:.2f}</text>')
        for j,(n,p) in enumerate(series.items()):
            idx=np.flatnonzero(mask & np.isfinite(values[n]))
            pts=' '.join(f'{65+(t[i]-xmin)/(xmax-xmin)*1085:.1f},{top+220-values[n][i]/ymax*220:.1f}' for i in idx)
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{colors[j]}" stroke-width="1.5"/>')
        svg.append(f'<text x="65" y="{top+242}" font-size="12">{xmin:g}s</text><text x="1100" y="{top+242}" font-size="12">{xmax:g}s</text>')
    for j,n in enumerate(names): svg.append(f'<text x="{65+j%3*375}" y="{685+j//3*27}" fill="{colors[j]}" font-size="15">{n}</text>')
    svg.append('</svg>'); (output/'comparison.svg').write_text('\n'.join(svg))
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('recording',type=Path)
    analyze(parser.parse_args().recording.resolve())
