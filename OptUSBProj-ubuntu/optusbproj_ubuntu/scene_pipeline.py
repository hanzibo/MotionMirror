"""Small, JSON-safe frame lineage; never changes control freshness timestamps."""


def visual_pipeline(estimate, mapping_timing):
    transport = estimate.diagnostics.get('sam_transport', {})
    result = {k: v for k, v in transport.items()
              if k.endswith('_mono_ns') or k in
              ('session_id', 'job', 'inference_ms', 'worker_ms', 'input_skipped', 'result_skipped')}
    for section in ('capture_timing', 'worker_timing'):
        result.update({k: v for k, v in transport.get(section, {}).items()
                       if k.endswith('_mono_ns') or k in ('capture_count', 'output_count')})
    result.update(mapping_timing)
    result['captured_mono_ns'] = estimate.captured_mono_ns
    return result


def solve_pipeline(sample, started_s, completed_s):
    result = dict(sample.get('pipeline', {}))
    result.update(ik_started_mono_ns=round(started_s*1e9),
                  ik_completed_mono_ns=round(completed_s*1e9))
    pairs = {
        'capture_to_submit_ms': ('captured_mono_ns', 'input_submitted_mono_ns'),
        'input_wait_ms': ('input_submitted_mono_ns', 'prepare_mono_ns'),
        'prepare_ms': ('prepare_mono_ns', 'encoded_mono_ns'),
        'worker_roundtrip_ms': ('submitted_mono_ns', 'result_mono_ns'),
        'worker_read_ms': ('worker_read_started_mono_ns', 'worker_read_completed_mono_ns'),
        'worker_compute_and_post_ms': ('worker_read_completed_mono_ns', 'worker_export_started_mono_ns'),
        'worker_export_ms': ('worker_export_started_mono_ns', 'worker_emitted_mono_ns'),
        'result_build_ms': ('result_mono_ns', 'published_mono_ns'),
        'gui_delivery_ms': ('published_mono_ns', 'gui_consumed_mono_ns'),
        'stl_mapping_ms': ('stl_started_mono_ns', 'stl_completed_mono_ns'),
        'gui_to_stl_ms': ('gui_consumed_mono_ns', 'stl_completed_mono_ns'),
        'stl_to_snapshot_ms': ('stl_completed_mono_ns', 'snapshot_published_mono_ns'),
        'hybrid_ms': ('hybrid_started_mono_ns', 'hybrid_completed_mono_ns'),
        'snapshot_to_ik_ms': ('snapshot_published_mono_ns', 'ik_started_mono_ns'),
        'capture_to_ik_ms': ('captured_mono_ns', 'ik_started_mono_ns'),
    }
    result['durations_ms'] = {name: (result[end]-result[start])/1e6
                              for name, (start, end) in pairs.items()
                              if isinstance(result.get(start), (int, float))
                              and isinstance(result.get(end), (int, float))}
    return result
