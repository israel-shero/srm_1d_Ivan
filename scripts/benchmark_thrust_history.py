"""Measure full adapter runtime and thrust postprocessing for one PERF-01 workload."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np

from scripts.profile_case import fingerprint, process_peak_bytes
from scripts.run_cadence_sensitivity import _git_value, _runtime_versions, _sha256
from srm_1d import openmotor_adapter


WORKLOADS = {
    'chunc-startup': ('chunc', 50, 0.05),
    'chunc-transient': ('chunc', 200, 0.25),
    'chunc-full': ('chunc', 50, 3.0),
    'hasegawa-full': ('hasegawa_a', 100, 10.0),
}


def performance_digest(performance):
    digest = hashlib.sha256()
    for key, value in sorted(performance.items()):
        digest.update(key.encode())
        array = np.asarray(value)
        digest.update(array.dtype.str.encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workload', choices=WORKLOADS)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True, help='New JSON Lines report')
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error('Use at least two measured repeats')

    case_id, cells, duration = WORKLOADS[args.workload]
    config_path = Path('cases/baseline_configs.json')
    case = json.loads(config_path.read_text(encoding='utf-8'))['cases'][case_id]
    motor_path = Path(case['motor_path'])
    options = dict(case['run_options'], target_propellant_cells=cells,
                   t_max=duration, verbose=False, print_interval=0.0)
    if case['transport'].get('transport_path'):
        options['transport_path'] = str(Path(case['transport']['transport_path']).resolve())

    companion = Path(os.environ['SRM1D_OPENMOTOR_PATH'])
    metadata = {
        'workload': args.workload, 'options': options, 'repeats': args.repeats,
        'commit': _git_value('rev-parse', 'HEAD'),
        'status': _git_value('status', '--short'),
        'companion_commit': _git_value('rev-parse', 'HEAD', cwd=companion),
        'companion_status': _git_value('status', '--short', cwd=companion),
        'command': [sys.executable, *sys.argv],
        'benchmark_sha256': _sha256(Path(__file__)),
        'nozzle_sha256': _sha256(Path(openmotor_adapter.compute_motor_performance.__code__.co_filename)),
        'motor_sha256': _sha256(motor_path), 'config_sha256': _sha256(config_path),
        'platform': platform.platform(), 'python': platform.python_version(),
        'versions': _runtime_versions(),
    }

    postprocess = openmotor_adapter.compute_motor_performance
    postprocess_seconds = []

    def timed_postprocess(*call_args, **call_kwargs):
        start = perf_counter()
        performance = postprocess(*call_args, **call_kwargs)
        postprocess_seconds.append(perf_counter() - start)
        return performance

    with args.output.open('x', encoding='utf-8') as stream:
        print(json.dumps(metadata), file=stream, flush=True)
        reference = None
        with patch.object(openmotor_adapter, 'compute_motor_performance', timed_postprocess):
            for index in range(args.repeats + 1):
                start = perf_counter()
                result, performance, *_ = openmotor_adapter.run_from_ric(str(motor_path), **options)
                wall_seconds = perf_counter() - start
                postprocess_s, = postprocess_seconds
                postprocess_seconds.clear()
                observed = {'solver': fingerprint(result), 'performance_sha256': performance_digest(performance)}
                sample = dict(index=index, warmup=index == 0, adapter_s=wall_seconds,
                              postprocess_s=postprocess_s, process_peak_bytes=process_peak_bytes(),
                              outputs=observed)
                print(json.dumps(sample, allow_nan=False), file=stream, flush=True)
                if reference is None:
                    reference = observed
                elif observed != reference:
                    raise ValueError(f'Outputs changed on repeat {index} of {args.workload}')
                del result, performance


if __name__ == '__main__':
    main()
