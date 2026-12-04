#!/usr/bin/env python3
"""Integration regression for the air application's independent IGRF site.

Requires a built OpenMP air application, PyYAML, and its normal runtime data
(CORSIKA_DATA / FLUPRO / PYTHIA8DATA). Each run stops a sub-cut photon; it does
not simulate a shower. Optional --second-atmosphere checks a second density
profile when the application includes additional atmosphere models.
"""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--second-atmosphere')
    args = parser.parse_args()
    binary = args.binary.resolve()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    help_text = subprocess.check_output([str(binary), '--help'], text=True)
    energy = ['--energy_range', '1', '1'] if '--energy_range' in help_text else ['-E', '1']
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    (root / 'cache').mkdir(exist_ok=True)
    records = {}

    def run(name, extra):
        destination = root / name
        command = [str(binary), '--pdg', '22', *energy, '-N', '1', '--seed', '1',
                   '--emcut', '2', '--geomagnetic-model', 'IGRF14',
                   '--geomagnetic-year', '2027', '--em-backend', 'kokkos-proposal',
                   '--radio-backend', 'kokkos', '--kokkos-execution', 'openmp',
                   '--gpu-aux-cache-dir', str(root / 'cache'),
                   '-f', str(destination), *extra]
        with (root / (name + '.log')).open('w') as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=180)
        config = yaml.safe_load((destination / 'gpu_em/config.yaml').read_text())
        records[name] = config['environment']
        return records[name]

    site = ['--site-latitude', '42.93333333333333', '--site-longitude',
            '86.68333333333332', '--observation-level', '2650']
    base = run('site', site)
    assert base['latitude_deg'] == float(site[1])
    assert base['longitude_deg'] == float(site[3])
    assert base['altitude_m'] == 2650
    expected = [2.4899807464109573e-5, -1.1290406199095878e-6,
                -5.13485939312273e-5]
    for axis, value in zip('xyz', expected):
        assert math.isclose(base['magnetic_field_T'][axis], value, rel_tol=1e-11)
    changed_n = run('changed_refractivity', site + ['--sea-level-refractive-index', '1.00028'])
    assert base == changed_n
    table = root / 'refractivity.dat'
    table.write_text('0 0.001 1000 0.0003\n120 1e-12 0 1e-9\n')
    external = run('external_refractivity', site + ['--refractivity-file', str(table)])
    assert base == external
    legacy = run('legacy_site', ['--observation-level', '2680.444195'])
    assert legacy['latitude_deg'] == 42.5527
    assert legacy['longitude_deg'] == 86.4153816422
    assert legacy['altitude_m'] == 2680.444195
    assert legacy['magnetic_field_T'] != base['magnetic_field_T']
    sea_level = run('sea_level', site[:4])
    assert sea_level['altitude_m'] == 0
    assert sea_level['magnetic_field_T'] != base['magnetic_field_T']
    if args.second_atmosphere:
        other = run('second_atmosphere', site + ['--atmosphere', args.second_atmosphere])
        assert other == base
    (root / 'results.json').write_text(json.dumps(dict(passed=True, runs=records), indent=2) + '\n')
    print(f'{len(records)} site/refractivity cases passed')


if __name__ == '__main__':
    main()
