"""Refit the four current EOF inputs using the original code and explicit settings.

Without --execute, print the commands only. Rebuilt data go into dataset_rebuilt,
separate from the exact current inputs in dataset.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SPECS = {
    'ssh': ('ssh_glorys', 'build_ssh_regional_eof.py', 'SSH', 'SSH_GLORYS', '0.92', '10'),
    'wind': ('windstress_era5', 'build_wind_regional_eof.py', 'SSW', 'SSW_ERA5', '5', '5'),
}

def local_path(value):
    if os.name != 'nt' and len(value) > 2 and value[1:3] == ':/':
        return Path('/mnt') / value[0].lower() / value[3:]
    return Path(value)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field', choices=['all', *SPECS], default='all')
    p.add_argument('--paths', type=Path, default=ROOT / 'preprocessing/glorys_era5/paths.json')
    p.add_argument('--output-root', type=Path, default=ROOT / 'dataset_rebuilt/EOF')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    paths = json.loads(args.paths.read_text(encoding='utf-8'))
    for field in SPECS if args.field == 'all' else [args.field]:
        family, script, old_prefix, prefix, modes, cap = SPECS[field]
        source = local_path(paths[field])
        output = args.output_root.resolve() / family / 'features'
        command = [sys.executable, str(ROOT / 'preprocessing/shared_eof' / script),
                   '--output-dir', str(output), '--fit-end-date', '2019-12-31',
                   '--n-modes', modes, '--max-modes', cap,
                   '--anomaly-method', 'dayofyear', '--clim-smooth-window', '15',
                   '--min-valid-fraction', '0.95']
        if field == 'wind':
            metadata = json.loads((ROOT / 'dataset/EOF' / family / 'features' /
                                   'SSW_ERA5_EOF_fit_metadata.json').read_text())
            regions = [name + ':' + ','.join(map(str, bounds))
                       for name, bounds in metadata['region_bounds'].items()]
            command += ['--taux-path', str(source / 'taux'), '--tauy-path', str(source / 'tauy'),
                        '--half-open-regions', '--regions', *regions]
        else:
            command += ['--data-path', str(source), '--region-source', 'map',
                        '--region-map-path', str(ROOT / 'preprocessing/regions' /
                                                (family + '_region_label_map.npy')),
                        '--region-map-orientation', 'data', '--min-points-for-eof', '50']
        print(subprocess.list2cmdline(command), flush=True)
        if not args.execute:
            continue
        if not source.is_dir():
            raise FileNotFoundError(source)
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f'Refusing to replace existing EOF files: {output}')
        subprocess.run(command, cwd=ROOT, check=True)
        # The original scripts save generic names and no dates.npy. Adapt only packaging.
        import numpy as np
        import pandas as pd
        for file in list(output.iterdir()):
            if file.name.startswith(old_prefix + '_EOF_'):
                file.rename(output / (prefix + file.name[len(old_prefix):]))
        stem = prefix + '_EOF_features_100E-140E_15S-10N'
        frame = pd.read_csv(output / (stem + '.csv'), index_col=0)
        dates = pd.to_datetime(frame.index, errors='raise')
        values = np.load(output / (stem + '.npy'))
        if values.shape != frame.shape or dates.has_duplicates or not dates.is_monotonic_increasing:
            raise ValueError('Invalid rebuilt feature shape or dates.')
        np.save(output / (stem + '_dates.npy'), dates.to_numpy(dtype='datetime64[ns]'))
        print(f'Built {family}: {values.shape}; {dates[0].date()} to {dates[-1].date()}', flush=True)

if __name__ == '__main__':
    main()
