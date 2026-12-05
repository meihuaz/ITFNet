"""Call the original crop scripts with explicit paths, preserving their algorithms."""
import argparse
import importlib.util
from pathlib import Path

SCRIPTS = {
    'ssh': 'crop_ssh_glory_all_data2.py',
    'wind': 'crop_ssw_glory_all_data2.py',
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--field', choices=SCRIPTS, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(source)
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Input and output must be separate, non-nested directories.')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Use an empty output directory: {output}')
    # The original ocean crop scripts flatten filenames. Prevent duplicate overwrites.
    if args.field != 'wind':
        files = [x for x in source.rglob('*.npy') if x.stem not in {'lat', 'lon', 'lon_wrapped'}]
        if len({x.name for x in files}) != len(files):
            raise ValueError('Duplicate daily filenames across input subdirectories.')
    path = Path(__file__).parent / 'crop' / SCRIPTS[args.field]
    spec = importlib.util.spec_from_file_location('crop_original', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.INPUT_DIR, mod.OUTPUT_DIR = source, output
    mod.main()

if __name__ == '__main__':
    main()
