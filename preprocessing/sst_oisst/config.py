"""OISST：固定 GLORYS 分区，EOF 目标 92%，每区最多 5 个。"""

from pathlib import Path

import hashlib

import json



HERE = Path(__file__).resolve().parent

PROJECT = HERE.parents[1]

ROOT = Path('E:/Data/ITF/SST_OISST')

SOURCE = ROOT / 'oisst_highres_day_npy'

SOURCE_NC = ROOT / 'sst.day.mean.2025.nc'

RAW = ROOT / 'SST_OISST'

CROP = ROOT / 'SST_OISST_cropped_100E-140E_15S-10N'

OUTPUT = PROJECT / 'dataset/EOF/sst_oisst'

N_MODES, MAX_MODES = 0.92, 5

FEATURES = OUTPUT / 'features'

RECON = OUTPUT / 'reconstruction'

GLORYS = Path('D:/Data/SST_glory')

GLORYS_GRID = GLORYS / 'SST_glory_cropped_100E-140E_15S-10N'

GLORYS_MAP = GLORYS / 'SST_glory_region_features_final_region_map_v1/region_label_map.npy'

GLORYS_METADATA = GLORYS / 'SST_glory_region_features_final_region_map_v1/SST_EOF_fit_metadata.json'

LEGACY = PROJECT / 'preprocessing/shared_eof'

START, END = '1993-01-01', '2025-12-31'

FIT_END = '2019-12-31'

STEM = 'SST_EOF_features_100E-140E_15S-10N'



def sha(path):

    h = hashlib.sha256()

    with Path(path).open('rb') as f:

        for block in iter(lambda: f.read(8*1024*1024), b''):

            h.update(block)

    return h.hexdigest()



def save_json(path, value):

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')



def split_name(date):

    return 'train' if str(date)[:10] <= FIT_END else ('validation' if str(date)[:10] <= '2021-12-31' else 'test')



# Package portability: retain original data locations on Windows, map drives in WSL.

import os as _os

if _os.name != 'nt':

    for _name, _value in list(globals().items()):

        if isinstance(_value, Path):

            _text = str(_value)

            if len(_text) > 2 and _text[1:3] == ':/':

                globals()[_name] = Path('/mnt') / _text[0].lower() / _text[3:]

