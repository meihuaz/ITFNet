"""CMEMS SSS：固定 GLORYS 九分区，EOF 目标 92%，每区最多 5 个。"""

from pathlib import Path

import hashlib

import json

HERE=Path(__file__).resolve().parent

PROJECT=HERE.parents[1]

SOURCE=Path('E:/Data/ITF/SSS-CEMES/cmems_obs-mob_glo_phy-sss_my_multi_P1D')

ROOT=Path('E:/Data/ITF/SSS_CMEMS')

RAW=ROOT/'SSS_CMEMS'

CROP=ROOT/'SSS_CMEMS_cropped_100E-140E_15S-10N'

OUTPUT=PROJECT/'dataset/EOF/sss_cmems_multiobs'

N_MODES, MAX_MODES = 0.92, 5

FEATURES=OUTPUT/'features'

RECON=OUTPUT/'reconstruction'

GLORYS=Path('E:/Data/ITF/SSS_glory')

GLORYS_GRID=GLORYS/'SSS_glory_cropped_100E-140E_15S-10N'

GLORYS_MAP=GLORYS/'SSS_glory_region_features_final_region_map_v1/region_label_map.npy'

GLORYS_METADATA=GLORYS/'SSS_glory_region_features_final_region_map_v1/SSS_EOF_fit_metadata.json'

LEGACY=PROJECT/'preprocessing/shared_eof'

START,END='1993-01-01','2024-12-15'

FIT_END='2019-12-31'

STEM='SSS_EOF_features_100E-140E_15S-10N'



def sha(path):

    h=hashlib.sha256()

    with Path(path).open('rb') as f:

        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)

    return h.hexdigest()



def save_json(path,value):

    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)

    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')



def split_name(date):

    return 'train' if str(date)[:10]<=FIT_END else ('validation' if str(date)[:10]<='2021-12-31' else 'test')



# Package portability: retain original data locations on Windows, map drives in WSL.

import os as _os

if _os.name != 'nt':

    for _name, _value in list(globals().items()):

        if isinstance(_value, Path):

            _text = str(_value)

            if len(_text) > 2 and _text[1:3] == ':/':

                globals()[_name] = Path('/mnt') / _text[0].lower() / _text[3:]

