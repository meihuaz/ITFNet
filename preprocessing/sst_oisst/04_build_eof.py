"""第4步：原 SST_GLORYS 算法，EOF 目标 92%，每区最多 5 个。"""
import numpy as np
from config import *
import build_sst_glory_regional_eof as base

def main():
    reference = json.loads(GLORYS_METADATA.read_text(encoding='utf-8'))
    assert reference['fit_start'] == START and reference['fit_end'] == FIT_END
    sst, anomaly, labels, results, frame = base.run_pipeline(
        data_path=CROP, region_map_path=FEATURES/'fixed_glorys_regions_on_oisst_grid.npy',
        output_dir=FEATURES, start_date=START, region_source='map',
        n_modes=N_MODES, max_modes=MAX_MODES,
        anomaly_method='dayofyear', clim_smooth_window=15, min_valid_fraction=.95,
        min_points_for_eof=50, fit_end_date=FIT_END)
    np.save(FEATURES/f'{STEM}_dates.npy', frame.index.values.astype('datetime64[D]'))
    for label, result in results.items():
        assert result['selected_n_modes'] > 0
        np.savez_compressed(FEATURES/f'eof_state_region_{label}.npz', **{key:result[key] for key in
            ['pcs','eofs','iy','ix','weights','mean_weighted','explained_variance_ratio']})
    meta = json.loads((FEATURES/'SST_EOF_fit_metadata.json').read_text())
    meta.update(source_product='NOAA OISST', units='degC', anomaly_method='dayofyear', clim_smooth_window=15,
        min_valid_fraction=.95, area_weight='sqrt(cos(latitude))', fixed_glorys_map_sha256=sha(GLORYS_MAP),
        reference_metadata=str(GLORYS_METADATA), reference_metadata_sha256=sha(GLORYS_METADATA),
        implementation_sha256=sha(HERE/'build_sst_glory_regional_eof.py'))
    save_json(FEATURES/'SST_EOF_fit_metadata.json', meta)

if __name__ == '__main__':
    main()
