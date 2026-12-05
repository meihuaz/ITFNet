"""第4步：调用 GLORYS EOF 原流程的小幅扩展副本，保存拟合状态供重构。"""
import numpy as np
from config import *
import build_sss_regional_eof as base

def main():
    sss,anomaly,labels,results,frame=base.run_pipeline(
        data_path=CROP,region_map_path=FEATURES/'fixed_glorys_regions_on_cmems_grid.npy',
        output_dir=FEATURES,start_date=START,analysis_start_date=START,analysis_end_date=END,
        region_source="map",n_modes=N_MODES,max_modes=MAX_MODES,
        anomaly_method='dayofyear',clim_smooth_window=15,min_valid_fraction=.95,
        min_points_for_eof=50,fit_end_date=FIT_END)
    np.save(FEATURES/f'{STEM}_dates.npy',frame.index.values.astype('datetime64[D]'))
    for label,result in results.items():
        assert result['selected_n_modes']>0
        np.savez_compressed(FEATURES/f'eof_state_region_{label}.npz',**{k:result[k] for k in
            ['pcs','eofs','iy','ix','weights','mean_weighted','explained_variance_ratio']})
    metadata=json.loads((FEATURES/'SSS_EOF_fit_metadata.json').read_text())
    metadata.update(source_product='CMEMS SSS',source_variable='sos',units='.001',anomaly_method='dayofyear',
        clim_smooth_window=15,min_valid_fraction=.95,area_weight='sqrt(cos(latitude))',
        fixed_glorys_map_sha256=sha(GLORYS_MAP),
        implementation_sha256=sha(HERE/'build_sss_regional_eof.py'))
    save_json(FEATURES/'SSS_EOF_fit_metadata.json',metadata)

if __name__ == '__main__':
    main()
