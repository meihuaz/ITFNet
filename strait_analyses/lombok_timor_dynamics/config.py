"""Physical diagnostics; fixed regions selected before inspecting correlations."""
from pathlib import Path
ROOT = Path(__file__).resolve().parent
PROJECT=next(p for p in Path(__file__).resolve().parents if (p/'dataset').is_dir())
OUT = ROOT / 'results'
SSH = Path('E:/Data/ITF/SSH/SSH_glory_cropped_100E-140E_15S-10N')
WIND = Path('E:/Data/ITF/SSW/cropped_100E-140E_15S-10N')
AVISO = Path('D:/Data/SSH_AVISO/itf_aviso_0125deg/cropped')
START, END = '1993-01-01', '2024-12-15'
R, OMEGA, RHO, G = 6371000., 7.292115e-5, 1025., 9.81
BOXES = {
 'lombok_north': (115.4,116.4,-8.0,-7.0),
 'lombok_south': (115.4,116.4,-9.75,-8.75),
 'lombok_west': (115.50,115.83,-8.70,-8.30),
 'lombok_east': (115.92,116.25,-8.70,-8.30),
 'timor_upstream': (127.,129.,-11.5,-9.5),
 'timor_downstream': (123.,125.,-12.,-10.),
 'timor_north': (125.0,127.0,-10.5,-9.5),
 'timor_south': (125.0,127.0,-13.5,-12.5),
 'banda': (125.,131.,-7.5,-4.),
 'arafura': (132.,138.,-10.,-6.),
 'lombok_local': (115.,117.,-10.,-8.),
 'timor_local': (124.,128.,-13.,-10.),
 'W5': (113.,127.,-15.,-2.),
 'W6': (127.,140.,-15.,-2.),
 'coast_java': (110.,112.,-10.,-9.),
 'coast_bali': (114.,116.,-10.,-9.),
 'coast_sumba': (119.,121.,-11.,-10.),
 'coast_savu': (122.,124.,-11.5,-10.5),
}
WIND_BOXES = ['banda','arafura','lombok_local','timor_local','W5','W6']
for key in ['lombok_north','lombok_south','timor_upstream','timor_downstream']:
 x0,x1,y0,y1=BOXES[key]
 BOXES[key+'_wide']=(x0-.25,x1+.25,y0-.25,y1+.25)

def setup():
 for d in ['results','qa','figures','output/pdf','data']:
  (ROOT/d).mkdir(parents=True,exist_ok=True)
