# ViaPath Signal Integrity Report — simple_1layer

- **Stackup:** 1L Standard FR-4 (1.6mm, 1oz) (1 layer)
- **SI Health Score:** **95 / 100**
- **Total Trace Length:** 124.23 mm
- **Total Vias:** 0
- **Max Power IR Drop:** 74.94 mV
- **Max Diff Pair Skew:** 0.000 mm
- **Max Parallel Crosstalk (<3W):** 8.70 mm
- **Warnings / Errors:** 1 / 0

## Per-Net Metrics

| Net | Role | Width (mm) | Length (mm) | Vias | Layers | Z0 Target/Ach (Ω) | Delay (ps) | IR Drop (mV) | XTalk (mm) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| GND | ground | 0.500 | 63.43 | 0 | F.Cu | - | 349.1 | 74.9 | 8.7 |
| RF_CLK | impedance | 0.950 | 19.13 | 0 | F.Cu | 50 / 53.9 | 105.8 | 0.5 | 8.7 |
| 3V3 | power | 0.500 | 23.30 | 0 | F.Cu | - | 128.3 | 18.4 | 0.0 |
| VIN | power | 0.529 | 12.80 | 0 | F.Cu | - | 70.5 | 17.9 | 0.0 |
| LED_A | signal | 0.300 | 5.56 | 0 | F.Cu | - | 30.6 | 0.5 | 0.0 |

## Issues & Recommendations

- **[INFO] return_path** (`RF_CLK`): 1-layer board: no dedicated reference plane; using CPWG impedance control
- **[WARN] crosstalk** (`GND <-> RF_CLK`): Parallel run 8.7 mm at 0.87 mm gap (<3W spacing rule)
