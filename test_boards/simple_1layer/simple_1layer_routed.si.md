# ViaPath Signal Integrity Report — simple_1layer

- **Stackup:** 1L Standard FR-4 (1.6mm, 1oz) (1 layer)
- **SI Health Score:** **95 / 100**
- **Total Trace Length:** 119.58 mm
- **Total Vias:** 0
- **Max Power IR Drop:** 59.82 mV
- **Max Diff Pair Skew:** 0.000 mm
- **Max Parallel Crosstalk (<3W):** 19.27 mm
- **Warnings / Errors:** 1 / 0

## Per-Net Metrics

| Net | Role | Width (mm) | Length (mm) | Vias | Layers | Z0 Target/Ach (Ω) | Delay (ps) | IR Drop (mV) | XTalk (mm) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| RF_CLK | clock | 0.900 | 18.41 | 0 | F.Cu | 50 / 54.8 | 101.8 | 0.5 | 19.3 |
| GND | ground | 0.600 | 60.77 | 0 | F.Cu | - | 334.8 | 59.8 | 19.3 |
| 3V3 | power | 0.600 | 22.45 | 0 | F.Cu | - | 123.7 | 14.7 | 0.0 |
| VIN | power | 0.600 | 12.80 | 0 | F.Cu | - | 70.5 | 15.8 | 0.0 |
| LED_A | signal | 0.250 | 5.16 | 0 | F.Cu | - | 28.3 | 0.5 | 0.0 |

## Issues & Recommendations

- **[INFO] return_path** (`RF_CLK`): 1-layer board: no dedicated reference plane; using CPWG impedance control
- **[WARN] crosstalk** (`GND <-> RF_CLK`): Parallel run 19.3 mm at 0.88 mm gap (<3W spacing rule)
