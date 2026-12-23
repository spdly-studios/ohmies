# ViaPath Signal Integrity Report — complex_1layer

- **Stackup:** 1L Standard FR-4 (1.6mm, 1oz) (1 layer)
- **SI Health Score:** **90 / 100**
- **Total Trace Length:** 441.67 mm
- **Total Vias:** 0
- **Max Power IR Drop:** 146.47 mV
- **Max Diff Pair Skew:** 0.000 mm
- **Max Parallel Crosstalk (<3W):** 36.80 mm
- **Warnings / Errors:** 2 / 0

## Per-Net Metrics

| Net | Role | Width (mm) | Length (mm) | Vias | Layers | Z0 Target/Ach (Ω) | Delay (ps) | IR Drop (mV) | XTalk (mm) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| CLK_50R | clock | 0.900 | 10.56 | 0 | F.Cu | 50 / 54.8 | 58.4 | 0.3 | 10.6 |
| GND | ground | 0.600 | 148.78 | 0 | F.Cu | - | 819.8 | 146.5 | 36.8 |
| RF_ANT | impedance | 0.900 | 7.65 | 0 | F.Cu | 50 / 54.8 | 42.3 | 0.2 | 0.0 |
| 3V3 | power | 0.600 | 46.10 | 0 | F.Cu | - | 254.0 | 30.3 | 36.8 |
| 5V | power | 0.600 | 33.16 | 0 | F.Cu | - | 182.7 | 27.2 | 0.0 |
| VIN | power | 0.600 | 11.89 | 0 | F.Cu | - | 65.5 | 14.6 | 0.0 |
| CS_A | signal | 0.250 | 14.17 | 0 | F.Cu | - | 77.8 | 1.4 | 14.8 |
| CS_B | signal | 0.250 | 14.00 | 0 | F.Cu | - | 76.9 | 1.4 | 0.0 |
| IRQ_N | signal | 0.250 | 27.52 | 0 | F.Cu | - | 151.2 | 2.7 | 0.0 |
| LED0 | signal | 0.250 | 7.30 | 0 | F.Cu | - | 40.1 | 0.7 | 0.0 |
| LED0_A | signal | 0.250 | 4.50 | 0 | F.Cu | - | 24.7 | 0.4 | 0.0 |
| LED1 | signal | 0.250 | 7.65 | 0 | F.Cu | - | 42.0 | 0.8 | 0.0 |
| LED1_A | signal | 0.250 | 4.50 | 0 | F.Cu | - | 24.7 | 0.4 | 0.0 |
| SPI_D0 | signal | 0.250 | 12.39 | 0 | F.Cu | - | 68.1 | 1.2 | 0.0 |
| SPI_D1 | signal | 0.250 | 12.31 | 0 | F.Cu | - | 67.6 | 1.2 | 0.0 |
| SPI_D2 | signal | 0.250 | 12.31 | 0 | F.Cu | - | 67.6 | 1.2 | 0.0 |
| SPI_D3 | signal | 0.250 | 12.39 | 0 | F.Cu | - | 68.1 | 1.2 | 0.0 |
| UART_RX | signal | 0.250 | 27.37 | 0 | F.Cu | - | 150.3 | 2.7 | 0.0 |
| UART_TX | signal | 0.250 | 27.11 | 0 | F.Cu | - | 148.9 | 2.7 | 2.2 |

## Issues & Recommendations

- **[INFO] return_path** (`CLK_50R`): 1-layer board: no dedicated reference plane; using CPWG impedance control
- **[WARN] power_ir** (`GND`): High DC IR drop: 146.5 mV at 1.20 A (width 0.60 mm)
- **[INFO] return_path** (`RF_ANT`): 1-layer board: no dedicated reference plane; using CPWG impedance control
- **[WARN] crosstalk** (`CLK_50R <-> CS_A`): Parallel run 10.6 mm at 2.28 mm gap (<3W spacing rule)
