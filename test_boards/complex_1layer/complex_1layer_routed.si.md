# ViaPath Signal Integrity Report — complex_1layer

- **Stackup:** 1L Standard FR-4 (1.6mm, 1oz) (1 layer)
- **SI Health Score:** **90 / 100**
- **Total Trace Length:** 456.78 mm
- **Total Vias:** 0
- **Max Power IR Drop:** 197.72 mV
- **Max Diff Pair Skew:** 0.000 mm
- **Max Parallel Crosstalk (<3W):** 42.01 mm
- **Warnings / Errors:** 2 / 0

## Per-Net Metrics

| Net | Role | Width (mm) | Length (mm) | Vias | Layers | Z0 Target/Ach (Ω) | Delay (ps) | IR Drop (mV) | XTalk (mm) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| GND | ground | 0.759 | 156.34 | 0 | F.Cu | - | 863.0 | 197.7 | 42.0 |
| CLK_50R | impedance | 0.950 | 11.37 | 0 | F.Cu | 50 / 53.9 | 62.9 | 0.3 | 4.3 |
| RF_ANT | impedance | 0.950 | 8.12 | 0 | F.Cu | 50 / 53.9 | 44.9 | 0.2 | 0.0 |
| 3V3 | power | 0.600 | 47.13 | 0 | F.Cu | - | 259.7 | 30.9 | 42.0 |
| 5V | power | 0.600 | 34.13 | 0 | F.Cu | - | 188.1 | 28.0 | 11.7 |
| VIN | power | 0.600 | 12.86 | 0 | F.Cu | - | 70.9 | 15.8 | 0.0 |
| CS_A | signal | 0.250 | 15.28 | 0 | F.Cu | - | 83.9 | 1.5 | 15.0 |
| CS_B | signal | 0.250 | 14.06 | 0 | F.Cu | - | 77.2 | 1.4 | 0.0 |
| IRQ_N | signal | 0.250 | 27.56 | 0 | F.Cu | - | 151.4 | 2.7 | 0.0 |
| LED0 | signal | 0.250 | 7.30 | 0 | F.Cu | - | 40.1 | 0.7 | 0.0 |
| LED0_A | signal | 0.250 | 4.50 | 0 | F.Cu | - | 24.7 | 0.4 | 0.0 |
| LED1 | signal | 0.250 | 8.25 | 0 | F.Cu | - | 45.3 | 0.8 | 0.0 |
| LED1_A | signal | 0.250 | 4.50 | 0 | F.Cu | - | 24.7 | 0.4 | 0.0 |
| SPI_D0 | signal | 0.250 | 12.92 | 0 | F.Cu | - | 71.0 | 1.3 | 0.0 |
| SPI_D1 | signal | 0.250 | 12.51 | 0 | F.Cu | - | 68.7 | 1.2 | 0.0 |
| SPI_D2 | signal | 0.250 | 12.51 | 0 | F.Cu | - | 68.7 | 1.2 | 0.0 |
| SPI_D3 | signal | 0.250 | 12.92 | 0 | F.Cu | - | 71.0 | 1.3 | 0.0 |
| UART_RX | signal | 0.250 | 27.36 | 0 | F.Cu | - | 150.2 | 2.7 | 0.0 |
| UART_TX | signal | 0.250 | 27.15 | 0 | F.Cu | - | 149.1 | 2.7 | 2.2 |

## Issues & Recommendations

- **[INFO] return_path** (`CLK_50R`): 1-layer board: no dedicated reference plane; using CPWG impedance control
- **[WARN] power_ir** (`GND`): High DC IR drop: 197.7 mV at 1.95 A (width 0.76 mm)
- **[INFO] return_path** (`RF_ANT`): 1-layer board: no dedicated reference plane; using CPWG impedance control
- **[WARN] crosstalk** (`CLK_50R <-> CS_A`): Parallel run 4.3 mm at 2.40 mm gap (<3W spacing rule)
