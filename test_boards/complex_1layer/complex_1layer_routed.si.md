# ViaPath Signal Integrity Report — complex_1layer

- **Stackup:** 1L Standard FR-4 (1.6mm, 1oz) (1 layer)
- **SI Health Score:** **75 / 100**
- **Total Trace Length:** 454.87 mm
- **Total Vias:** 0
- **Max Power IR Drop:** 249.97 mV
- **Max Diff Pair Skew:** 0.000 mm
- **Max Parallel Crosstalk (<3W):** 30.34 mm
- **Warnings / Errors:** 2 / 1

## Per-Net Metrics

| Net | Role | Width (mm) | Length (mm) | Vias | Layers | Z0 Target/Ach (Ω) | Delay (ps) | IR Drop (mV) | XTalk (mm) |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| GND | ground | 0.593 | 154.43 | 0 | F.Cu | - | 850.9 | 250.0 | 30.3 |
| CLK_50R | impedance | 0.950 | 11.37 | 0 | F.Cu | 50 / 53.9 | 62.9 | 0.3 | 4.3 |
| RF_ANT | impedance | 0.950 | 8.12 | 0 | F.Cu | 50 / 53.9 | 44.9 | 0.2 | 0.0 |
| 3V3 | power | 0.500 | 47.13 | 0 | F.Cu | - | 259.4 | 37.1 | 30.3 |
| 5V | power | 0.500 | 34.13 | 0 | F.Cu | - | 187.9 | 33.6 | 7.8 |
| VIN | power | 0.529 | 12.86 | 0 | F.Cu | - | 70.8 | 18.0 | 0.0 |
| CS_A | signal | 0.300 | 15.28 | 0 | F.Cu | - | 84.0 | 1.2 | 15.3 |
| CS_B | signal | 0.300 | 14.06 | 0 | F.Cu | - | 77.2 | 1.1 | 0.0 |
| IRQ_N | signal | 0.300 | 27.56 | 0 | F.Cu | - | 151.4 | 2.3 | 0.0 |
| LED0 | signal | 0.300 | 7.30 | 0 | F.Cu | - | 40.1 | 0.6 | 0.0 |
| LED0_A | signal | 0.300 | 4.50 | 0 | F.Cu | - | 24.7 | 0.4 | 0.0 |
| LED1 | signal | 0.300 | 8.25 | 0 | F.Cu | - | 45.3 | 0.7 | 0.0 |
| LED1_A | signal | 0.300 | 4.50 | 0 | F.Cu | - | 24.7 | 0.4 | 0.0 |
| SPI_D0 | signal | 0.300 | 12.92 | 0 | F.Cu | - | 71.0 | 1.1 | 0.0 |
| SPI_D1 | signal | 0.300 | 12.51 | 0 | F.Cu | - | 68.7 | 1.0 | 0.0 |
| SPI_D2 | signal | 0.300 | 12.51 | 0 | F.Cu | - | 68.7 | 1.0 | 0.0 |
| SPI_D3 | signal | 0.300 | 12.92 | 0 | F.Cu | - | 71.0 | 1.1 | 0.0 |
| UART_RX | signal | 0.300 | 27.36 | 0 | F.Cu | - | 150.3 | 2.2 | 0.0 |
| UART_TX | signal | 0.300 | 27.15 | 0 | F.Cu | - | 149.2 | 2.2 | 2.2 |

## Issues & Recommendations

- **[INFO] return_path** (`CLK_50R`): 1-layer board: no dedicated reference plane; using CPWG impedance control
- **[WARN] power_ir** (`GND`): High DC IR drop: 250.0 mV at 1.95 A (width 0.59 mm)
- **[ERROR] power_ir** (`GND`): Trace width 0.59 mm undersized for 1.95 A (IPC-2221 limit 1.63 A)
- **[INFO] return_path** (`RF_ANT`): 1-layer board: no dedicated reference plane; using CPWG impedance control
- **[WARN] crosstalk** (`CLK_50R <-> CS_A`): Parallel run 4.3 mm at 2.38 mm gap (<3W spacing rule)
