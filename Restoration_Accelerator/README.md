# Restoration Accelerator (`restoration_accelerator`)

Pure standard-cell, synthesizable Verilog-2001 RTL and self-checking testbench for a layer-reused programmable recurrent video restoration accelerator targeting **SCL Mohali 180 nm CMOS** MPW silicon.

## Key Specifications

| Parameter | Specification |
| --- | --- |
| **Top-Level Module** | `restoration_accelerator` (`rtl/restoration_accelerator.v`) |
| **Target Process & Die** | SCL Mohali 180 nm CMOS, 2 mm × 2 mm MPW die |
| **Synthesis Style** | 100% pure standard-cell Verilog-2001 (0 SRAM macros, 0 FPGA primitives, 0 `$readmemh`/`initial` blocks in RTL) |
| **Pin Count** | 30 signal pins (fits 40 / 48 / 64-pin CQFP or CPGA with ample VDD/VSS pads) |
| **Clocking** | Single clock domain (`clk`, 50 MHz target / 20 ns period); SPI pins 2-FF synchronized internally (`f_sck <= f_clk / 8`) |
| **Chip ID** | `0x5241_0180` (`"RA"`, rev `0x0180`) |

---

## Supported Operating Modes (`CTRL.mode[2:0]`)

| Mode | Name | Description |
| ---: | --- | --- |
| `0` | `OP_CONV_MAC` | 4-lane INT8 Conv / ConvT MAC (`PE = 1..4`): weight-stationary (`K <= 64`, 256 B on-chip weight bank) or arbitrary-`K` streaming-weight (`K <= 4095`), elastic MAC skip, 32-bit bias, round-half-up shift (`SHR`), ReLU, and `sat8` |
| `1` | `OP_WARP` | Bounded `R = 2` 1/16-pixel bilinear gather/warp |
| `2` | `OP_DECIDE` | Elastic row-quota gate decision (`max_c(g) >= tau && row_act < quota`) with shared 256×8 sigmoid LUT |
| `3` | `OP_BLEND` | Convex recurrent state updater: `sat8(hw + ((z * (c - hw) + 128) >>> 8))` |
| `4` | `OP_ADD` | Scaled residual / skip adder (`sa`, `sb`, `shr`, `shl`, ReLU, `sat8`) |
| `5` | `OP_LUT` | 256×8 programmable LUT at 1 byte/cycle |
| `6` | `OP_CSC` | Programmable 3×3 Q12 color-space converter (`BGR <-> RGB`, `YCbCr -> RGB`, etc.) |
| `7` | `OP_LOOP` / `OP_LOAD_W` | `w_stream = 0`: pad loopback self-test; `w_stream = 1`: fast 1-byte/cycle stream weight-bank load |

---

## Repository Structure

```text
Restoration_Accelerator/
├── rtl/
│   ├── filelist.f                   # Ordered RTL compilation list
│   ├── restoration_accelerator.v    # Top-level module (30 signal pins)
│   ├── ra_spi_cfg.v                 # Single-clock 24-bit SPI Mode-0 slave + shared 256x8 LUT
│   ├── ra_mac_engine.v              # 4-lane INT8 MAC + 256B weight bank + elastic skip + PPU
│   ├── ra_warp_unit.v               # 1/16-pixel bilinear gather/warp unit
│   ├── ra_decide_unit.v             # Elastic row-quota gate decision unit
│   ├── ra_blend_unit.v              # Convex recurrent state blender
│   ├── ra_add_unit.v                # Scaled residual/skip adder
│   ├── ra_csc_unit.v                # Serial Q12 3x3 color-space converter
│   └── ra_skid.v                    # Registered output skid buffer (breaks ready comb loops)
└── tb/
    ├── tb_restoration_accelerator.v # 11-test self-checking verification testbench
    ├── run_sim.ps1                  # Vivado xsim runner (Windows PowerShell)
    └── vectors/                     # Golden INT8 weights, inputs, outputs, and sigmoid LUT
        ├── conv_stat_meta.txt
        ├── conv_stat_w.hex
        ├── conv_stat_x.hex
        ├── conv_stat_y.hex
        └── lut_sig.hex
```

---

## Top-Level Interface (30 Signal Pins)

| Group | Signals | Width | Direction |
| --- | --- | ---: | --- |
| **Clock & Reset** | `clk`, `rst_n` | 2 | Input |
| **SPI Control (Mode 0)** | `spi_sck`, `spi_cs_n`, `spi_mosi`, `spi_miso` | 4 | 3 In / 1 Out |
| **Input Stream** | `in_data[7:0]`, `in_valid`, `in_ready`, `in_last` | 11 | 10 In / 1 Out |
| **Output Stream** | `out_data[7:0]`, `out_valid`, `out_ready`, `out_last` | 11 | 10 Out / 1 In |
| **Status / IRQ** | `busy`, `irq` | 2 | Output |

---

## SPI Configuration Protocol & Register Map

24-bit MSB-first SPI Mode-0 frame (`CPOL = 0`, `CPHA = 0`):
- **Bit 23**: `RW` (`1` = Write, `0` = Read)
- **Bits 22:16**: `ADDR[6:0]`
- **Bits 15:0**: `WDATA[15:0]` (MOSI) / `RDATA[15:0]` (MISO)

| Address | Register | Description |
| --- | --- | --- |
| `0x00`–`0x01` | `CHIP_ID_LO` / `CHIP_ID_HI` | Read-only chip ID (`0x0180` / `0x5241`) |
| `0x02` | `CTRL` | Mode select, enable, soft reset, clear stats, `w_stream`, `elastic_en`, `relu`, `reset_row` |
| `0x03` | `STATUS` | `busy`, `irq`, `in_ready`, `out_valid`, active mode |
| `0x04`–`0x05` | `CONV_CFG` / `PE_CFG` | Kernel length `K`, shift `SHR`, active lanes `PE` |
| `0x06` | `ADD_CFG` | Residual adder shifts (`sa`, `sb`, `shr`, `shl`, `relu`) |
| `0x07`–`0x0A` | `DECIDE` / `WARP` | Gate threshold `tau`, `c_gate`, `row_w`, `quota`, `c_warp` |
| `0x10`–`0x17` | `BIAS0`–`BIAS3` | Four 32-bit signed lane biases (LO/HI pairs) |
| `0x18`–`0x1B` | `LUT` / `WEIGHT` | Auto-incrementing pointers & data ports for 256×8 LUT and 256 B weight bank |
| `0x20`–`0x2E` | `CSC_COEF` / `PRE` / `POST` | 3×3 Q12 matrix coefficients and pre/post offsets |
| `0x30`–`0x37` | `STAT_*` | 32-bit telemetry counters: active cycles, active MAC ops, skipped MAC ops, output bytes |

---

## Running Simulation

### Vivado `xsim` (Windows PowerShell)

```powershell
# From inside Restoration_Accelerator/
# Optional: override Vivado bin path if not installed at C:\Xilinx\Vivado\2023.2\bin
# $env:VIVADO_BIN = "C:\Xilinx\Vivado\2024.1\bin"
.\tb\run_sim.ps1
```

### Verification Suite (`tb/tb_restoration_accelerator.v`)

The testbench runs **11 self-checking tests** covering every operating mode and real trained INT8 model vectors (`tb/vectors/`):

1. SPI `CHIP_ID` readback (`0x5241_0180`) and register R/W
2. Mode 7 hardware loopback with backpressure
3. Mode 5 programmable 256×8 LUT via SPI auto-increment
4. Mode 4 scaled residual add (rounding, ReLU, `sat8`)
5. Mode 3 convex state blend
6. Mode 1 bounded 1/16-pixel bilinear warp
7. Mode 2 elastic row-quota gate decide (quota clamp + row wrap)
8. Mode 0 weight-stationary 4-lane Conv (`K = 27`, `PE = 4`)
9. Mode 0 streaming-weight Conv (`K = 72`, `PE = 3`) + elastic skip + telemetry counters
10. Mode 6 Q12 3×3 color-space converter (`BGR <-> RGB`)
11. Real trained INT8 restoration network layer `e0.0` loaded via SPI with output backpressure
