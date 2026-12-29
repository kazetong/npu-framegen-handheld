# NPU Frame Generation on Snapdragon (Hexagon HTP)

Experimental neural frame interpolation on the Qualcomm Hexagon NPU: takes two
consecutive rendered frames, runs an optical-flow network on the NPU, and
synthesises an in-between frame on the GPU. Built and measured on an
**AYN Odin 3 (Snapdragon 8 Elite / SM8750, HTP v79)** under gamescope.

> **Status: retired / research archive.** The project ran end-to-end but did not
> meet the latency budget for 60 Hz output, so it was shut down. Everything is
> published here so the measurements and the dead ends are not lost.

## What works

- Optical-flow network (`IFRNet-S`, 832x480, INT8) quantised for HTP v79 and
  converted to a QNN context binary, executed on the Hexagon NPU.
- GPU warp pass (Adreno) that synthesises the intermediate frame from the two
  real frames plus the flow field.
- A Vulkan layer that hooks the swapchain, a sidecar daemon that talks to the
  NPU, and a Decky plugin that wires it into per-game Steam launch options.
- Classic-layer path (`vktri` / `vkcube`) measured with real interpolation:
  **60 -> 240 present/s, skipped=0**.

## Why it was retired

End-to-end latency (submit to present) landed at **20-26 ms**, over the 8.3 ms
budget a 60 Hz output needs for a 2x frame rate. Breakdown and attempted fixes
are in [`docs/npu-framegen-consolidated.md`](docs/npu-framegen-consolidated.md):

- Optical flow on the NPU: ~12.9 ms (240x416 INT8, the minimum that still gives
  usable flow).
- GPU warp: ~0.41 ms.
- Everything else is sync and transport overhead.

Getting under budget would need a smaller flow field (180x320, not reached), a
fused on-chip graph, or a different output strategy.

## Hardware caveat: HTP v79 multithreading is broken

On HTP v79, running **3 or more HVX threads** produces wrong output: a single
bit (bit 37 of a 64-bit word) flips, in byte lane 84 (mod 128) of channel 20.
Pure memory-copy graphs are 100% correct; HVX and the tensor units are both
affected. It is independent of power state and temperature. With 1-2 threads
every run is correct.

Verified: 2 threads x 5 power corners x 100 runs = 500/500 identical output hash.

This project therefore pins **2 HVX threads** for every graph. Any daemon built
from this tree must keep that setting, or results will be silently wrong.
See [`docs/npu-frame-interpolation-research.md`](docs/npu-frame-interpolation-research.md)
for the full fault analysis.

## Layout

| Path | Contents |
| --- | --- |
| `src/` | C++ sources: sidecar daemon, Vulkan layers, benchmarks, end-to-end harness |
| `patches/` | gamescope fork patches and shaders (warp pass, frame ordering) |
| `docs/` | Research notes, measurements, status reports, the consolidated write-up |
| `decky-plugin/` | Decky Loader plugin that sets per-game launch options |
| `config/` | systemd unit, Vulkan implicit layer manifests |

## Build

Requires an aarch64 toolchain and the Qualcomm AI Engine Direct (QNN) SDK
headers (QAIRT 2.47.0.260601). The SDK is **not** included here.

```sh
# sidecar daemon
cd src && ./build_sidecar.sh

# benchmarks / end-to-end harness
./build.sh
```

Set `QNN_SDK_ROOT` to the unpacked SDK root (the folder containing
`include/QNN`) before building anything that links against QNN.

## Running (historical)

```sh
# 1. Vulkan layer + sidecar
sudo systemctl enable --now framegen-sidecar.service

# 2. per game
FRAMEGEN_NPU=1 FG_SIDECAR_SOCKET=/run/user/1000/gamescope-framegen.sock \
  /usr/libexec/armada/armada-game-launch %command%
```

Do **not** run this alongside another NPU consumer (e.g. an FSR4 NPU daemon or
a GPU frame-generation layer) on the same game: the NPU and the flow-field
budget do not survive it.

## Known unfinished

- Real-game quality A/B and frame-drop statistics (only synthetic and classic
  Vulkan paths were measured).
- gamescope `mode 1` real warp: resolution mismatch, needs flow upsampling or
  the NPU running at output resolution.
- 60 -> 120 Hz target: needs flow at 180x320 under 8.3 ms.

## License

Sources are published as-is for reference. See `LICENSE` notes in individual
files; the QNN SDK headers and runtime are Qualcomm's and are not redistributed
here.
