# GPU-Accelerated Procedural Terrain Generation
**CS4220 Final Project**

Procedural terrain generation is used in game development to create heightmaps —
grids where each cell holds an elevation value. Computing this on the CPU is slow
because the number of cells grows quadratically with resolution, so a 4096×4096
map has over 16 million cells to evaluate. This project parallelizes that workload
on a GPU using CUDA, making high-resolution generation feasible in real time.

The noise algorithm is **Fractional Brownian Motion (fBm)**: six octaves of
2D Perlin noise summed with decreasing amplitude. Each cell is computed
independently, so the problem maps perfectly onto one GPU thread per cell.

---

## What's in this repo

| File | Description |
|---|---|
| `terrain.cu` | All source code — CPU baseline, both GPU kernels, benchmark, output |
| `README.md` | This file |

### Where the key code lives (inside `terrain.cu`)

| Function | Line | What it does |
|---|---|---|
| `terrain_h()` | ~166 | CPU sequential baseline |
| `terrain_Kernel()` | ~225 | GPU Kernel 1 — constant memory |
| `terrain_tiled_Kernel()` | ~308 | GPU Kernel 2 — shared memory (the optimization) |
| `block_size_experiment()` | ~417 | Benchmark sweeping 8×8, 16×16, 32×32 block sizes |
| `main()` | ~461 | Runs everything, saves `.raw` files, verifies correctness |

---

## Hardware / Software requirements

- **GPU**: NVIDIA GPU with CUDA compute capability 6.0 or higher
  (tested on NCSA Delta GPU cluster)
- **CUDA Toolkit**: 11.0 or later
- **OS**: Linux (uses `gettimeofday` from `<sys/time.h>`)
- **Compiler**: `nvcc` (comes with the CUDA Toolkit)

No external libraries needed beyond the CUDA runtime and standard C library.

---

## How to compile

```bash
nvcc -O2 -o terrain terrain.cu
```

---

## How to run

```bash
./terrain <resolution>
```

`<resolution>` is one integer — the terrain will be `resolution × resolution` cells.

**Examples:**
```bash
./terrain 513
./terrain 1025
./terrain 2049
./terrain 4097
```

### What it prints

For each resolution the program prints:
- CPU time
- Per-stage breakdown for each GPU kernel (malloc, H2D transfer, kernel, D2H transfer)
- Block size experiment results (8×8 vs 16×16 vs 32×32)
- Correctness check: `TEST PASSED` or `TEST FAILED` for both GPU kernels vs CPU

### Output files

Three 16-bit RAW heightmap files are written to the current directory:
```
terrain_cpu_<res>.raw
terrain_gpu_<res>.raw
terrain_tiled_<res>.raw
```
These are Unity Terrain-compatible and can be imported directly in Unity via
*Terrain Settings → Import Raw*.

> **Resolution note:** Terrain heightmaps define elevation at vertices, not cells. A grid of
> n×n quads requires (n+1)×(n+1) vertices, so standard terrain resolutions are 2^n + 1
> (e.g. 513, 1025, 2049, 4097). Use these values for output that's directly compatible with
> Unity, Unreal, or any standard terrain tool.

---

## Reproducing the benchmark from the project report

Run at each resolution used in the paper:

```bash
for res in 513 1025 2049 4097; do
    echo "=== $res ===" && ./terrain $res
done
```
