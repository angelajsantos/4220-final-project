// CS4220 Final Project
// Angela Santos
// GPU-Accelerated Procedural Terrain Generation using fBm + Perlin Noise
//
// Motivation:
//   Procedural terrain generation is fundamental in game development. Heightmaps
//   define the elevation of every point on a terrain grid and are built by
//   evaluating a noise function at every cell. On the CPU this is expensive:
//   the number of cells grows quadratically with resolution, making real-time
//   generation at high resolutions (2048+) impractical.
//
// Approach:
//   Since each heightmap cell is computed independently, the workload is
//   embarrassingly parallel. This project uses CUDA to assign one GPU thread
//   per cell and evaluate Fractional Brownian Motion (fBm) -- six octaves of
//   Perlin noise summed with decreasing amplitude -- on the NCSA Delta GPU.
//
// What this file implements:
//   - CPU baseline:  terrain_h()              sequential fBm, one cell at a time
//   - GPU Kernel 1:  terrain_Kernel()         one thread per cell, permutation
//                                             table in constant memory
//   - GPU Kernel 2:  terrain_tiled_Kernel()   same, but cooperatively loads the
//                                             full 512-entry permutation table
//                                             into shared memory so the fBm hot
//                                             loop avoids constant memory traffic
//   - Benchmark:     block_size_experiment()  sweeps 8x8 / 16x16 / 32x32 blocks
//   - Output:        16-bit RAW heightmaps compatible with Unity Terrain
//
// Tested resolutions: 513x513 up to 4097x4097 (standard 2^n+1 terrain vertex grids)
//
// to compile: nvcc -O2 -o terrain terrain.cu
// to execute: ./terrain <resolution>   e.g. ./terrain 1025

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <sys/time.h>

// parameters
#define OCTAVES        6        // number of noise layers stacked together
#define SCALE          4.0f     // zooms noise, higher = more zoomed out terrain features
#define PERSISTENCE    0.5f     // octave has half the amp so coarse features dominate
#define LACUNARITY     2.0f     // octave runs at double the freq so it adds finer detail
#define TILE_SIZE      16       // default thread block dimension (16x16 = 256 threads per block)
#define MAX_BLOCK_SIZE 32       // upper bound for block size experiment

// CHECK macro (mirrors course style) 
#define CHECK(call) {                                                           \
    const cudaError_t cuda_ret = call;                                         \
    if (cuda_ret != cudaSuccess) {                                              \
        printf("Error: %s:%d, ", __FILE__, __LINE__);                          \
        printf("code: %d, reason: %s\n", cuda_ret, cudaGetErrorString(cuda_ret)); \
        exit(-1);                                                               \
    }                                                                           \
}
 
// stored in constant memory so all threads read from fast cached broadcast
__constant__ int PERM_d[512];   // lives in device (gpu) constant memory, table will be copied to here

// ken perlin's hardcoded permutation table, a canonical reference implementation in host (cpu) memory
const int PERM_h[512] = {
    151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,
    140,36,103,30,69,142,8,99,37,240,21,10,23,190,6,148,
    247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,
    57,177,33,88,237,149,56,87,174,20,125,136,171,168,68,175,
    74,165,71,134,139,48,27,166,77,146,158,231,83,111,229,122,
    60,211,133,230,220,105,92,41,55,46,245,40,244,102,143,54,
    65,25,63,161,1,216,80,73,209,76,132,187,208,89,18,169,
    200,196,135,130,116,188,159,86,164,100,109,198,173,186,3,64,
    52,217,226,250,124,123,5,202,38,147,118,126,255,82,85,212,
    207,206,59,227,47,16,58,17,182,189,28,42,223,183,170,213,
    119,248,152,2,44,154,163,70,221,153,101,155,167,43,172,9,
    129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,
    218,246,97,228,251,34,242,193,238,210,144,12,191,179,162,241,
    81,51,145,235,249,14,239,107,49,192,214,31,181,199,106,157,
    184,84,204,176,115,121,50,45,127,4,150,254,138,236,205,93,
    222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180,
    // repeat for wrap-around indexing
    151,160,137,91,90,15,131,13,201,95,96,53,194,233,7,225,
    140,36,103,30,69,142,8,99,37,240,21,10,23,190,6,148,
    247,120,234,75,0,26,197,62,94,252,219,203,117,35,11,32,
    57,177,33,88,237,149,56,87,174,20,125,136,171,168,68,175,
    74,165,71,134,139,48,27,166,77,146,158,231,83,111,229,122,
    60,211,133,230,220,105,92,41,55,46,245,40,244,102,143,54,
    65,25,63,161,1,216,80,73,209,76,132,187,208,89,18,169,
    200,196,135,130,116,188,159,86,164,100,109,198,173,186,3,64,
    52,217,226,250,124,123,5,202,38,147,118,126,255,82,85,212,
    207,206,59,227,47,16,58,17,182,189,28,42,223,183,170,213,
    119,248,152,2,44,154,163,70,221,153,101,155,167,43,172,9,
    129,22,39,253,19,98,108,110,79,113,224,232,178,185,112,104,
    218,246,97,228,251,34,242,193,238,210,144,12,191,179,162,241,
    81,51,145,235,249,14,239,107,49,192,214,31,181,199,106,157,
    184,84,204,176,115,121,50,45,127,4,150,254,138,236,205,93,
    222,114,67,29,24,72,243,141,128,195,78,66,215,61,156,180
};  

// cpu timer used to time cpu generation and total gpu wrapper calls
double myCPUTimer() {
    struct timeval tp;
    gettimeofday(&tp, NULL);
    return (double)tp.tv_sec + (double)tp.tv_usec / 1.0e6;
}

// verify: compares cpu and cpu heightmaps element-by-element within a tolerance
bool verify(float *cpu_out, float *gpu_out, int res) {
    const float tol = 1e-4f;
    for (int i = 0; i < res * res; i++) {
        float diff = fabsf(cpu_out[i] - gpu_out[i]);
        if (diff > tol) {
            printf("TEST FAILED at index %d: cpu=%.6f gpu=%.6f diff=%.6f\n",
                   i, cpu_out[i], gpu_out[i], diff);
            return false;
        }
    }
    printf("TEST PASSED\n\n");
    return true;
}

// writes the heightmap as a 16-bit RAW file (Unity Terrain-compatible) 
void save_raw(float *heightmap, int res, const char *filename) {
    FILE *f = fopen(filename, "wb");
    if (!f) { printf("Error: could not open %s\n", filename); return; }
    for (int i = 0; i < res * res; i++) {
        float h = fminf(fmaxf(heightmap[i], 0.0f), 1.0f);   // clamp before cast to prevent uint16 overflow
        uint16_t val = (uint16_t)(h * 65535.0f);            // map [0, 1] -> [0, 65535]
        fwrite(&val, sizeof(uint16_t), 1, f);
    }
    fclose(f);
    printf("Saved: %s\n", filename);
}

// ─────────────────────────────────────────────────────────────────────────────
// CPU IMPLEMENTATION
// ─────────────────────────────────────────────────────────────────────────────

static float fade_h(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); // perlin's smoothstep curve 6t^5 - 15t^4 + 10t^3
}   
static float lerp_h(float a, float b, float t) {
    return a + t * (b - a);     // linear interpolation between a and b by factor t 
}
// picks one of 8 gradient directions based on the low 3 bits of hash
static float grad_h(int hash, float x, float y) {
    int h = hash & 7;                               // use only 3 bits -> 8 possible gradients 
    float u = (h < 4) ? x : y;
    float v = (h < 4) ? y : x;
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v); // sign based on bits 0 and 1
}
// evaluates 2D perlin noise at (x, y) on the cpu
static float perlin_h(float x, float y) {
    int xi = (int)floorf(x) & 255;  // integer grid cell x, wrapped to [0, 255]
    int yi = (int)floorf(y) & 255;  // integer grid cell y, wrapped to [0, 255]
    float xf = x - floorf(x);       // fractional offset within cell [0, 1]
    float yf = y - floorf(y);
    float u  = fade_h(xf);          // smoothed x offset
    float v  = fade_h(yf);          // smoothed y offset
    // hash all four corner of the unit sqaure using the perm table as a 2d hash
    int aa = PERM_h[PERM_h[xi]     + yi];
    int ab = PERM_h[PERM_h[xi]     + yi + 1];
    int ba = PERM_h[PERM_h[xi + 1] + yi];
    int bb = PERM_h[PERM_h[xi + 1] + yi + 1];
    //interpolate gradient values across x, then across y 
    float x1 = lerp_h(grad_h(aa, xf,       yf      ), grad_h(ba, xf-1.0f, yf      ), u);
    float x2 = lerp_h(grad_h(ab, xf,       yf-1.0f ), grad_h(bb, xf-1.0f, yf-1.0f ), u);
    return lerp_h(x1, x2, v);
}

// CPU terrain generation: one cell at a time (sequential)
void terrain_h(float *heightmap, int res) {
    for (int row = 0; row < res; row++) {
        for (int col = 0; col < res; col++) {
            float nx = (float)col / (float)res; // normalize to [0, 1] so scale controls zoom
            float ny = (float)row / (float)res;

            float height    = 0.0f;
            float amplitude = 1.0f; // starts at 1, halved each octave (persistence)
            float frequency = 1.0f; // sstarts at 1, doubled each octave (lacunarity)
            float max_val   = 0.0f; // tracks sum of amp for normalization

            for (int i = 0; i < OCTAVES; i++) {
                height    += amplitude * perlin_h(nx * frequency * SCALE,
                                                  ny * frequency * SCALE);
                max_val   += amplitude;
                amplitude *= PERSISTENCE;   // each octave contributes less (0.5^i)
                frequency *= LACUNARITY;    // each octave adds finer detail (2^i)
            }
            // normalize: divide by max_val to undo amplitude accumulation then remap from [-1, 1] to [0, 1]
            heightmap[row * res + col] = (height / max_val + 1.0f) / 2.0f;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// GPU DEVICE FUNCTIONS (shared by both kernels)
// ─────────────────────────────────────────────────────────────────────────────

__device__ float fade_d(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}
__device__ float lerp_d(float a, float b, float t) {
    return a + t * (b - a);
}
__device__ float grad_d(int hash, float x, float y) {
    int h = hash & 7;
    float u = (h < 4) ? x : y;
    float v = (h < 4) ? y : x;
    return ((h & 1) ? -u : u) + ((h & 2) ? -v : v);
}
__device__ float perlin_d(float x, float y) {
    int xi = (int)floorf(x) & 255;
    int yi = (int)floorf(y) & 255;
    float xf = x - floorf(x);
    float yf = y - floorf(y);
    float u  = fade_d(xf);
    float v  = fade_d(yf);
    int aa = PERM_d[PERM_d[xi]     + yi];       // gpu version of perlin noise, reading from PERM_d
    int ab = PERM_d[PERM_d[xi]     + yi + 1];
    int ba = PERM_d[PERM_d[xi + 1] + yi];
    int bb = PERM_d[PERM_d[xi + 1] + yi + 1];
    float x1 = lerp_d(grad_d(aa, xf,       yf      ), grad_d(ba, xf-1.0f, yf      ), u);
    float x2 = lerp_d(grad_d(ab, xf,       yf-1.0f ), grad_d(bb, xf-1.0f, yf-1.0f ), u);
    return lerp_d(x1, x2, v);
}

// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 1: basic GPU kernel — one thread per heightmap cell
//           reads permutation table directly from constant memory each access
// ─────────────────────────────────────────────────────────────────────────────
__global__ void terrain_Kernel(float *heightmap, int res) {
    // each thread computes its own (col, row) from its block and thread indices
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col >= res || row >= res) return;   // boundary check: discard threads that fall outside the heightmap

    float nx = (float)col / (float)res; // normalize coordinates to [0, 1]
    float ny = (float)row / (float)res;

    float height    = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    float max_val   = 0.0f;
    // fBm loop: stack octaves layers of perlin noise with increasing freq
    for (int i = 0; i < OCTAVES; i++) {
        height    += amplitude * perlin_d(nx * frequency * SCALE,
                                          ny * frequency * SCALE);
        max_val   += amplitude;
        amplitude *= PERSISTENCE;
        frequency *= LACUNARITY;
    }
    // normalize and write result: row * res + col is the 1d index into the 2d grid
    heightmap[row * res + col] = (height / max_val + 1.0f) / 2.0f;
}

// GPU wrapper for kernel 1, handles alloc, transfer, launch, timing
void terrain_d(float *out_h, int res) {
    float *heightmap_d;
    int size = res * res * sizeof(float);

    // cudaMalloc, allocate and zero device memory for the ehightmap output
    double t0 = myCPUTimer();
    CHECK(cudaMalloc((void**)&heightmap_d, size));
    CHECK(cudaMemset(heightmap_d, 0, size));
    double t_malloc = myCPUTimer() - t0;

    // copy permutation table to constant memory (H2D transfer)
    t0 = myCPUTimer();
    CHECK(cudaMemcpyToSymbol(PERM_d, PERM_h, 512 * sizeof(int)));
    CHECK(cudaDeviceSynchronize());
    double t_h2d = myCPUTimer() - t0;

    // launch kernel, integer ceiling ensures we cover every cell even if  if res % TILE_SIZE != 0
    dim3 blockDim(TILE_SIZE, TILE_SIZE);
    dim3 gridDim((res + TILE_SIZE - 1) / TILE_SIZE,
                 (res + TILE_SIZE - 1) / TILE_SIZE);
    // use cuda events for kernel timing, more accurate than cpu timer for gpu execution
    cudaEvent_t ev_start, ev_stop;
    CHECK(cudaEventCreate(&ev_start));
    CHECK(cudaEventCreate(&ev_stop));
    CHECK(cudaEventRecord(ev_start));
    terrain_Kernel<<<gridDim, blockDim>>>(heightmap_d, res);
    CHECK(cudaGetLastError());              // catch any kernel launch config errors
    CHECK(cudaEventRecord(ev_stop));
    CHECK(cudaEventSynchronize(ev_stop));   // block cpu until gpu kernel finishes
    float kernel_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));
    double t_kernel = kernel_ms / 1000.0;

    // copy result back to host (D2H transfer)
    t0 = myCPUTimer();
    CHECK(cudaMemcpy(out_h, heightmap_d, size, cudaMemcpyDeviceToHost));
    CHECK(cudaDeviceSynchronize());
    double t_d2h = myCPUTimer() - t0;

    char klabel[128];
    snprintf(klabel, sizeof(klabel), "terrain_Kernel<<<(%d,%d,1),(%d,%d,1)>>>:",
             gridDim.x, gridDim.y, blockDim.x, blockDim.y);
    printf("\t %-60s %f s\n", "cudaMalloc:",  t_malloc);
    printf("\t %-60s %f s\n", "cudaMemcpy (H2D, permutation table):", t_h2d);
    printf("\t %-60s %f s\n", klabel, t_kernel);
    printf("\t %-60s %f s\n", "cudaMemcpy (D2H, heightmap):", t_d2h);

    CHECK(cudaEventDestroy(ev_start));
    CHECK(cudaEventDestroy(ev_stop));
    CHECK(cudaFree(heightmap_d));
}

// ─────────────────────────────────────────────────────────────────────────────
// KERNEL 2: tiled GPU kernel with shared memory
//           loads a tile of the permutation table into shared memory to reduce
//           repeated constant memory accesses across octaves
// ─────────────────────────────────────────────────────────────────────────────
__global__ void terrain_tiled_Kernel(float *heightmap, int res) {
    // shared memory: one copy of the full 512-entry table per block, is on-chip and shared by all threads in the same block
    __shared__ int perm_s[512];

    // cooperatively load all 512 entries into shared memory before computing anything
    // each thread loads entries spaced block_threads apart (strided loop)
    // e.g. with 256 threads: thread 0 loads [0, 256], thread 1 loads [1, 257], etc.
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int block_threads = blockDim.x * blockDim.y;
    for (int i = tid; i < 512; i += block_threads) {
        perm_s[i] = PERM_d[i];
    }
    __syncthreads();    // barrier: all threads must finish loading before any thread starts computing

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col >= res || row >= res) return;

    float nx = (float)col / (float)res;
    float ny = (float)row / (float)res;

    float height    = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    float max_val   = 0.0f;

    for (int i = 0; i < OCTAVES; i++) {
        float x = nx * frequency * SCALE;
        float y = ny * frequency * SCALE;

        int xi = (int)floorf(x) & 255;
        int yi = (int)floorf(y) & 255;
        float xf = x - floorf(x);
        float yf = y - floorf(y);
        float u  = fade_d(xf);
        float v  = fade_d(yf);

        // all four lookups use shared memory, no constant memory traffic in the hot loop
        int aa = perm_s[perm_s[xi]     + yi];
        int ab = perm_s[perm_s[xi]     + yi + 1];
        int ba = perm_s[perm_s[xi + 1] + yi];
        int bb = perm_s[perm_s[xi + 1] + yi + 1];

        float x1 = lerp_d(grad_d(aa, xf,       yf      ), grad_d(ba, xf-1.0f, yf      ), u);
        float x2 = lerp_d(grad_d(ab, xf,       yf-1.0f ), grad_d(bb, xf-1.0f, yf-1.0f ), u);

        height    += amplitude * lerp_d(x1, x2, v);
        max_val   += amplitude;
        amplitude *= PERSISTENCE;
        frequency *= LACUNARITY;
    }

    heightmap[row * res + col] = (height / max_val + 1.0f) / 2.0f;
}

// GPU wrapper for kernel 2 — same structure as kernel 1 for direct comparison
void terrain_tiled_d(float *out_h, int res) {
    float *heightmap_d;
    int size = res * res * sizeof(float);

    // cudaMalloc
    double t0 = myCPUTimer();
    CHECK(cudaMalloc((void**)&heightmap_d, size));
    CHECK(cudaMemset(heightmap_d, 0, size));
    double t_malloc = myCPUTimer() - t0;

    // copy permutation table to constant memory
    t0 = myCPUTimer();
    CHECK(cudaMemcpyToSymbol(PERM_d, PERM_h, 512 * sizeof(int)));
    CHECK(cudaDeviceSynchronize());
    double t_h2d = myCPUTimer() - t0;

    // launch kernel
    dim3 blockDim(TILE_SIZE, TILE_SIZE);
    dim3 gridDim((res + TILE_SIZE - 1) / TILE_SIZE,
                 (res + TILE_SIZE - 1) / TILE_SIZE);

    cudaEvent_t ev_start, ev_stop;
    CHECK(cudaEventCreate(&ev_start));
    CHECK(cudaEventCreate(&ev_stop));
    CHECK(cudaEventRecord(ev_start));
    terrain_tiled_Kernel<<<gridDim, blockDim>>>(heightmap_d, res);
    CHECK(cudaGetLastError());
    CHECK(cudaEventRecord(ev_stop));
    CHECK(cudaEventSynchronize(ev_stop));
    float kernel_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&kernel_ms, ev_start, ev_stop));
    double t_kernel = kernel_ms / 1000.0;

    // copy result back to host
    t0 = myCPUTimer();
    CHECK(cudaMemcpy(out_h, heightmap_d, size, cudaMemcpyDeviceToHost));
    CHECK(cudaDeviceSynchronize());
    double t_d2h = myCPUTimer() - t0;

    char klabel[128];
    snprintf(klabel, sizeof(klabel), "terrain_tiled_Kernel<<<(%d,%d,1),(%d,%d,1)>>>:",
             gridDim.x, gridDim.y, blockDim.x, blockDim.y);
    printf("\t %-60s %f s\n", "cudaMalloc:",  t_malloc);
    printf("\t %-60s %f s\n", "cudaMemcpy (H2D, permutation table):", t_h2d);
    printf("\t %-60s %f s\n", klabel, t_kernel);
    printf("\t %-60s %f s\n", "cudaMemcpy (D2H, heightmap):", t_d2h);

    CHECK(cudaEventDestroy(ev_start));
    CHECK(cudaEventDestroy(ev_stop));
    CHECK(cudaFree(heightmap_d));
}

// block size experiment: compares kernel time for different block sizes
// for both GPU kernels to measure how block dimensions affect execution time
void block_size_experiment(int res) {
    float *heightmap_d;
    int size = res * res * sizeof(float);
    int blocks[] = {8, 16, 32};
    int nblocks = sizeof(blocks) / sizeof(blocks[0]);

    CHECK(cudaMalloc((void**)&heightmap_d, size));
    CHECK(cudaMemcpyToSymbol(PERM_d, PERM_h, 512 * sizeof(int)));
    CHECK(cudaDeviceSynchronize());

    printf("\n[Block size experiment: GPU basic vs tiled kernel]\n");
    printf("\t %-12s %-18s %-18s %-18s\n",
           "block", "grid", "basic time (s)", "tiled time (s)");

    for (int i = 0; i < nblocks; i++) {
        int b = blocks[i];

        dim3 blockDim(b, b);
        dim3 gridDim((res + b - 1) / b,
                     (res + b - 1) / b);

        float basic_ms = 0.0f;
        float tiled_ms = 0.0f;

        cudaEvent_t ev_start, ev_stop;
        CHECK(cudaEventCreate(&ev_start));
        CHECK(cudaEventCreate(&ev_stop));

        // GPU 1: basic kernel 
        CHECK(cudaMemset(heightmap_d, 0, size));
        CHECK(cudaEventRecord(ev_start));
        terrain_Kernel<<<gridDim, blockDim>>>(heightmap_d, res);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(ev_stop));
        CHECK(cudaEventSynchronize(ev_stop));
        CHECK(cudaEventElapsedTime(&basic_ms, ev_start, ev_stop));

        // GPU 2: tiled/shared-memory kernel
        CHECK(cudaMemset(heightmap_d, 0, size));
        CHECK(cudaEventRecord(ev_start));
        terrain_tiled_Kernel<<<gridDim, blockDim>>>(heightmap_d, res);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(ev_stop));
        CHECK(cudaEventSynchronize(ev_stop));
        CHECK(cudaEventElapsedTime(&tiled_ms, ev_start, ev_stop));

        printf("\t %-12dx%-7d (%4d,%4d)        %-18f %-18f\n",
               b, b, gridDim.x, gridDim.y,
               basic_ms / 1000.0f,
               tiled_ms / 1000.0f);

        CHECK(cudaEventDestroy(ev_start));
        CHECK(cudaEventDestroy(ev_stop));
    }

    CHECK(cudaFree(heightmap_d));
}

// ─────────────────────────────────────────────────────────────────────────────
// MAIN
// ─────────────────────────────────────────────────────────────────────────────
int main(int argc, char **argv) {
    // warmup: avoid first-call CUDA initialization overhead skewing timings
    cudaDeviceSynchronize();
    unsigned char *warmup_d;
    CHECK(cudaMalloc((void**)&warmup_d, sizeof(unsigned char)));
    CHECK(cudaFree(warmup_d));

    // parse resolution from command line
    if (argc < 2) {
        printf("Usage: ./terrain <resolution>\n");
        printf("  e.g. ./terrain 1025  (use 2^n+1 resolutions: 513, 1025, 2049, 4097)\n");
        return -1;
    }
    int res = atoi(argv[1]);
    if (res <= 0) { printf("Error: invalid resolution %d\n", res); return -1; }

    printf("Terrain resolution: %d x %d (%d cells)\n\n", res, res, res * res);

    int size = res * res * sizeof(float);

    // allocate three host buffers: one for each implementation's output
    float *out_cpu    = (float*)malloc(size);
    float *out_gpu    = (float*)malloc(size);
    float *out_tiled  = (float*)malloc(size);
    if (!out_cpu || !out_gpu || !out_tiled) {
        printf("Error: host malloc failed\n");
        free(out_cpu);
        free(out_gpu);
        free(out_tiled);
        return -1;
    }

    double startTime, endTime;

    // CPU terrain generation baseline and time it with timer
    startTime = myCPUTimer();
    terrain_h(out_cpu, res);
    endTime = myCPUTimer();
    printf("%-55s %f s\n", "terrain on CPU:", endTime - startTime);

    // GPU kernel 1: constant memory with time
    printf("\n[Kernel 1: GPU basic (constant memory)]\n");
    startTime = myCPUTimer();
    terrain_d(out_gpu, res);
    endTime = myCPUTimer();
    printf("%-55s %f s\n", "terrain on GPU (kernel 1 total):", endTime - startTime);

    // GPU kernel 2: tiled shared memory 
    printf("\n[Kernel 2: GPU tiled (shared memory + constant memory)]\n");
    startTime = myCPUTimer();
    terrain_tiled_d(out_tiled, res);
    endTime = myCPUTimer();
    printf("%-55s %f s\n", "terrain_tiled on GPU (kernel 2 total):", endTime - startTime);
    
    // run block size experiment to find optimal thread block configuration
    block_size_experiment(res);

    // save heightmaps
    printf("\n");
    char fname[64];
    snprintf(fname, sizeof(fname), "terrain_cpu_%d.raw", res);
    save_raw(out_cpu, res, fname);
    snprintf(fname, sizeof(fname), "terrain_gpu_%d.raw", res);
    save_raw(out_gpu, res, fname);
    snprintf(fname, sizeof(fname), "terrain_tiled_%d.raw", res);
    save_raw(out_tiled, res, fname);

    // verify correctness by checking if both gpu outputs match the cpu reference within floating point tolerance
    printf("\nVerifying results (terrain_d vs CPU)...\t\t");
    verify(out_cpu, out_gpu, res);
    printf("Verifying results (terrain_tiled_d vs CPU)...\t");
    verify(out_cpu, out_tiled, res);

    free(out_cpu);
    free(out_gpu);
    free(out_tiled);
    return 0;
}
