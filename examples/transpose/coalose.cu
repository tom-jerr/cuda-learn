#include <__clang_cuda_builtin_vars.h>
#include <cuda_runtime.h>

constexpr int TILE = 32;

__global__ void transpose(const float *input, float *output, int M, int N) {
  __shared__ float tile[TILE][TILE + 1];
  const int row_base = blockIdx.y * TILE + threadIdx.y;
  const int col = blockIdx.x * TILE + threadIdx.x;

  for (int j = 0; j < TILE; j += blockDim.y) {
    int row = row_base + j;
    if (row < M && col < N)
      tile[threadIdx.y + j][threadIdx.x] = input[row * N + col];
  }

  __syncthreads();
  const int newrow_base = blockIdx.x * TILE + threadIdx.y;
  const int newcol = blockIdx.y * TILE + threadIdx.x;

  for (int j = 0; j < TILE; j += blockDim.y) {
    int newrow = newrow_base + j;
    if (newrow < N && newcol < M)
      output[newrow * M + newcol] = tile[threadIdx.x][threadIdx.y + j];
  }
}

int main() {
  int M, N;
  const float *input;
  float *output;
  dim3 block(32, 8);
  dim3 grid((N + TILE - 1) / TILE,
            (M + TILE - 1) / TILE); // 每个 block 负责 32 * 32, row 循环 4 次
  transpose<<<grid, block>>>(input, output, M, N);
}

/**
 * @brief 16 * 16 version
 */

__global__ void transpose_16x16(const float *input, float *output, int M,
                                int N) {
  __shared__ float tile[16][17];
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  const int col = blockIdx.x * blockDim.x + threadIdx.x;

  if (row < M && col < N) {
    tile[threadIdx.y][threadIdx.x] = input[row * N + col];
  }
  __syncthreads();

  const int newrow = blockIdx.x * blockDim.x + threadIdx.y;
  const int newcol = blockIdx.y * blockDim.y + threadIdx.x;
  if (newrow < N && newcol < M) {
    output[newrow * M + newcol] = tile[threadIdx.x][threadIdx.y];
  }
}

int main() {
  int M, N;
  const float *input;
  float *output;
  dim3 block(16, 16);
  dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
}