#ifdef HOST_TEST
#include <stdio.h>
#else
#include <klib.h>
#endif

#define N 16
#define REPEAT 3

#ifndef MATMUL_VARIANT
#define MATMUL_VARIANT 0
#endif

#if MATMUL_VARIANT < 0 || MATMUL_VARIANT > 128
#error "MATMUL_VARIANT must be in [0, 128]"
#endif

#define XSAI_STRINGIFY_INNER(value) #value
#define XSAI_STRINGIFY(value) XSAI_STRINGIFY_INNER(value)

static int matrix_a[N][N];
static int matrix_b[N][N];
static int matrix_c[N][N];

#if (MATMUL_VARIANT >= 33 && MATMUL_VARIANT <= 36) || \
    (MATMUL_VARIANT >= 57 && MATMUL_VARIANT <= 58) || \
    (MATMUL_VARIANT >= 61 && MATMUL_VARIANT <= 62) || \
    (MATMUL_VARIANT >= 109 && MATMUL_VARIANT <= 118)
static int matrix_bt[N][N];
#endif

#if MATMUL_VARIANT == 49
static int matrix_partial[N][N];
#endif

static void initialize_data(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      matrix_a[i][j] = (i * 7 + j * 3 + 1) % 17 - 8;
      matrix_b[i][j] = (i * 5 + j * 11 + 2) % 19 - 9;
      matrix_c[i][j] = 0;
    }
  }
}

__attribute__((always_inline, unused))
static inline void zero_output(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      matrix_c[i][j] = 0;
    }
  }
}

#if MATMUL_VARIANT == 0

#define VARIANT_NAME "ijk"

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int sum = 0;
      for (int k = 0; k < N; k++) {
        sum += matrix_a[i][k] * matrix_b[k][j];
      }
      matrix_c[i][j] = sum;
    }
  }
}

#elif MATMUL_VARIANT == 1

#define VARIANT_NAME "ikj"

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int i = 0; i < N; i++) {
    for (int k = 0; k < N; k++) {
      int a = matrix_a[i][k];
      for (int j = 0; j < N; j++) {
        matrix_c[i][j] += a * matrix_b[k][j];
      }
    }
  }
}

#elif MATMUL_VARIANT == 2

#define VARIANT_NAME "jik"

__attribute__((noinline))
static void matmul_selected(void) {
  for (int j = 0; j < N; j++) {
    for (int i = 0; i < N; i++) {
      int sum = 0;
      for (int k = 0; k < N; k++) {
        sum += matrix_a[i][k] * matrix_b[k][j];
      }
      matrix_c[i][j] = sum;
    }
  }
}

#elif MATMUL_VARIANT == 3

#define VARIANT_NAME "jki"

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int j = 0; j < N; j++) {
    for (int k = 0; k < N; k++) {
      int b = matrix_b[k][j];
      for (int i = 0; i < N; i++) {
        matrix_c[i][j] += matrix_a[i][k] * b;
      }
    }
  }
}

#elif MATMUL_VARIANT == 4

#define VARIANT_NAME "kij"

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int k = 0; k < N; k++) {
    for (int i = 0; i < N; i++) {
      int a = matrix_a[i][k];
      for (int j = 0; j < N; j++) {
        matrix_c[i][j] += a * matrix_b[k][j];
      }
    }
  }
}

#elif MATMUL_VARIANT == 5

#define VARIANT_NAME "kji"

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int k = 0; k < N; k++) {
    for (int j = 0; j < N; j++) {
      int b = matrix_b[k][j];
      for (int i = 0; i < N; i++) {
        matrix_c[i][j] += matrix_a[i][k] * b;
      }
    }
  }
}

#elif (MATMUL_VARIANT >= 6 && MATMUL_VARIANT <= 8) || MATMUL_VARIANT == 10

#if MATMUL_VARIANT == 6
#define BLOCK_SIZE 2
#define VARIANT_NAME "blocked2"
#elif MATMUL_VARIANT == 7
#define BLOCK_SIZE 4
#define VARIANT_NAME "blocked4"
#elif MATMUL_VARIANT == 8
#define BLOCK_SIZE 8
#define VARIANT_NAME "blocked8"
#else
#define BLOCK_SIZE 16
#define VARIANT_NAME "blocked16"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
    for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
      for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
        for (int i = ii; i < ii + BLOCK_SIZE; i++) {
          for (int j = jj; j < jj + BLOCK_SIZE; j++) {
            int sum = matrix_c[i][j];
            for (int k = kk; k < kk + BLOCK_SIZE; k++) {
              sum += matrix_a[i][k] * matrix_b[k][j];
            }
            matrix_c[i][j] = sum;
          }
        }
      }
    }
  }
}

#elif MATMUL_VARIANT == 9

#define VARIANT_NAME "unrolled4"

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int sum = 0;
      for (int k = 0; k < N; k += 4) {
        sum += matrix_a[i][k] * matrix_b[k][j];
        sum += matrix_a[i][k + 1] * matrix_b[k + 1][j];
        sum += matrix_a[i][k + 2] * matrix_b[k + 2][j];
        sum += matrix_a[i][k + 3] * matrix_b[k + 3][j];
      }
      matrix_c[i][j] = sum;
    }
  }
}

#elif MATMUL_VARIANT >= 11 && MATMUL_VARIANT <= 14

#if MATMUL_VARIANT == 11
#define BLOCK_SIZE 2
#define VARIANT_NAME "blocked_ikj2"
#elif MATMUL_VARIANT == 12
#define BLOCK_SIZE 4
#define VARIANT_NAME "blocked_ikj4"
#elif MATMUL_VARIANT == 13
#define BLOCK_SIZE 8
#define VARIANT_NAME "blocked_ikj8"
#else
#define BLOCK_SIZE 16
#define VARIANT_NAME "blocked_ikj16"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
    for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
      for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
        for (int i = ii; i < ii + BLOCK_SIZE; i++) {
          for (int k = kk; k < kk + BLOCK_SIZE; k++) {
            int a = matrix_a[i][k];
            for (int j = jj; j < jj + BLOCK_SIZE; j++) {
              matrix_c[i][j] += a * matrix_b[k][j];
            }
          }
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 15 && MATMUL_VARIANT <= 18

#if MATMUL_VARIANT == 15
#define BLOCK_SIZE 2
#define VARIANT_NAME "blocked_kij2"
#elif MATMUL_VARIANT == 16
#define BLOCK_SIZE 4
#define VARIANT_NAME "blocked_kij4"
#elif MATMUL_VARIANT == 17
#define BLOCK_SIZE 8
#define VARIANT_NAME "blocked_kij8"
#else
#define BLOCK_SIZE 16
#define VARIANT_NAME "blocked_kij16"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int kk = 0; kk < N; kk += BLOCK_SIZE) {
    for (int ii = 0; ii < N; ii += BLOCK_SIZE) {
      for (int jj = 0; jj < N; jj += BLOCK_SIZE) {
        for (int k = kk; k < kk + BLOCK_SIZE; k++) {
          for (int i = ii; i < ii + BLOCK_SIZE; i++) {
            int a = matrix_a[i][k];
            for (int j = jj; j < jj + BLOCK_SIZE; j++) {
              matrix_c[i][j] += a * matrix_b[k][j];
            }
          }
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 19 && MATMUL_VARIANT <= 22

#if MATMUL_VARIANT == 19
#define UNROLL_K 2
#define VARIANT_NAME "unroll_k2"
#elif MATMUL_VARIANT == 20
#define UNROLL_K 4
#define VARIANT_NAME "unroll_k4_acc"
#elif MATMUL_VARIANT == 21
#define UNROLL_K 8
#define VARIANT_NAME "unroll_k8"
#else
#define UNROLL_K 16
#define VARIANT_NAME "unroll_k16"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int partial[UNROLL_K];
      for (int u = 0; u < UNROLL_K; u++) {
        partial[u] = 0;
      }
      for (int k = 0; k < N; k += UNROLL_K) {
        for (int u = 0; u < UNROLL_K; u++) {
          partial[u] += matrix_a[i][k + u] * matrix_b[k + u][j];
        }
      }
      int sum = 0;
      for (int u = 0; u < UNROLL_K; u++) {
        sum += partial[u];
      }
      matrix_c[i][j] = sum;
    }
  }
}

#elif MATMUL_VARIANT >= 23 && MATMUL_VARIANT <= 26

#if MATMUL_VARIANT == 23
#define UNROLL_J 2
#define VARIANT_NAME "unroll_j2"
#elif MATMUL_VARIANT == 24
#define UNROLL_J 4
#define VARIANT_NAME "unroll_j4"
#elif MATMUL_VARIANT == 25
#define UNROLL_J 8
#define VARIANT_NAME "unroll_j8"
#else
#define UNROLL_J 16
#define VARIANT_NAME "unroll_j16"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int i = 0; i < N; i++) {
    for (int k = 0; k < N; k++) {
      int a = matrix_a[i][k];
      for (int j = 0; j < N; j += UNROLL_J) {
        for (int u = 0; u < UNROLL_J; u++) {
          matrix_c[i][j + u] += a * matrix_b[k][j + u];
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 27 && MATMUL_VARIANT <= 32

#if MATMUL_VARIANT == 27
#define TILE_M 1
#define TILE_N 2
#define VARIANT_NAME "tile_1x2"
#elif MATMUL_VARIANT == 28
#define TILE_M 1
#define TILE_N 4
#define VARIANT_NAME "tile_1x4"
#elif MATMUL_VARIANT == 29
#define TILE_M 2
#define TILE_N 2
#define VARIANT_NAME "tile_2x2"
#elif MATMUL_VARIANT == 30
#define TILE_M 2
#define TILE_N 4
#define VARIANT_NAME "tile_2x4"
#elif MATMUL_VARIANT == 31
#define TILE_M 4
#define TILE_N 2
#define VARIANT_NAME "tile_4x2"
#else
#define TILE_M 4
#define TILE_N 4
#define VARIANT_NAME "tile_4x4"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  for (int ii = 0; ii < N; ii += TILE_M) {
    for (int jj = 0; jj < N; jj += TILE_N) {
      int accum[TILE_M][TILE_N];
      for (int i = 0; i < TILE_M; i++) {
        for (int j = 0; j < TILE_N; j++) {
          accum[i][j] = 0;
        }
      }
      for (int k = 0; k < N; k++) {
        for (int i = 0; i < TILE_M; i++) {
          int a = matrix_a[ii + i][k];
          for (int j = 0; j < TILE_N; j++) {
            accum[i][j] += a * matrix_b[k][jj + j];
          }
        }
      }
      for (int i = 0; i < TILE_M; i++) {
        for (int j = 0; j < TILE_N; j++) {
          matrix_c[ii + i][jj + j] = accum[i][j];
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 33 && MATMUL_VARIANT <= 36

#if MATMUL_VARIANT == 33
#define TRANSPOSE_UNROLL 1
#define VARIANT_NAME "transposed_b"
#elif MATMUL_VARIANT == 34
#define TRANSPOSE_UNROLL 2
#define VARIANT_NAME "transposed_b_u2"
#elif MATMUL_VARIANT == 35
#define TRANSPOSE_UNROLL 4
#define VARIANT_NAME "transposed_b_u4"
#else
#define TRANSPOSE_UNROLL 8
#define VARIANT_NAME "transposed_b_u8"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  for (int k = 0; k < N; k++) {
    for (int j = 0; j < N; j++) {
      matrix_bt[j][k] = matrix_b[k][j];
    }
  }
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int partial[TRANSPOSE_UNROLL];
      for (int u = 0; u < TRANSPOSE_UNROLL; u++) {
        partial[u] = 0;
      }
      for (int k = 0; k < N; k += TRANSPOSE_UNROLL) {
        for (int u = 0; u < TRANSPOSE_UNROLL; u++) {
          partial[u] += matrix_a[i][k + u] * matrix_bt[j][k + u];
        }
      }
      int sum = 0;
      for (int u = 0; u < TRANSPOSE_UNROLL; u++) {
        sum += partial[u];
      }
      matrix_c[i][j] = sum;
    }
  }
}

#elif MATMUL_VARIANT == 37

#define VARIANT_NAME "dot_helper"

__attribute__((noinline))
static int dot_product(int row, int column) {
  int sum = 0;
  for (int k = 0; k < N; k++) {
    sum += matrix_a[row][k] * matrix_b[k][column];
  }
  return sum;
}

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      matrix_c[i][j] = dot_product(i, j);
    }
  }
}

#elif MATMUL_VARIANT == 38

#define VARIANT_NAME "split_k8"

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int sum = 0;
      for (int k = 0; k < 8; k++) {
        sum += matrix_a[i][k] * matrix_b[k][j];
      }
      matrix_c[i][j] = sum;
    }
  }
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int sum = matrix_c[i][j];
      for (int k = 8; k < N; k++) {
        sum += matrix_a[i][k] * matrix_b[k][j];
      }
      matrix_c[i][j] = sum;
    }
  }
}

#elif MATMUL_VARIANT == 39

#define VARIANT_NAME "column_buffer"

__attribute__((noinline))
static void matmul_selected(void) {
  for (int j = 0; j < N; j++) {
    int column[N];
    for (int k = 0; k < N; k++) {
      column[k] = matrix_b[k][j];
    }
    for (int i = 0; i < N; i++) {
      int sum = 0;
      for (int k = 0; k < N; k++) {
        sum += matrix_a[i][k] * column[k];
      }
      matrix_c[i][j] = sum;
    }
  }
}

#elif MATMUL_VARIANT >= 40 && MATMUL_VARIANT <= 42

#if MATMUL_VARIANT == 40
#define SINGLE_UNROLL_K 2
#define VARIANT_NAME "unroll_k_single2"
#elif MATMUL_VARIANT == 41
#define SINGLE_UNROLL_K 8
#define VARIANT_NAME "unroll_k_single8"
#else
#define SINGLE_UNROLL_K 16
#define VARIANT_NAME "unroll_k_single16"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int sum = 0;
#ifndef HOST_TEST
#pragma clang loop unroll(disable)
#endif
      for (int kk = 0; kk < N; kk += SINGLE_UNROLL_K) {
        for (int u = 0; u < SINGLE_UNROLL_K; u++) {
          sum += matrix_a[i][kk + u] * matrix_b[kk + u][j];
        }
      }
      matrix_c[i][j] = sum;
    }
  }
}

#elif MATMUL_VARIANT == 43

#define VARIANT_NAME "unroll_j4_explicit"

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int i = 0; i < N; i++) {
    for (int k = 0; k < N; k++) {
      int a = matrix_a[i][k];
      for (int j = 0; j < N; j += 4) {
        matrix_c[i][j] += a * matrix_b[k][j];
        matrix_c[i][j + 1] += a * matrix_b[k][j + 1];
        matrix_c[i][j + 2] += a * matrix_b[k][j + 2];
        matrix_c[i][j + 3] += a * matrix_b[k][j + 3];
      }
    }
  }
}

#elif MATMUL_VARIANT == 44

#define VARIANT_NAME "row_helper"

__attribute__((noinline))
static void matmul_row_helper(int row) {
  for (int j = 0; j < N; j++) {
    int sum = 0;
    for (int k = 0; k < N; k++) {
      sum += matrix_a[row][k] * matrix_b[k][j];
    }
    matrix_c[row][j] = sum;
  }
}

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    matmul_row_helper(i);
  }
}

#elif MATMUL_VARIANT == 45

#define VARIANT_NAME "tile2_helper"

__attribute__((noinline))
static void matmul_tile2_helper(int row, int column) {
  int c00 = 0;
  int c01 = 0;
  int c10 = 0;
  int c11 = 0;
  for (int k = 0; k < N; k++) {
    int a0 = matrix_a[row][k];
    int a1 = matrix_a[row + 1][k];
    c00 += a0 * matrix_b[k][column];
    c01 += a0 * matrix_b[k][column + 1];
    c10 += a1 * matrix_b[k][column];
    c11 += a1 * matrix_b[k][column + 1];
  }
  matrix_c[row][column] = c00;
  matrix_c[row][column + 1] = c01;
  matrix_c[row + 1][column] = c10;
  matrix_c[row + 1][column + 1] = c11;
}

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i += 2) {
    for (int j = 0; j < N; j += 2) {
      matmul_tile2_helper(i, j);
    }
  }
}

#elif MATMUL_VARIANT == 46

#define VARIANT_NAME "tile4_helper"

__attribute__((noinline))
static void matmul_tile4_helper(int row, int column) {
  int accum[4][4] = {0};
  for (int k = 0; k < N; k++) {
    for (int i = 0; i < 4; i++) {
      int a = matrix_a[row + i][k];
      for (int j = 0; j < 4; j++) {
        accum[i][j] += a * matrix_b[k][column + j];
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      matrix_c[row + i][column + j] = accum[i][j];
    }
  }
}

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i += 4) {
    for (int j = 0; j < N; j += 4) {
      matmul_tile4_helper(i, j);
    }
  }
}

#elif MATMUL_VARIANT >= 47 && MATMUL_VARIANT <= 48

#if MATMUL_VARIANT == 47
#define SPLIT_PARTS 4
#define VARIANT_NAME "split_k4parts"
#else
#define SPLIT_PARTS 8
#define VARIANT_NAME "split_k8parts"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int part = 0; part < SPLIT_PARTS; part++) {
    int begin = part * (N / SPLIT_PARTS);
    int end = begin + (N / SPLIT_PARTS);
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < N; j++) {
        int sum = matrix_c[i][j];
        for (int k = begin; k < end; k++) {
          sum += matrix_a[i][k] * matrix_b[k][j];
        }
        matrix_c[i][j] = sum;
      }
    }
  }
}

#elif MATMUL_VARIANT == 49

#define VARIANT_NAME "split_k_partial"

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int low = 0;
      int high = 0;
      for (int k = 0; k < N / 2; k++) {
        low += matrix_a[i][k] * matrix_b[k][j];
      }
      for (int k = N / 2; k < N; k++) {
        high += matrix_a[i][k] * matrix_b[k][j];
      }
      matrix_partial[i][j] = low;
      matrix_c[i][j] = high;
    }
  }
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      matrix_c[i][j] += matrix_partial[i][j];
    }
  }
}

#elif MATMUL_VARIANT >= 50 && MATMUL_VARIANT <= 52

#if MATMUL_VARIANT == 50
#define PANEL_N 2
#define VARIANT_NAME "panel_pack2"
#elif MATMUL_VARIANT == 51
#define PANEL_N 4
#define VARIANT_NAME "panel_pack4"
#else
#define PANEL_N 8
#define VARIANT_NAME "panel_pack8"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  for (int jj = 0; jj < N; jj += PANEL_N) {
    int panel[PANEL_N][N];
    for (int j = 0; j < PANEL_N; j++) {
      for (int k = 0; k < N; k++) {
        panel[j][k] = matrix_b[k][jj + j];
      }
    }
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < PANEL_N; j++) {
        int sum = 0;
        for (int k = 0; k < N; k++) {
          sum += matrix_a[i][k] * panel[j][k];
        }
        matrix_c[i][jj + j] = sum;
      }
    }
  }
}

#elif MATMUL_VARIANT >= 53 && MATMUL_VARIANT <= 56

#if MATMUL_VARIANT == 53
#define COMBO_BLOCK 4
#define COMBO_UNROLL_J 2
#define VARIANT_NAME "blocked_ikj4_uj2"
#elif MATMUL_VARIANT == 54
#define COMBO_BLOCK 4
#define COMBO_UNROLL_J 4
#define VARIANT_NAME "blocked_ikj4_uj4"
#elif MATMUL_VARIANT == 55
#define COMBO_BLOCK 8
#define COMBO_UNROLL_J 2
#define VARIANT_NAME "blocked_ikj8_uj2"
#else
#define COMBO_BLOCK 8
#define COMBO_UNROLL_J 4
#define VARIANT_NAME "blocked_ikj8_uj4"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int ii = 0; ii < N; ii += COMBO_BLOCK) {
    for (int kk = 0; kk < N; kk += COMBO_BLOCK) {
      for (int jj = 0; jj < N; jj += COMBO_BLOCK) {
        for (int i = ii; i < ii + COMBO_BLOCK; i++) {
          for (int k = kk; k < kk + COMBO_BLOCK; k++) {
            int a = matrix_a[i][k];
#ifndef HOST_TEST
#pragma clang loop unroll(disable)
#endif
            for (int j = jj; j < jj + COMBO_BLOCK; j += COMBO_UNROLL_J) {
              for (int u = 0; u < COMBO_UNROLL_J; u++) {
                matrix_c[i][j + u] += a * matrix_b[k][j + u];
              }
            }
          }
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 57 && MATMUL_VARIANT <= 58

#if MATMUL_VARIANT == 57
#define LAYOUT_TILE_M 1
#define LAYOUT_TILE_N 4
#define VARIANT_NAME "transpose_tile1x4"
#else
#define LAYOUT_TILE_M 2
#define LAYOUT_TILE_N 4
#define VARIANT_NAME "transpose_tile2x4"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  for (int k = 0; k < N; k++) {
    for (int j = 0; j < N; j++) {
      matrix_bt[j][k] = matrix_b[k][j];
    }
  }
  for (int ii = 0; ii < N; ii += LAYOUT_TILE_M) {
    for (int jj = 0; jj < N; jj += LAYOUT_TILE_N) {
      int accum[LAYOUT_TILE_M][LAYOUT_TILE_N] = {0};
      for (int k = 0; k < N; k++) {
        for (int i = 0; i < LAYOUT_TILE_M; i++) {
          int a = matrix_a[ii + i][k];
          for (int j = 0; j < LAYOUT_TILE_N; j++) {
            accum[i][j] += a * matrix_bt[jj + j][k];
          }
        }
      }
      for (int i = 0; i < LAYOUT_TILE_M; i++) {
        for (int j = 0; j < LAYOUT_TILE_N; j++) {
          matrix_c[ii + i][jj + j] = accum[i][j];
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 59 && MATMUL_VARIANT <= 60

#if MATMUL_VARIANT == 59
#define PACK_TILE_M 1
#define PACK_TILE_N 4
#define VARIANT_NAME "panel_tile1x4"
#else
#define PACK_TILE_M 2
#define PACK_TILE_N 4
#define VARIANT_NAME "panel_tile2x4"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
  for (int jj = 0; jj < N; jj += PACK_TILE_N) {
    int panel[PACK_TILE_N][N];
    for (int j = 0; j < PACK_TILE_N; j++) {
      for (int k = 0; k < N; k++) {
        panel[j][k] = matrix_b[k][jj + j];
      }
    }
    for (int ii = 0; ii < N; ii += PACK_TILE_M) {
      int accum[PACK_TILE_M][PACK_TILE_N] = {0};
      for (int k = 0; k < N; k++) {
        for (int i = 0; i < PACK_TILE_M; i++) {
          int a = matrix_a[ii + i][k];
          for (int j = 0; j < PACK_TILE_N; j++) {
            accum[i][j] += a * panel[j][k];
          }
        }
      }
      for (int i = 0; i < PACK_TILE_M; i++) {
        for (int j = 0; j < PACK_TILE_N; j++) {
          matrix_c[ii + i][jj + j] = accum[i][j];
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 61 && MATMUL_VARIANT <= 64

#if MATMUL_VARIANT == 61
#define LAYOUT_BLOCK 4
#define VARIANT_NAME "transpose_block4"
#elif MATMUL_VARIANT == 62
#define LAYOUT_BLOCK 8
#define VARIANT_NAME "transpose_block8"
#elif MATMUL_VARIANT == 63
#define LAYOUT_BLOCK 4
#define VARIANT_NAME "panel_block4"
#else
#define LAYOUT_BLOCK 8
#define VARIANT_NAME "panel_block8"
#endif

__attribute__((noinline))
static void matmul_selected(void) {
#if MATMUL_VARIANT <= 62
  for (int k = 0; k < N; k++) {
    for (int j = 0; j < N; j++) {
      matrix_bt[j][k] = matrix_b[k][j];
    }
  }
  zero_output();
  for (int ii = 0; ii < N; ii += LAYOUT_BLOCK) {
    for (int jj = 0; jj < N; jj += LAYOUT_BLOCK) {
      for (int kk = 0; kk < N; kk += LAYOUT_BLOCK) {
        for (int i = ii; i < ii + LAYOUT_BLOCK; i++) {
          for (int j = jj; j < jj + LAYOUT_BLOCK; j++) {
            int sum = matrix_c[i][j];
            for (int k = kk; k < kk + LAYOUT_BLOCK; k++) {
              sum += matrix_a[i][k] * matrix_bt[j][k];
            }
            matrix_c[i][j] = sum;
          }
        }
      }
    }
  }
#else
  for (int jj = 0; jj < N; jj += LAYOUT_BLOCK) {
    int panel[LAYOUT_BLOCK][N];
    for (int j = 0; j < LAYOUT_BLOCK; j++) {
      for (int k = 0; k < N; k++) {
        panel[j][k] = matrix_b[k][jj + j];
      }
    }
    for (int ii = 0; ii < N; ii += LAYOUT_BLOCK) {
      for (int i = ii; i < ii + LAYOUT_BLOCK; i++) {
        for (int j = 0; j < LAYOUT_BLOCK; j++) {
          int sum = 0;
          for (int kk = 0; kk < N; kk += LAYOUT_BLOCK) {
            for (int k = kk; k < kk + LAYOUT_BLOCK; k++) {
              sum += matrix_a[i][k] * panel[j][k];
            }
          }
          matrix_c[i][jj + j] = sum;
        }
      }
    }
  }
#endif
}

#elif MATMUL_VARIANT >= 65 && MATMUL_VARIANT <= 68

#if MATMUL_VARIANT == 65
#define BLOCK_TILE_K 4
#define BLOCK_TILE_M 1
#define VARIANT_NAME "blocked_ikj4_tile1x4"
#elif MATMUL_VARIANT == 66
#define BLOCK_TILE_K 8
#define BLOCK_TILE_M 1
#define VARIANT_NAME "blocked_ikj8_tile1x4"
#elif MATMUL_VARIANT == 67
#define BLOCK_TILE_K 4
#define BLOCK_TILE_M 2
#define VARIANT_NAME "blocked_ikj4_tile2x4"
#else
#define BLOCK_TILE_K 8
#define BLOCK_TILE_M 2
#define VARIANT_NAME "blocked_ikj8_tile2x4"
#endif

#define BLOCK_TILE_N 4

__attribute__((noinline))
static void matmul_selected(void) {
  for (int ii = 0; ii < N; ii += BLOCK_TILE_M) {
    for (int jj = 0; jj < N; jj += BLOCK_TILE_N) {
      int accum[BLOCK_TILE_M][BLOCK_TILE_N] = {0};
#ifndef HOST_TEST
#pragma clang loop unroll(disable)
#endif
      for (int kk = 0; kk < N; kk += BLOCK_TILE_K) {
        for (int k = kk; k < kk + BLOCK_TILE_K; k++) {
          for (int i = 0; i < BLOCK_TILE_M; i++) {
            int a = matrix_a[ii + i][k];
            for (int j = 0; j < BLOCK_TILE_N; j++) {
              accum[i][j] += a * matrix_b[k][jj + j];
            }
          }
        }
      }
      for (int i = 0; i < BLOCK_TILE_M; i++) {
        for (int j = 0; j < BLOCK_TILE_N; j++) {
          matrix_c[ii + i][jj + j] = accum[i][j];
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 69 && MATMUL_VARIANT <= 78

#define STRIP_I (MATMUL_VARIANT - 67)
#define VARIANT_NAME "stripmine_i_" XSAI_STRINGIFY(MATMUL_VARIANT)

__attribute__((noinline))
static void matmul_selected(void) {
  for (int ii = 0; ii < N; ii += STRIP_I) {
    int accum[STRIP_I][N];
    for (int i = 0; i < STRIP_I; i++) {
      for (int j = 0; j < N; j++) {
        accum[i][j] = 0;
      }
    }
    for (int k = 0; k < N; k++) {
      for (int i = 0; i < STRIP_I && ii + i < N; i++) {
        int a = matrix_a[ii + i][k];
        for (int j = 0; j < N; j++) {
          accum[i][j] += a * matrix_b[k][j];
        }
      }
    }
    for (int i = 0; i < STRIP_I && ii + i < N; i++) {
      for (int j = 0; j < N; j++) {
        matrix_c[ii + i][j] = accum[i][j];
      }
    }
  }
}

#elif MATMUL_VARIANT >= 79 && MATMUL_VARIANT <= 88

#define STRIP_J (MATMUL_VARIANT - 77)
#define VARIANT_NAME "stripmine_j_" XSAI_STRINGIFY(MATMUL_VARIANT)

__attribute__((noinline))
static void matmul_selected(void) {
  for (int jj = 0; jj < N; jj += STRIP_J) {
    int accum[N][STRIP_J];
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < STRIP_J; j++) {
        accum[i][j] = 0;
      }
    }
    for (int k = 0; k < N; k++) {
      for (int i = 0; i < N; i++) {
        int a = matrix_a[i][k];
        for (int j = 0; j < STRIP_J && jj + j < N; j++) {
          accum[i][j] += a * matrix_b[k][jj + j];
        }
      }
    }
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < STRIP_J && jj + j < N; j++) {
        matrix_c[i][jj + j] = accum[i][j];
      }
    }
  }
}

#elif MATMUL_VARIANT >= 89 && MATMUL_VARIANT <= 98

#define STRIP_K (MATMUL_VARIANT - 87)
#define VARIANT_NAME "stripmine_k_" XSAI_STRINGIFY(MATMUL_VARIANT)

__attribute__((noinline))
static void matmul_selected(void) {
  zero_output();
  for (int kk = 0; kk < N; kk += STRIP_K) {
    for (int i = 0; i < N; i++) {
      for (int k = kk; k < kk + STRIP_K && k < N; k++) {
        int a = matrix_a[i][k];
        for (int j = 0; j < N; j++) {
          matrix_c[i][j] += a * matrix_b[k][j];
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 99 && MATMUL_VARIANT <= 108

#define RECT_M (MATMUL_VARIANT - 97)
#define RECT_N (((MATMUL_VARIANT - 99) % 5) + 2)
#define VARIANT_NAME "rect_tile_" XSAI_STRINGIFY(MATMUL_VARIANT)

__attribute__((noinline))
static void matmul_selected(void) {
  for (int ii = 0; ii < N; ii += RECT_M) {
    for (int jj = 0; jj < N; jj += RECT_N) {
      int accum[RECT_M][RECT_N];
      for (int i = 0; i < RECT_M; i++) {
        for (int j = 0; j < RECT_N; j++) {
          accum[i][j] = 0;
        }
      }
      for (int k = 0; k < N; k++) {
        for (int i = 0; i < RECT_M && ii + i < N; i++) {
          int a = matrix_a[ii + i][k];
          for (int j = 0; j < RECT_N && jj + j < N; j++) {
            accum[i][j] += a * matrix_b[k][jj + j];
          }
        }
      }
      for (int i = 0; i < RECT_M && ii + i < N; i++) {
        for (int j = 0; j < RECT_N && jj + j < N; j++) {
          matrix_c[ii + i][jj + j] = accum[i][j];
        }
      }
    }
  }
}

#elif MATMUL_VARIANT >= 109 && MATMUL_VARIANT <= 118

#define TRANSPOSE_STRIP_N (MATMUL_VARIANT - 107)
#define VARIANT_NAME "transpose_strip_" XSAI_STRINGIFY(MATMUL_VARIANT)

__attribute__((noinline))
static void matmul_selected(void) {
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      matrix_bt[j][i] = matrix_b[i][j];
    }
  }
  for (int jj = 0; jj < N; jj += TRANSPOSE_STRIP_N) {
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < TRANSPOSE_STRIP_N && jj + j < N; j++) {
        int sum = 0;
        for (int k = 0; k < N; k++) {
          sum += matrix_a[i][k] * matrix_bt[jj + j][k];
        }
        matrix_c[i][jj + j] = sum;
      }
    }
  }
}

#elif MATMUL_VARIANT >= 119 && MATMUL_VARIANT <= 128

#define PANEL_STRIP_N (MATMUL_VARIANT - 117)
#define VARIANT_NAME "panel_strip_" XSAI_STRINGIFY(MATMUL_VARIANT)

__attribute__((noinline))
static void matmul_selected(void) {
  for (int jj = 0; jj < N; jj += PANEL_STRIP_N) {
    int panel[PANEL_STRIP_N][N];
    for (int j = 0; j < PANEL_STRIP_N && jj + j < N; j++) {
      for (int k = 0; k < N; k++) {
        panel[j][k] = matrix_b[k][jj + j];
      }
    }
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < PANEL_STRIP_N && jj + j < N; j++) {
        int sum = 0;
        for (int k = 0; k < N; k++) {
          sum += matrix_a[i][k] * panel[j][k];
        }
        matrix_c[i][jj + j] = sum;
      }
    }
  }
}

#endif

__attribute__((noinline))
static void operator_region(void) {
#ifdef HOST_TEST
  __asm__ volatile("" ::: "memory");
#else
  asm volatile("" ::: "memory");
#endif
  for (int repeat = 0; repeat < REPEAT; repeat++) {
    matmul_selected();
  }
#ifdef HOST_TEST
  __asm__ volatile("" ::: "memory");
#else
  asm volatile("fence rw, rw" ::: "memory");
#endif
}

static int verify_matmul(int *checksum) {
  int sum_all = 0;
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      int expected = 0;
      for (int k = 0; k < N; k++) {
        expected += matrix_a[i][k] * matrix_b[k][j];
      }
      if (matrix_c[i][j] != expected) {
        printf(
          "matmul mismatch at (%d, %d): got=%d expected=%d\n",
          i,
          j,
          matrix_c[i][j],
          expected
        );
        return 0;
      }
      sum_all += matrix_c[i][j];
    }
  }
  *checksum = sum_all;
  return 1;
}

static inline void enable_vector_state(void) {
#if defined(__riscv_vector)
  asm volatile(
    "li t0, 0x200\n"
    "csrs mstatus, t0\n"
    "csrwi vcsr, 0\n"
    :
    :
    : "t0", "memory"
  );
#endif
}

int main(void) {
  int checksum = 0;
  enable_vector_state();
  initialize_data();
  operator_region();

  if (!verify_matmul(&checksum)) {
    printf(
      "matmul verification failed, variant=%s, id=%d\n",
      VARIANT_NAME,
      MATMUL_VARIANT
    );
    return 1;
  }

  printf(
    "matmul verification passed, variant=%s, id=%d, N=%d, repeat=%d, checksum=%d\n",
    VARIANT_NAME,
    MATMUL_VARIANT,
    N,
    REPEAT,
    checksum
  );
  return 0;
}
