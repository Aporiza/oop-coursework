#ifdef HOST_TEST
#include <stdio.h>
#else
#include <klib.h>
#endif

#define N 128
#define REPEAT 3

static float input_a[N];
static float input_b[N];
static float output[N];

static void initialize_data(void) {
  for (int i = 0; i < N; ++i) {
    input_a[i] = (float)(i % 17 - 8);
    input_b[i] = (float)(i % 13 - 6);
    output[i] = 0.0f;
  }
}

__attribute__((noinline))
static void operator_selected(void) {
  for (int i = 0; i < N; i += 4) {
    output[i] = input_a[i] + input_b[i];
    output[i + 1] = input_a[i + 1] + input_b[i + 1];
    output[i + 2] = input_a[i + 2] + input_b[i + 2];
    output[i + 3] = input_a[i + 3] + input_b[i + 3];
  }
}

__attribute__((noinline))
static void operator_region(void) {
  asm volatile("" ::: "memory");
  for (int repeat = 0; repeat < REPEAT; ++repeat) {
    operator_selected();
  }
#ifndef HOST_TEST
  asm volatile("fence rw, rw" ::: "memory");
#else
  asm volatile("" ::: "memory");
#endif
}

int main(void) {
  int checksum = 0;
  initialize_data();
  operator_region();
  for (int i = 0; i < N; ++i) {
    const float expected = input_a[i] + input_b[i];
    if (output[i] != expected) {
      printf("verification failed at index %d\n", i);
      return 1;
    }
    checksum += (int)output[i];
  }
  printf("verification passed, operator=vector_addition_custom, N=%d, repeat=%d, checksum=%d\n",
         N, REPEAT, checksum);
  return 0;
}
