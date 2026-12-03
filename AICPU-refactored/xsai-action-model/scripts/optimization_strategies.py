"""Code generation strategies for the audited matrix multiplication actions."""

from abc import ABC, abstractmethod


class OptimizationStrategy(ABC):
    @abstractmethod
    def generate_body(self, params):
        """Return only the replacement body for a validated action."""


class LoopReordering(OptimizationStrategy):
    def generate_body(self, params):
        order = params['loop_order']
        return ('  zero_output();\n'
                f'  for (int {order[0]} = 0; {order[0]} < N; {order[0]}++) {{\n'
                f'    for (int {order[1]} = 0; {order[1]} < N; {order[1]}++) {{\n'
                f'      for (int {order[2]} = 0; {order[2]} < N; {order[2]}++) {{\n'
                '        matrix_c[i][j] += matrix_a[i][k] * matrix_b[k][j];\n'
                '      }\n    }\n  }')


class LoopBlocking(OptimizationStrategy):
    def generate_body(self, params):
        tile = params['tile_size']
        return (f'  zero_output();\n  for (int ii = 0; ii < N; ii += {tile}) {{\n'
                f'    for (int jj = 0; jj < N; jj += {tile}) {{\n'
                f'      for (int kk = 0; kk < N; kk += {tile}) {{\n'
                f'        for (int i = ii; i < ii + {tile} && i < N; i++) {{\n'
                f'          for (int j = jj; j < jj + {tile} && j < N; j++) {{\n'
                '            int sum = matrix_c[i][j];\n'
                f'            for (int k = kk; k < kk + {tile} && k < N; k++) {{\n'
                '              sum += matrix_a[i][k] * matrix_b[k][j];\n'
                '            }\n            matrix_c[i][j] = sum;\n'
                '          }\n        }\n      }\n    }\n  }')


class LocalBTranspose(OptimizationStrategy):
    def generate_body(self, params):
        return ('  int local_b[N][N];\n'
                '  for (int k = 0; k < N; k++) {\n'
                '    for (int j = 0; j < N; j++) local_b[j][k] = matrix_b[k][j];\n'
                '  }\n'
                '  for (int i = 0; i < N; i++) {\n'
                '    for (int j = 0; j < N; j++) {\n'
                '      int sum = 0;\n'
                '      for (int k = 0; k < N; k++) sum += matrix_a[i][k] * local_b[j][k];\n'
                '      matrix_c[i][j] = sum;\n'
                '    }\n  }')


class RegisterMicrotile(OptimizationStrategy):
    def generate_body(self, params):
        width = params['micro_n']
        return (f'  for (int i = 0; i < N; i++) {{\n'
                f'    for (int j = 0; j < N; j += {width}) {{\n'
                f'      int acc[{width}] = {{0}};\n'
                '      for (int k = 0; k < N; k++) {\n'
                '        int a = matrix_a[i][k];\n'
                f'        for (int q = 0; q < {width}; q++) acc[q] += a * matrix_b[k][j + q];\n'
                '      }\n'
                f'      for (int q = 0; q < {width}; q++) matrix_c[i][j + q] = acc[q];\n'
                '    }\n  }')


class KUnrolling(OptimizationStrategy):
    def generate_body(self, params):
        width = params['unroll_factor']
        terms = '\n'.join(f'          sum += matrix_a[i][k + {q}] * matrix_b[k + {q}][j];' for q in range(width))
        return ('  for (int i = 0; i < N; i++) {\n'
                '    for (int j = 0; j < N; j++) {\n'
                '      int sum = 0;\n'
                f'      for (int k = 0; k < N; k += {width}) {{\n{terms}\n'
                '      }\n      matrix_c[i][j] = sum;\n'
                '    }\n  }')


class JUnrolling(OptimizationStrategy):
    def generate_body(self, params):
        width = params['unroll_factor']
        terms = '\n'.join(f'            matrix_c[i][j + {q}] += a * matrix_b[k][j + {q}];' for q in range(width))
        return ('  zero_output();\n'
                '  for (int i = 0; i < N; i++) {\n'
                '    for (int k = 0; k < N; k++) {\n'
                '      int a = matrix_a[i][k];\n'
                f'      for (int j = 0; j < N; j += {width}) {{\n{terms}\n'
                '      }\n    }\n  }')


CODE_GENERATORS = {
    'loop_reordering': LoopReordering(),
    'loop_blocking': LoopBlocking(),
    'local_b_transpose': LocalBTranspose(),
    'register_microtile': RegisterMicrotile(),
    'k_unrolling': KUnrolling(),
    'j_unrolling': JUnrolling(),
}


def strategy_for(kind):
    try:
        return CODE_GENERATORS[kind]
    except KeyError:
        raise ValueError(f'未审核的代码生成器: {kind}') from None
