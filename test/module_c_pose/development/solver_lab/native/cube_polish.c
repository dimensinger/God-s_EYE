/* Sparse polynomial evaluation and 6x6 complex Newton solves for Cube-PnP.
 * Reproducible build from repository root (Zig inserts `cc` automatically):
 *   python test/positionSolve/native/build_cube_polish.py --cc /path/to/zig
 *   python test/positionSolve/native/build_cube_polish.py --cc /usr/bin/clang
 * Uses C99, -O3, -fno-fast-math, -ffp-contract=off; no external numerical library.
 */
#include "cube_polish.h"

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <string.h>

enum { ROOT_COUNT = 32, VARIABLE_COUNT = 6, EQUATION_COUNT = 6 };

typedef struct Complex { double re, im; } Complex;
typedef struct QuadraticTerm { int i, j; double coefficient; } QuadraticTerm;
typedef struct LinearTerm { int i; double coefficient; } LinearTerm;
typedef struct Equation {
    int quadratic_count, linear_count;
    QuadraticTerm quadratic[36];
    LinearTerm linear[6];
    double constant;
} Equation;

static Complex add(Complex a, Complex b) {
    Complex z = {a.re + b.re, a.im + b.im}; return z;
}
static Complex sub(Complex a, Complex b) {
    Complex z = {a.re - b.re, a.im - b.im}; return z;
}
static Complex mul(Complex a, Complex b) {
    Complex z = {a.re*b.re - a.im*b.im, a.re*b.im + a.im*b.re}; return z;
}
static Complex scale(Complex a, double b) {
    Complex z = {a.re*b, a.im*b}; return z;
}
static Complex divide(Complex a, Complex b) {
    /* Smith's division avoids squaring a potentially very large pivot. */
    Complex z;
    if (fabs(b.re) >= fabs(b.im)) {
        double ratio = b.im / b.re;
        double denominator = b.re + b.im * ratio;
        z.re = (a.re + a.im * ratio) / denominator;
        z.im = (a.im - a.re * ratio) / denominator;
    } else {
        double ratio = b.re / b.im;
        double denominator = b.im + b.re * ratio;
        z.re = (a.re * ratio + a.im) / denominator;
        z.im = (a.im * ratio - a.re) / denominator;
    }
    return z;
}
static double magnitude(Complex a) {
    double squared = a.re*a.re + a.im*a.im;
    if (isfinite(squared) && squared >= DBL_MIN) return sqrt(squared);
    return hypot(a.re, a.im);
}
static int finite_complex(Complex a) { return isfinite(a.re) && isfinite(a.im); }

static double vector_norm(const Complex values[VARIABLE_COUNT]) {
    double squared = 0.0;
    for (int i = 0; i < VARIABLE_COUNT; ++i)
        squared += values[i].re*values[i].re + values[i].im*values[i].im;
    if (isfinite(squared) && squared >= DBL_MIN) return sqrt(squared);
    /* A slow scaled fallback is only needed for overflow/underflow inputs. */
    double result = 0.0;
    for (int i = 0; i < VARIABLE_COUNT; ++i) {
        result = hypot(result, values[i].re);
        result = hypot(result, values[i].im);
    }
    return result;
}

static Complex evaluate(const Equation *equation, const Complex *root,
                        Complex *jacobian) {
    Complex value = {equation->constant, 0.0};
    if (jacobian != NULL) memset(jacobian, 0, 6 * sizeof(Complex));
    for (int k = 0; k < equation->quadratic_count; ++k) {
        const QuadraticTerm *term = equation->quadratic + k;
        int i = term->i, j = term->j;
        double coefficient = term->coefficient;
        value = add(value, scale(mul(root[i], root[j]), coefficient));
        if (jacobian != NULL) {
            jacobian[i] = add(jacobian[i], scale(root[j], coefficient));
            jacobian[j] = add(jacobian[j], scale(root[i], coefficient));
        }
    }
    for (int k = 0; k < equation->linear_count; ++k) {
        const LinearTerm *term = equation->linear + k;
        value = add(value, scale(root[term->i], term->coefficient));
        if (jacobian != NULL) jacobian[term->i].re += term->coefficient;
    }
    return value;
}

/* Partial-pivot LU, followed by back substitution. The matrix and RHS are
 * local Newton workspaces, unrelated to the offline elimination template. */
static int solve_linear(Complex matrix[6][6], Complex right[6]) {
    for (int k = 0; k < 6; ++k) {
        int pivot = k;
        double best = magnitude(matrix[k][k]);
        for (int i = k + 1; i < 6; ++i) {
            double candidate = magnitude(matrix[i][k]);
            if (candidate > best) { best = candidate; pivot = i; }
        }
        if (!isfinite(best)) return CUBE_POLISH_NONFINITE;
        if (best == 0.0) return CUBE_POLISH_SINGULAR_JACOBIAN;
        if (pivot != k) {
            for (int j = k; j < 6; ++j) {
                Complex temporary = matrix[k][j];
                matrix[k][j] = matrix[pivot][j];
                matrix[pivot][j] = temporary;
            }
            Complex temporary = right[k]; right[k] = right[pivot]; right[pivot] = temporary;
        }
        for (int i = k + 1; i < 6; ++i) {
            Complex factor = divide(matrix[i][k], matrix[k][k]);
            if (!finite_complex(factor)) return CUBE_POLISH_NONFINITE;
            for (int j = k + 1; j < 6; ++j)
                matrix[i][j] = sub(matrix[i][j], mul(factor, matrix[k][j]));
            right[i] = sub(right[i], mul(factor, right[k]));
        }
    }
    for (int i = 5; i >= 0; --i) {
        Complex value = right[i];
        for (int j = i + 1; j < 6; ++j) value = sub(value, mul(matrix[i][j], right[j]));
        right[i] = divide(value, matrix[i][i]);
        if (!finite_complex(right[i])) return CUBE_POLISH_NONFINITE;
    }
    return CUBE_POLISH_OK;
}

int cube_polish(const double *q, const double *linear, const double *constant,
                const int32_t *keep5, double *roots, double residual_tolerance,
                double *residuals, CubePolishDiagnostics *diagnostics) {
    CubePolishDiagnostics local_diagnostics = {0, -1, INFINITY, INFINITY, INFINITY};
    if (diagnostics == NULL) diagnostics = &local_diagnostics;
    *diagnostics = local_diagnostics;
    if (q == NULL || linear == NULL || constant == NULL || keep5 == NULL ||
        roots == NULL || residuals == NULL || !isfinite(residual_tolerance) ||
        residual_tolerance <= 0.0) return CUBE_POLISH_INVALID_INPUT;
    for (int k = 0; k < 32; ++k) residuals[k] = INFINITY;
    for (int k = 0; k < 7*6*6; ++k) if (!isfinite(q[k])) return CUBE_POLISH_INVALID_INPUT;
    for (int k = 0; k < 7*6; ++k) if (!isfinite(linear[k])) return CUBE_POLISH_INVALID_INPUT;
    for (int k = 0; k < 7; ++k) if (!isfinite(constant[k])) return CUBE_POLISH_INVALID_INPUT;

    unsigned int selected = 0;
    Equation equations[6];
    for (int k = 0; k < 6; ++k) {
        int source = k == 5 ? 6 : keep5[k];
        if (source < 0 || source > 6 || (k < 5 && source == 6) ||
            (selected & (1u << source))) return CUBE_POLISH_INVALID_INPUT;
        selected |= 1u << source;
        Equation *equation = equations + k;
        equation->quadratic_count = equation->linear_count = 0;
        equation->constant = constant[source];
        /* Combine mirrored quadratic entries once. This preserves x^T Q x
         * exactly algebraically and supports symmetric or nonsymmetric Q. */
        for (int i = 0; i < 6; ++i) {
            for (int j = i; j < 6; ++j) {
                double coefficient = q[source*36 + i*6 + j];
                if (i != j) coefficient += q[source*36 + j*6 + i];
                if (coefficient != 0.0) {
                    QuadraticTerm term = {i, j, coefficient};
                    equation->quadratic[equation->quadratic_count++] = term;
                }
            }
            if (linear[source*6 + i] != 0.0) {
                LinearTerm term = {i, linear[source*6 + i]};
                equation->linear[equation->linear_count++] = term;
            }
        }
    }
    Complex values[32][6];
    for (int r = 0; r < 32; ++r) for (int i = 0; i < 6; ++i) {
        values[r][i].re = roots[(r*6+i)*2];
        values[r][i].im = roots[(r*6+i)*2+1];
        if (!finite_complex(values[r][i])) {
            diagnostics->failed_root = r; return CUBE_POLISH_NONFINITE;
        }
    }

    for (int iteration = 0; iteration < 12; ++iteration) {
        double relative_step = 0.0;
        diagnostics->iterations = iteration + 1;
        for (int r = 0; r < 32; ++r) {
            Complex jacobian[6][6], delta[6];
            for (int k = 0; k < 6; ++k) delta[k] = evaluate(equations+k, values[r], jacobian[k]);
            int status = solve_linear(jacobian, delta);
            if (status != CUBE_POLISH_OK) { diagnostics->failed_root = r; return status; }
            for (int i = 0; i < 6; ++i) {
                values[r][i] = sub(values[r][i], delta[i]);
                if (!finite_complex(values[r][i])) {
                    diagnostics->failed_root = r; return CUBE_POLISH_NONFINITE;
                }
            }
            double current = vector_norm(delta) / (1.0 + vector_norm(values[r]));
            if (!isfinite(current)) { diagnostics->failed_root = r; return CUBE_POLISH_NONFINITE; }
            if (current > relative_step) relative_step = current;
        }
        diagnostics->relative_step = relative_step;
        if (relative_step < 1e-12) break;
    }
    /* Copy all 32 roots, even if a subsequent validation rejects the result. */
    for (int r = 0; r < 32; ++r) for (int i = 0; i < 6; ++i) {
        roots[(r*6+i)*2] = values[r][i].re;
        roots[(r*6+i)*2+1] = values[r][i].im;
    }
    if (diagnostics->relative_step > 1e-8) return CUBE_POLISH_NOT_CONVERGED;

    double root_norms[32];
    diagnostics->max_residual = 0.0;
    for (int r = 0; r < 32; ++r) {
        root_norms[r] = vector_norm(values[r]);
        residuals[r] = 0.0;
        for (int k = 0; k < 6; ++k) {
            double current = magnitude(evaluate(equations+k, values[r], NULL));
            if (!isfinite(current)) { diagnostics->failed_root = r; return CUBE_POLISH_NONFINITE; }
            if (current > residuals[r]) residuals[r] = current;
        }
        if (residuals[r] > diagnostics->max_residual) diagnostics->max_residual = residuals[r];
    }
    if (diagnostics->max_residual > residual_tolerance) return CUBE_POLISH_RESIDUAL_FAILED;
    diagnostics->min_separation = INFINITY;
    for (int r = 0; r < 32; ++r) for (int s = r + 1; s < 32; ++s) {
        Complex difference[6];
        for (int i = 0; i < 6; ++i) difference[i] = sub(values[r][i], values[s][i]);
        double current = vector_norm(difference) / (1.0 + fmax(root_norms[r], root_norms[s]));
        if (!isfinite(current)) return CUBE_POLISH_NONFINITE;
        if (current < diagnostics->min_separation) diagnostics->min_separation = current;
    }
    if (diagnostics->min_separation < 1e-9) return CUBE_POLISH_ROOT_SEPARATION_FAILED;
    return CUBE_POLISH_OK;
}
