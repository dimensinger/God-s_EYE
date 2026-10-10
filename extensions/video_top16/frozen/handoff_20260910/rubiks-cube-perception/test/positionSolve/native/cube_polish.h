#ifndef CUBE_POLISH_H
#define CUBE_POLISH_H

#include <stdint.h>

#if defined(_WIN32)
#define CUBE_POLISH_EXPORT __declspec(dllexport)
#else
#define CUBE_POLISH_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum CubePolishStatus {
    CUBE_POLISH_OK = 0,
    CUBE_POLISH_INVALID_INPUT = 1,
    CUBE_POLISH_SINGULAR_JACOBIAN = 2,
    CUBE_POLISH_NONFINITE = 3,
    CUBE_POLISH_NOT_CONVERGED = 4,
    CUBE_POLISH_RESIDUAL_FAILED = 5,
    CUBE_POLISH_ROOT_SEPARATION_FAILED = 6
};

typedef struct CubePolishDiagnostics {
    int32_t iterations;
    int32_t failed_root;
    double relative_step;
    double max_residual;
    double min_separation;
} CubePolishDiagnostics;

/*
 * All arrays are contiguous and row-major. q[7][6][6], linear[7][6], and
 * constant[7] contain the ORIGINAL equations. keep5 selects distinct distance
 * equations in [0, 5]; equation 6 is appended automatically. roots[32][6][2]
 * contains real/imaginary pairs and is modified in place. residuals[32] stores
 * each root's maximum absolute residual over the selected six equations.
 *
 * Performs at most 12 global Newton iterations, stopping only when every
 * relative step is below 1e-12. Acceptance requires the last global relative
 * step <= 1e-8, square residual <= residual_tolerance, and all 32 roots finite
 * and pairwise separated by >= 1e-9 relative to 1 + max(root norms).
 * No root is removed. On failure the partially refined roots must be discarded.
 * No global mutable state or external numerical library is used.
 */
CUBE_POLISH_EXPORT int cube_polish(
    const double *q, const double *linear, const double *constant,
    const int32_t *keep5, double *roots, double residual_tolerance,
    double *residuals, CubePolishDiagnostics *diagnostics);

#ifdef __cplusplus
}
#endif
#endif
