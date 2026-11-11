#ifndef __DORY_DEBUG_H__
#define __DORY_DEBUG_H__

// make DEBUG=1 (-DDORY_DEBUG): every DORY function defined after this include is compiled without optimization,
// so a debugger steps through its source lines and shows all its variables. Include it last, after the SDK and
// kernel headers: those, and the pulp-nn-mixed kernels, stay at -O2, because they cannot be built at -O0 (the
// kernels' PULP builtins need the constants that only inlining provides; pulp-sdk's eu_v3.h has an invalid macro
// for unoptimized builds).
#ifdef DORY_DEBUG
#pragma GCC optimize ("O0")
#endif

#endif
