// Trace shim: wraps cuBLASLt calls and logs args when TR=1.
// Build: g++ -O1 -shared -fPIC -o libtr.so libtr.cpp -ldl
// Use:   TR=1 LD_PRELOAD=./libtr.so <cmd>
#include <cublasLt.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

typedef cublasStatus_t (*setattr_t)(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
typedef cublasStatus_t (*layout_set_t)(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
typedef cublasStatus_t (*pref_set_t)(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
typedef cublasStatus_t (*heur_t)(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
typedef cublasStatus_t (*matmul_t)(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);

static setattr_t p_setattr;
static layout_set_t p_layout_set;
static pref_set_t p_pref_set;
static heur_t p_heur;
static matmul_t p_matmul;
static int phase = -1; // toggled by env TRP=0|1 per process; default: print everything

__attribute__((constructor))
static void tr_init() {
    p_setattr = (setattr_t)dlsym(RTLD_NEXT, "cublasLtMatmulDescSetAttribute");
    p_layout_set = (layout_set_t)dlsym(RTLD_NEXT, "cublasLtMatrixLayoutSetAttribute");
    p_pref_set = (pref_set_t)dlsym(RTLD_NEXT, "cublasLtMatmulPreferenceSetAttribute");
    p_heur = (heur_t)dlsym(RTLD_NEXT, "cublasLtMatmulAlgoGetHeuristic");
    p_matmul = (matmul_t)dlsym(RTLD_NEXT, "cublasLtMatmul");
}

static bool on() { return getenv("TR") != nullptr; }

static void dump(const char* what, int attr, const void* v, size_t sz) {
    if (!on()) return;
    if (sz == 4) fprintf(stderr, "[TR] %s attr=%d = %d\n", what, attr, *(const int*)v);
    else if (sz == 8) fprintf(stderr, "[TR] %s attr=%d = %lld\n", what, attr, *(const long long*)v);
    else fprintf(stderr, "[TR] %s attr=%d (sz=%zu)\n", what, attr, sz);
}

extern "C" cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t d, cublasLtMatmulDescAttributes_t a, const void* v, size_t s) {
    dump("Desc", a, v, s);
    return p_setattr(d, a, v, s);
}
extern "C" cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t l, cublasLtMatrixLayoutAttribute_t a, const void* v, size_t s) {
    dump("Layout", a, v, s);
    return p_layout_set(l, a, v, s);
}
extern "C" cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t p, cublasLtMatmulPreferenceAttributes_t a, const void* v, size_t s) {
    dump("Pref", a, v, s);
    return p_pref_set(p, a, v, s);
}
extern "C" cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t h, cublasLtMatmulDesc_t d, cublasLtMatrixLayout_t A, cublasLtMatrixLayout_t B, cublasLtMatrixLayout_t C, cublasLtMatrixLayout_t D, cublasLtMatmulPreference_t p, int req, cublasLtMatmulHeuristicResult_t* res, int* n) {
    cublasStatus_t r = p_heur(h, d, A, B, C, D, p, req, res, n);
    if (on()) {
        fprintf(stderr, "[TR] Heuristic req=%d -> n=%d r=%d\n", req, r == CUBLAS_STATUS_SUCCESS ? *n : -1, (int)r);
        if (r == CUBLAS_STATUS_SUCCESS)
            for (int i = 0; i < *n; i++)
                fprintf(stderr, "[TR]   algo[%d] ws=%zu wave=%.2f\n", i, res[i].workspaceSize, res[i].wavesCount);
    }
    return r;
}
extern "C" cublasStatus_t cublasLtMatmul(cublasLtHandle_t h, cublasLtMatmulDesc_t d, const void* alpha, const void* A, cublasLtMatrixLayout_t Aa, const void* B, cublasLtMatrixLayout_t Ba, const void* beta, const void* C, cublasLtMatrixLayout_t Ca, void* D, cublasLtMatrixLayout_t Da, const cublasLtMatmulAlgo_t* algo, void* ws, size_t wsz, cudaStream_t st) {
    if (on()) fprintf(stderr, "[TR] Matmul A=%p B=%p C=%p D=%p ws=%p wsz=%zu stream=%p\n", A, B, C, D, ws, wsz, (void*)st);
    return p_matmul(h, d, alpha, A, Aa, B, Ba, beta, C, Ca, D, Da, algo, ws, wsz, st);
}

// --- sanity + legacy cublas ---
#include <cublas_v2.h>
typedef size_t (*ltver_t)();
typedef cublasStatus_t (*hgemm_t)(cublasHandle_t, cublasOperation_t, cublasOperation_t, int, int, int, const __half*, const __half*, int, const __half*, int, const __half*, __half*, int);
static ltver_t p_ltver;
static hgemm_t p_hgemm;
__attribute__((constructor))
static void tr_init2() {
    p_ltver = (ltver_t)dlsym(RTLD_NEXT, "cublasLtGetVersion");
    p_hgemm = (hgemm_t)dlsym(RTLD_NEXT, "cublasHgemm");
    fprintf(stderr, "[TR] shim loaded, p_ltver=%p p_hgemm=%p\n", (void*)p_ltver, (void*)p_hgemm);
}
extern "C" size_t cublasLtGetVersion() { size_t r = p_ltver(); if (on()) fprintf(stderr, "[TR] LtGetVersion=%zu\n", r); return r; }
extern "C" cublasStatus_t cublasHgemm(cublasHandle_t h, cublasOperation_t tA, cublasOperation_t tB, int m, int n, int k, const __half* a, const __half* A, int lda, const __half* B, int ldb, const __half* c, __half* C, int ldc) {
    if (on()) fprintf(stderr, "[TR] Hgemm m=%d n=%d k=%d lda=%d\n", m, n, k, lda);
    return p_hgemm(h, tA, tB, m, n, k, a, A, lda, B, ldb, c, C, ldc);
}
