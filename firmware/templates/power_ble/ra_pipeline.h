// Pre- and post-processing around the network, in plain C++ (no Arduino / TFLM dependency) so that
// exactly the same code runs on the MCU (e2e_sketch.ino, wireless_e2e.ino) and in the host test
// (tests/test_mcu_pipeline.py compiles it with g++ and compares with the Python reference
// iot_ra.metrics.device_postprocess_f32).
//
// Requires the constants of e2e_data.h: RA_N, RA_K, RA_M, RA_INPUT_LEN, RA_NORM_MEAN, RA_NORM_STD,
// RA_TX_MAX, RA_I_TARGET, RA_I_THR, and for the heuristics RA_NOISE, RA_CUE_POWER.
#pragma once
#include <math.h>
#include <stdint.h>

struct RaTensor {            // view of a model input / output tensor
  const int8_t* q;           // INT8 data (nullptr for a float tensor)
  const float* f;            // float data (nullptr for an INT8 tensor)
  float scale; int zero_point;
};
static inline float ra_deq(const RaTensor& t, int i) { return t.q ? (t.q[i] - t.zero_point) * t.scale : t.f[i]; }

// gain index of the link  transmitter j -> receiver i  on channel k   (j = RA_N: CUE, i = RA_N: BS)
static inline int ra_idx(int k, int j, int i) { return (k * RA_M + j) * RA_M + i; }

// ---- stage 1: raw linear gains -> model input ------------------------------------------------------
static inline void ra_preprocess_int8(const float* gain, int8_t* x, float in_scale, int in_zp) {
  const float inv = 1.0f / (RA_NORM_STD * in_scale);
  for (int i = 0; i < RA_INPUT_LEN; ++i) {
    int v = (int)lroundf((logf(gain[i] + 1e-30f) - RA_NORM_MEAN) * inv) + in_zp;
    x[i] = (int8_t)(v < -128 ? -128 : (v > 127 ? 127 : v));
  }
}
static inline void ra_preprocess_f32(const float* gain, float* x) {
  const float inv = 1.0f / RA_NORM_STD;
  for (int i = 0; i < RA_INPUT_LEN; ++i) x[i] = (logf(gain[i] + 1e-30f) - RA_NORM_MEAN) * inv;
}

// ---- stage 3: network outputs -> feasible allocation -------------------------------------------------
// pm[n*K+k]      per-channel power fraction a_n^k p_n after the projection
// p_tot[n]       p_n (fraction of P_M) after the projection            -> constraint (3)
// a_split[n*K+k] a_n^k after the projection, sums to 1 over k          -> constraint (4)
// h_bs(k, n)     gain from D2D transmitter n to the BS on channel k (h_{C,n}^k)
// returns the number of channels whose interference exceeded the target before the projection
// projection (Remark 2): scale every channel whose BS interference exceeds the target
template <class HBs>
static inline int ra_project_core(HBs h_bs, float* pm) {
  int viol = 0;
  for (int k = 0; k < RA_K; ++k) {
    float I = 0.f;                                             // D2D interference at the BS on channel k
    for (int n = 0; n < RA_N; ++n) I += pm[n * RA_K + k] * h_bs(k, n);
    I *= RA_TX_MAX;
    if (I > RA_I_TARGET) {
      ++viol;
      const float sc = RA_I_TARGET / I;
      for (int n = 0; n < RA_N; ++n) pm[n * RA_K + k] *= sc;
    }
  }
  return viol;
}
// per-channel powers -> (p_n, a_n^k) satisfying constraints (3) and (4)
static inline void ra_finalize(const float* pm, float* p_tot, float* a_split) {
  for (int n = 0; n < RA_N; ++n) {
    float t = 0.f;
    for (int k = 0; k < RA_K; ++k) t += pm[n * RA_K + k];
    p_tot[n] = t > 1.f ? 1.f : t;
    for (int k = 0; k < RA_K; ++k) a_split[n * RA_K + k] = t > 0.f ? pm[n * RA_K + k] / t : 1.0f / RA_K;
  }
}

template <class HBs>
static inline int ra_postprocess_core(const RaTensor& prob, const RaTensor& pow_, HBs h_bs,
                                      float* pm, float* p_tot, float* a_split) {
  for (int n = 0; n < RA_N; ++n) {
    float p = ra_deq(pow_, n); p = p < 0.f ? 0.f : (p > 1.f ? 1.f : p);
    float s = 0.f;
    for (int k = 0; k < RA_K; ++k) { pm[n * RA_K + k] = ra_deq(prob, n * RA_K + k); s += pm[n * RA_K + k]; }
    for (int k = 0; k < RA_K; ++k) pm[n * RA_K + k] = (s > 0.f ? pm[n * RA_K + k] / s : 1.0f / RA_K) * p;
  }
  const int viol = ra_project_core(h_bs, pm);
  ra_finalize(pm, p_tot, a_split);
  return viol;
}

// full gain tensor available (layout of e2e_data.h)
static inline int ra_postprocess(const RaTensor& prob, const RaTensor& pow_, const float* gain,
                                 float* pm, float* p_tot, float* a_split) {
  return ra_postprocess_core(prob, pow_, [gain](int k, int n) { return gain[ra_idx(k, n, RA_N)]; }, pm, p_tot, a_split);
}
// only the K x N gains towards the BS available, g_bs[k * RA_N + n]  (wireless_e2e report)
static inline int ra_postprocess_bs(const RaTensor& prob, const RaTensor& pow_, const float* g_bs,
                                    float* pm, float* p_tot, float* a_split) {
  return ra_postprocess_core(prob, pow_, [g_bs](int k, int n) { return g_bs[k * RA_N + n]; }, pm, p_tot, a_split);
}

// channels violating the TRUE threshold for the final (p_tot, a_split)
static inline int ra_count_violations(const float* gain, const float* p_tot, const float* a_split) {
  int c = 0;
  for (int k = 0; k < RA_K; ++k) {
    float I = 0.f;
    for (int n = 0; n < RA_N; ++n) I += a_split[n * RA_K + k] * p_tot[n] * gain[ra_idx(k, n, RA_N)];
    if (I * RA_TX_MAX > RA_I_THR) ++c;
  }
  return c;
}

// ====================================================================================================
// Non-learning references on the SAME device (reviewer 7-1: performance / complexity trade-off).
// Both write the raw allocation pm[n*K+k]; call ra_project() + ra_finalize() afterwards, exactly as
// for the network output.  Python references: iot_ra.baselines.waterfilling_raw / iwf_raw.
// ====================================================================================================
static inline int ra_project(const float* gain, float* pm) {
  return ra_project_core([gain](int k, int n) { return gain[ra_idx(k, n, RA_N)]; }, pm);
}

// Water-filling of one pair: gamma[k] = SINR per unit of P_M on channel k; p[k] >= 0, sum_k p[k] = 1.
static inline void ra_waterfill_row(const float* gamma, float* p) {
  float inv[RA_K], srt[RA_K];
  for (int k = 0; k < RA_K; ++k) { inv[k] = 1.0f / (gamma[k] > 1e-30f ? gamma[k] : 1e-30f); srt[k] = inv[k]; }
  for (int i = 1; i < RA_K; ++i) {                             // insertion sort, ascending (K is small)
    const float v = srt[i]; int j = i - 1;
    while (j >= 0 && srt[j] > v) { srt[j + 1] = srt[j]; --j; }
    srt[j + 1] = v;
  }
  float cum = 0.f, mu = 0.f; int n_on = 0; float level[RA_K];
  for (int n = 0; n < RA_K; ++n) { cum += srt[n]; level[n] = (1.0f + cum) / (float)(n + 1); if (level[n] > srt[n]) ++n_on; }
  mu = level[n_on > 0 ? n_on - 1 : 0];
  for (int k = 0; k < RA_K; ++k) { const float v = mu - inv[k]; p[k] = v > 0.f ? v : 0.f; }
}

// Single-user water-filling: every pair treats noise + CUE interference as noise.  O(N K log K),
// needs only the own-link gains h_nn^k and the CUE->receiver gains h_{n,C}^k.
static inline void ra_waterfilling(const float* gain, float* pm) {
  float gamma[RA_K];
  for (int n = 0; n < RA_N; ++n) {
    for (int k = 0; k < RA_K; ++k)
      gamma[k] = gain[ra_idx(k, n, n)] * RA_TX_MAX / (RA_NOISE + gain[ra_idx(k, RA_N, n)] * RA_CUE_POWER);
    ra_waterfill_row(gamma, pm + n * RA_K);
  }
}

// Iterative water-filling (simultaneous, damped): O(iters N^2 K), needs all cross gains.
// work: N*K floats.
static inline void ra_iwf(const float* gain, float* pm, float* work, int iters, float damping) {
  float gamma[RA_K], w[RA_K];
  for (int i = 0; i < RA_N * RA_K; ++i) pm[i] = 1.0f / RA_K;
  for (int it = 0; it < iters; ++it) {
    for (int n = 0; n < RA_N; ++n) {
      for (int k = 0; k < RA_K; ++k) {
        float rx = 0.f;                                        // total D2D power arriving at receiver n
        for (int j = 0; j < RA_N; ++j) rx += gain[ra_idx(k, j, n)] * pm[j * RA_K + k];
        rx *= RA_TX_MAX;
        const float own = gain[ra_idx(k, n, n)];
        const float interf = rx - own * pm[n * RA_K + k] * RA_TX_MAX;
        gamma[k] = own * RA_TX_MAX / (RA_NOISE + gain[ra_idx(k, RA_N, n)] * RA_CUE_POWER + interf);
      }
      ra_waterfill_row(gamma, w);
      for (int k = 0; k < RA_K; ++k) work[n * RA_K + k] = (1.0f - damping) * pm[n * RA_K + k] + damping * w[k];
    }
    for (int i = 0; i < RA_N * RA_K; ++i) pm[i] = work[i];
  }
}
