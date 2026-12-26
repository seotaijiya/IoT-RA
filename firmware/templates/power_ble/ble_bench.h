#pragma once
#include <Arduino.h>
// The .ino includes the Chirale and TensorFlow Lite Micro headers first.
// Never enable instrumentation in the sketch that the prebuilt core did not enable.
#if RA_MBED_STATS && defined(__has_include)
  #if __has_include("platform/mbed_stats.h")
    #include "platform/mbed_stats.h"
    #define RA_BLE_STATS_HEADER 1
  #elif __has_include("mbed_stats.h")
    #include "mbed_stats.h"
    #define RA_BLE_STATS_HEADER 1
  #endif
#endif
#ifndef RA_BLE_STATS_HEADER
  #define RA_BLE_STATS_HEADER 0
#endif
#include <math.h>
#include "model_data.h"
#include "e2e_data.h"
#include "ra_pipeline.h"

namespace ra_ble {
alignas(16) uint8_t tensor_arena[ARENA_BYTES];
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* out_prob = nullptr;
TfLiteTensor* out_pow = nullptr;

float pm[RA_N * RA_K];            // per-channel power fraction a_i^k p_i (projected)
float p_tot[RA_N];                // p_i  (fraction of P_M) after the projection
float a_split[RA_N * RA_K];       // a_i^k after the projection, sums to 1 over k
float heur_work[RA_N * RA_K];     // scratch for the iterative water-filling
uint8_t viol_before = 0, viol_after = 0;

struct Stat {                     // running mean / min / max / std in milliseconds
  double sum = 0, sq = 0; float mn = 1e30f, mx = 0; uint32_t n = 0;
  void add(float ms) { sum += ms; sq += (double)ms * ms; if (ms < mn) mn = ms; if (ms > mx) mx = ms; ++n; }
  float mean() const { return n ? (float)(sum / n) : 0; }
  float sd() const { if (n < 2) return 0; double m = sum / n; double v = (sq - n * m * m) / (n - 1); return v > 0 ? (float)sqrt(v) : 0; }
};
Stat st_pre, st_inv, st_post, st_total;

static const char* board_id() { return RA_BOARD; }

// Older TFLM variants may omit arena_used_bytes(). Never substitute capacity for usage.
template<typename T> static auto print_arena_used(T* p, int) -> decltype(p->arena_used_bytes(), void()) {
  Serial.print((unsigned long)p->arena_used_bytes());
}
template<typename T> static void print_arena_used(T*, ...) { Serial.print("NA"); }

// Stages 1 and 3 live in ra_pipeline.h (shared with the host test and the wireless sketch).
static inline RaTensor view(const TfLiteTensor* t) {
  RaTensor v; v.q = t->type == kTfLiteInt8 ? t->data.int8 : nullptr; v.f = t->type == kTfLiteInt8 ? nullptr : t->data.f;
  v.scale = t->params.scale; v.zero_point = t->params.zero_point; return v;
}
static inline void preprocess(const float* gain) {
  if (input->type == kTfLiteInt8) ra_preprocess_int8(gain, input->data.int8, input->params.scale, input->params.zero_point);
  else ra_preprocess_f32(gain, input->data.f);
}
static inline void postprocess(const float* gain) {
  viol_before = (uint8_t)ra_postprocess(view(out_prob), view(out_pow), gain, pm, p_tot, a_split);
}
static uint8_t count_violations(const float* gain) { return (uint8_t)ra_count_violations(gain, p_tot, a_split); }
static_assert(RA_N==20 && RA_K==10 && RA_HIDDEN==32 && RA_LAYERS==4 && RA_INPUT_LEN==4410,
              "Select the H32/N20/K10 student export.");
static_assert(RA_E2E_SAMPLES>0 && REPEATS>0, "No benchmark inputs or repeats");
static bool ra_ok[3] = {false,false,false};
static void fail_stop(const char* reason) {
  Serial.print("RA_ERROR "); Serial.println(reason);
  for (;;) delay(500);
}
static inline void invoke_checked() {
  if (interpreter->Invoke()!=kTfLiteOk) fail_stop("Invoke");
}
static inline void decide(const float* gain) { preprocess(gain); invoke_checked(); postprocess(gain); }
// the heuristics, including the same projection and conversion as the network output
static inline void decide_wf(const float* gain) { ra_waterfilling(gain, pm); viol_before = (uint8_t)ra_project(gain, pm); ra_finalize(pm, p_tot, a_split); }
static inline void decide_iwf(const float* gain) { ra_iwf(gain, pm, heur_work, RA_IWF_ITERS, 0.5f); viol_before = (uint8_t)ra_project(gain, pm); ra_finalize(pm, p_tot, a_split); }

#if RA_BENCH_HEURISTICS
static void bench_heuristic(const char* name, void (*fn)(const float*), const float (*expected)[RA_N * RA_K]) {
  Stat st; float max_d = 0.f; uint32_t vb = 0, va = 0;
  for (int s = 0; s < RA_E2E_SAMPLES; ++s) {
    for (int r = 0; r < REPEATS; ++r) {
      if ((r & 31)==31) delay(1);
      const unsigned long t0 = micros(); fn(ra_gain[s]);
#if defined(__GNUC__)
      __asm__ __volatile__("" : : "r"(p_tot),"r"(a_split) : "memory");
#endif
      st.add((micros() - t0) / 1000.0f);
    }
    vb += viol_before; va += count_violations(ra_gain[s]);
    for (int i = 0; i < RA_N * RA_K; ++i) { const float d = fabsf(pm[i] - expected[s][i]); if (!isfinite(d)) fail_stop("nonfinite heuristic"); if (d > max_d) max_d = d; }
  }
  ra_ok[fn==decide_wf ? 1 : 2]=(va==0 && max_d<=RA_HEUR_TOL);
  Serial.print("RA_CHECK_HEUR name="); Serial.print(name); Serial.print(" board="); Serial.print(board_id());
  Serial.print(" N="); Serial.print(RA_N); Serial.print(" K="); Serial.print(RA_K); Serial.print(" runs="); Serial.print(st.n);
  Serial.print(" lat_ms="); Serial.print(st.mean(), 4); Serial.print(" lat_min="); Serial.print(st.mn, 4);
  Serial.print(" lat_max="); Serial.print(st.mx, 4); Serial.print(" lat_std="); Serial.print(st.sd(), 4);
  Serial.print(" viol_before="); Serial.print(vb); Serial.print(" viol_after="); Serial.print(va);
  Serial.print(" max_dpm="); Serial.print(max_d, 6);
  Serial.print(" result="); Serial.println((va == 0 && max_d <= RA_HEUR_TOL) ? "PASS" : "CHECK");
}
#endif

// Collect memory snapshots strictly outside measured decision intervals.
// The arena is static, so its capacity is already included in the build RAM figure.
// Mbed heap/stack stats depend on core configuration. NA is not a measured zero.
static void ra_log_memory(const char* stage) {
#if RA_BLE_STATS_HEADER && ((MBED_HEAP_STATS_ENABLED + 0) || (MBED_ALL_STATS_ENABLED + 0))
  mbed_stats_heap_t heapStats = {};
  mbed_stats_heap_get(&heapStats);
#endif
#if RA_BLE_STATS_HEADER && ((MBED_STACK_STATS_ENABLED + 0) || (MBED_ALL_STATS_ENABLED + 0))
  mbed_stats_stack_t stackStats = {};
  mbed_stats_stack_get(&stackStats);
#endif
  Serial.print("RA_RAM board="); Serial.print(board_id());
  Serial.print(" stage="); Serial.print(stage);
  Serial.print(" arena_reserved_B="); Serial.print((unsigned long)sizeof(tensor_arena));
  Serial.print(" arena_used_B=");
  if (interpreter) print_arena_used(interpreter, 0); else Serial.print("NA");
  Serial.print(" allocation_buffers_B=");
  Serial.print((unsigned long)(sizeof(pm)+sizeof(p_tot)+sizeof(a_split)+sizeof(heur_work)));
#if RA_BLE_STATS_HEADER && ((MBED_HEAP_STATS_ENABLED + 0) || (MBED_ALL_STATS_ENABLED + 0))
  if (heapStats.max_size || heapStats.reserved_size) {
    Serial.print(" heap_current_B="); Serial.print((unsigned long)heapStats.current_size);
    Serial.print(" heap_max_since_reset_B="); Serial.print((unsigned long)heapStats.max_size);
  } else
#endif
  { Serial.print(" heap_current_B=NA heap_max_since_reset_B=NA"); }
#if RA_BLE_STATS_HEADER && ((MBED_STACK_STATS_ENABLED + 0) || (MBED_ALL_STATS_ENABLED + 0))
  if (stackStats.stack_cnt && stackStats.max_size) {
    Serial.print(" stack_peaks_sum_B="); Serial.print((unsigned long)stackStats.max_size);
    Serial.print(" thread_count="); Serial.print((unsigned long)stackStats.stack_cnt);
  } else
#endif
  { Serial.print(" stack_peaks_sum_B=NA"); }
  Serial.println();
}

static void ra_setup() {
  Serial.begin(115200);
  // Native USB. Wait for the monitor so the initial RAM log is not lost.
  while (!Serial) { delay(10); }
  delay(500);
  Serial.print("RA_START board="); Serial.println(board_id());
  ra_log_memory("pre_init");
  model = tflite::GetModel(g_model);
  if (!model || model->version() != TFLITE_SCHEMA_VERSION) fail_stop("schema");
  // H32 TS INT8 operator set, verified against student_export.json.
  static tflite::MicroMutableOpResolver<4> resolver;
  if (resolver.AddFullyConnected() != kTfLiteOk ||
      resolver.AddReshape() != kTfLiteOk ||
      resolver.AddSoftmax() != kTfLiteOk ||
      resolver.AddSub() != kTfLiteOk) fail_stop("operator registration");
  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, ARENA_BYTES);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.print("RA_ALLOC arena_bytes="); Serial.println((unsigned long)ARENA_BYTES);
    fail_stop("AllocateTensors failed. Check TFLM logs for operator or memory errors.");
  }
  if (interpreter->outputs_size() != 2) fail_stop("expected 2 outputs");
  input = interpreter->input(0);
  for (size_t o = 0; o < interpreter->outputs_size(); ++o) {   // identify outputs by rank, as the Python side does
    TfLiteTensor* t = interpreter->output(o);
    if (!t || !t->dims) fail_stop("missing output");
    if (t->dims->size == 3) out_prob = t; else out_pow = t;
  }

  if (!out_prob || !out_pow || !input || input->type!=kTfLiteInt8 ||
      out_prob->type!=kTfLiteInt8 || out_pow->type!=kTfLiteInt8 ||
      input->bytes!=RA_INPUT_LEN || out_prob->bytes!=RA_N*RA_K ||
      out_pow->bytes!=RA_N || !(input->params.scale>0.f)) fail_stop("INT8 tensor shape/type");
  if (!(out_prob->params.scale>0.f) || !(out_pow->params.scale>0.f)) fail_stop("output scale");
  if (RA_TX_MAX!=1.0f || RA_CUE_POWER!=1.0f ||
      fabsf(RA_I_THR/3.981e-11f-1.f)>0.0001f ||
      fabsf(RA_NOISE/3.981e-11f-1.f)>0.0001f) fail_stop("expected Strict, 0 dBm");
  if (g_model_len != 157648) fail_stop("wrong model length, use the ESP32 H32 INT8 export (157648 B)");
  Serial.print("RA_IO input_bytes="); Serial.print((unsigned long)input->bytes);
  Serial.print(" prob_bytes="); Serial.print((unsigned long)out_prob->bytes);
  Serial.print(" power_bytes="); Serial.println((unsigned long)out_pow->bytes);
  Serial.print("RA_INFO board="); Serial.print(board_id());
  Serial.print(" N="); Serial.print(RA_N); Serial.print(" K="); Serial.print(RA_K);
  Serial.print(" hidden="); Serial.print(RA_HIDDEN); Serial.print(" layers="); Serial.print(RA_LAYERS);
  Serial.print(" precision="); Serial.print(input->type == kTfLiteInt8 ? "int8" : "fp32");
  Serial.print(" model_bytes="); Serial.print(g_model_len);
  Serial.print(" arena_used="); print_arena_used(interpreter, 0);
  Serial.print(" arena_bytes="); Serial.print((unsigned long)ARENA_BYTES);
  Serial.print(" unique_inputs="); Serial.print(RA_E2E_SAMPLES);
  Serial.print(" repeats="); Serial.print(REPEATS);
#if defined(F_CPU)
  Serial.print(" cpu_hz_build="); Serial.print((unsigned long)F_CPU);
#endif
  Serial.print(" iwf_iters="); Serial.print(RA_IWF_ITERS);
  Serial.println();
  Serial.print("RA_TFLM "); Serial.println(RA_TFLM_VERSION);
  ra_log_memory("post_init");
}

static void ra_benchmark() {
  for (int warm=0;warm<2;warm++) decide(ra_gain[warm%RA_E2E_SAMPLES]);
  uint32_t viol_b = 0, viol_a = 0; float max_dpm = 0.f, max_sum_err = 0.f, p_max = 0.f;
  const float (*expected)[RA_N * RA_K] = ra_expected_pm;
  for (int s = 0; s < RA_E2E_SAMPLES; ++s) {
    const float* g = ra_gain[s];
    Stat pre, inv, post;
    for (int r = 0; r < REPEATS; ++r) {
      if ((r & 31)==31) delay(1);
      const unsigned long t0 = micros(); preprocess(g);
      const unsigned long t1 = micros(); invoke_checked();
      const unsigned long t2 = micros(); postprocess(g);
#if defined(__GNUC__)
      __asm__ __volatile__("" : : "r"(p_tot),"r"(a_split) : "memory");
#endif
      const unsigned long t3 = micros();
      const float a = (t1 - t0) / 1000.0f, b = (t2 - t1) / 1000.0f, c = (t3 - t2) / 1000.0f;
      pre.add(a); inv.add(b); post.add(c);
      st_pre.add(a); st_inv.add(b); st_post.add(c); st_total.add(a + b + c);
    }
    viol_after = count_violations(g);
    float dpm = 0.f;
    for (int i = 0; i < RA_N * RA_K; ++i) { const float d = fabsf(pm[i] - expected[s][i]); if (!isfinite(d)) fail_stop("nonfinite output"); if (d > dpm) dpm = d; }
    for (int n = 0; n < RA_N; ++n) {
      float t = 0.f; for (int k = 0; k < RA_K; ++k) t += a_split[n * RA_K + k];
      if (fabsf(t - 1.f) > max_sum_err) max_sum_err = fabsf(t - 1.f);
      if (p_tot[n] > p_max) p_max = p_tot[n];
    }
    viol_b += viol_before; viol_a += viol_after; if (dpm > max_dpm) max_dpm = dpm;
    Serial.print("RA_SAMPLE s="); Serial.print(s);
    Serial.print(" pre_ms="); Serial.print(pre.mean(), 4); Serial.print(" inv_ms="); Serial.print(inv.mean(), 4);
    Serial.print(" post_ms="); Serial.print(post.mean(), 4);
    Serial.print(" viol_before="); Serial.print(viol_before); Serial.print(" viol_before_pc="); Serial.print(ra_expected_viol_before[s]);
    Serial.print(" viol_after="); Serial.print(viol_after);
    Serial.print(" max_dpm="); Serial.println(dpm, 6);
  }

  const bool pass = (st_total.n == RA_E2E_SAMPLES * REPEATS) && (viol_a == 0) && (max_dpm <= RA_PM_TOL) && (max_sum_err < 1e-5f) && (p_max <= 1.0f);
  ra_ok[0]=pass;
  ra_log_memory("post_int8");
  Serial.print("RA_CHECK_INT8 board="); Serial.print(board_id());
  Serial.print(" N="); Serial.print(RA_N); Serial.print(" K="); Serial.print(RA_K); Serial.print(" hidden="); Serial.print(RA_HIDDEN);
  Serial.print(" precision="); Serial.print(input->type == kTfLiteInt8 ? "int8" : "fp32");
  Serial.print(" runs="); Serial.print(st_total.n);
  const char* names[4] = {"pre", "invoke", "post", "total"}; const Stat* stats[4] = {&st_pre, &st_inv, &st_post, &st_total};
  for (int i = 0; i < 4; ++i) {
    Serial.print(" lat_"); Serial.print(names[i]); Serial.print("_ms="); Serial.print(stats[i]->mean(), 4);
    Serial.print(" lat_"); Serial.print(names[i]); Serial.print("_min="); Serial.print(stats[i]->mn, 4);
    Serial.print(" lat_"); Serial.print(names[i]); Serial.print("_max="); Serial.print(stats[i]->mx, 4);
    Serial.print(" lat_"); Serial.print(names[i]); Serial.print("_std="); Serial.print(stats[i]->sd(), 4);
  }
  Serial.print(" viol_before="); Serial.print(viol_b); Serial.print(" viol_after="); Serial.print(viol_a);
  Serial.print(" max_dpm="); Serial.print(max_dpm, 6); Serial.print(" pm_tol="); Serial.print(RA_PM_TOL, 6);
  Serial.print(" sum_a_err="); Serial.print(max_sum_err, 8); Serial.print(" p_max="); Serial.print(p_max, 6);
  Serial.print(" model_bytes="); Serial.print(g_model_len);
  Serial.print(" arena_used="); print_arena_used(interpreter, 0);
  Serial.print(" result="); Serial.println(pass ? "PASS" : "CHECK");

#if RA_BENCH_HEURISTICS
  bench_heuristic("waterfilling", decide_wf, ra_expected_wf);
  bench_heuristic("iwf", decide_iwf, ra_expected_iwf);
#endif


  ra_log_memory("post_benchmark");
  Serial.println("RA_DONE");
  Serial.println("RA_READY m=RAM e=INT8 w=WF i=IWF (USB meter, 3 trials by default)");
}

// USB power at the board input. A meter with serial data pass-through is required.
// No serial I/O in either timed window. One idle and one active window per trial.
static void ra_usb(unsigned mode) {
  if (mode>2 || !ra_ok[mode]) {
    Serial.println("RA_SKIP correct CHECK before measuring this mode");
    return;
  }
  void (*fn)(const float*) = mode==1 ? decide_wf : (mode==2 ? decide_iwf : decide);
  unsigned long origin=0;
  for (int rep=1;rep<=USB_TRIALS;++rep) {
    Serial.print("RA_IDLE_BEGIN trial="); Serial.print(rep);
    Serial.print(" mode="); Serial.print(mode);
    Serial.print(" window_ms="); Serial.println(USB_WINDOW_MS); Serial.flush();
    const unsigned long idleStart=millis();
    if (rep==1) origin=idleStart;
    delay(USB_WINDOW_MS);
    const unsigned long idleMs=millis()-idleStart;
    Serial.print("RA_ACTIVE_BEGIN trial="); Serial.print(rep);
    Serial.print(" mode="); Serial.println(mode); Serial.flush();
    unsigned long n=0;
    const unsigned long start=millis();
    while (millis()-start<USB_WINDOW_MS) {
      fn(ra_gain[n%RA_E2E_SAMPLES]);
      // Keep postprocessing in the timed path even with whole-program optimization.
#if defined(__GNUC__)
      __asm__ __volatile__("" : : "r"(p_tot),"r"(a_split) : "memory");
#endif
      ++n;

    }
    const unsigned long activeMs=millis()-start;
    Serial.print("RA_ENERGY burst="); Serial.print(rep);
    Serial.print(" mode="); Serial.print(mode);
    Serial.print(" idle_ms="); Serial.print(idleMs);
    Serial.print(" burst_ms="); Serial.print(activeMs);
    Serial.print(" decisions="); Serial.print(n);
    // Relative to first idle start for this command, not the CT-3 clock.
    Serial.print(" idle_start_ms="); Serial.print(idleStart-origin);
    Serial.print(" active_start_ms="); Serial.println(start-origin);
  }
  ra_log_memory(mode==0 ? "usb_int8" : mode==1 ? "usb_wf" : "usb_iwf");
  Serial.println("RA_USB_DONE");
}

}  // namespace ra_ble
