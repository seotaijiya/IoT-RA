// TCE / H32 TS / INT8. Copy model_data.h and e2e_data.h into this folder.
// Open Serial Monitor at 115200 baud. Press reset if the first lines are missing.
// The timing test starts automatically. After RA_READY send e for USB power trials.
#include "Arduino.h"
#if !defined(ESP32) && !defined(ARDUINO_ARCH_ESP32)
#error "Select your ESP32 board in Arduino IDE."
#endif
// Use the same direct TFLM headers as the earlier ESP32 sketch.
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#define RA_BOARD "esp32_wroom32"  // Optional log label, e.g. esp32_wroom32 or esp32_cam.
#define RA_TFLM_VERSION "TFLM-direct"  // Record the actual library/version from the build log.
#define ARENA_BYTES (30 * 1024)  // Initial reservation, adjust only if necessary.
#define REPEATS 500                    // per embedded channel realization
#define USB_WINDOW_MS 60000UL
#define USB_TRIALS 3
#define RA_BENCH_HEURISTICS 1

#include "bench.h"

void setup() {
  ra_setup();
  ra_benchmark();
}

void loop() {
  if (Serial.available()) {
    const int c = Serial.read();
    if (c == 'e' || c == 'E') ra_usb(0);
#if RA_BENCH_HEURISTICS
    if (c == 'w' || c == 'W') ra_usb(1);
    if (c == 'i' || c == 'I') ra_usb(2);
#endif
  }
  delay(10);
}
