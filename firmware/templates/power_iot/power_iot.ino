// CT-3 power run. Copy model_data.h and e2e_data.h here from the PASS build.
// 115200 baud. After RA_READY use e, w or i, one at a time.
// Boot checks only. Retain the original 1000-run timing results.
#include <Arduino.h>
#if !defined(ARDUINO_ARCH_SAMD) || !defined(ARDUINO_SAMD_NANO_33_IOT)
#error "Select Arduino Nano 33 IoT under Arduino SAMD Boards."
#endif
#include <Chirale_TensorFlowLite.h>
#define RA_BOARD "nano33_iot"
#define REPEATS 1  // quick validation per input
#define RA_BENCH_HEURISTICS 1
#define USB_WINDOW_MS 60000UL
#define USB_TRIALS 3
#include "iot_bench.h"

void setup() {
  ra_iot::ra_setup();
  ra_iot::ra_benchmark();
}

void loop() {
  if (Serial.available()) {
    const int c = Serial.read();
    if (c == 'e' || c == 'E') ra_iot::ra_usb(0);
    if (c == 'w' || c == 'W') ra_iot::ra_usb(1);
    if (c == 'i' || c == 'I') ra_iot::ra_usb(2);
    if (c == 'm' || c == 'M') ra_iot::ra_log_memory("manual");
  }
  delay(10);
}
