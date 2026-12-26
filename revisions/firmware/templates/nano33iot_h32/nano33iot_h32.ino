// Nano 33 IoT, Arduino SAMD Boards 1.8.14 and Chirale_TensorFlowLite 2.0.0.
// Copy the same H32 INT8 model_data.h and e2e_data.h as for the BLE Sense.
#include <Arduino.h>
#if !defined(ARDUINO_ARCH_SAMD) || !defined(ARDUINO_SAMD_NANO_33_IOT)
#error "Select Arduino Nano 33 IoT under Arduino SAMD Boards."
#endif
#include <Chirale_TensorFlowLite.h>
#define RA_BOARD "nano33_iot"
#define REPEATS 500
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
