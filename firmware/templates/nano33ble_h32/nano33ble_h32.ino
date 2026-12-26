// Arduino Nano 33 BLE / BLE Sense, Arduino Mbed OS Nano Boards.
// Copy the SAME H32 INT8 model_data.h and e2e_data.h used on ESP32 here.
// Open the USB serial monitor at 115200. Each reset runs the benchmark once.
#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#if defined(ESP32) || defined(ARDUINO_ARCH_ESP32) || defined(ARDUINO_ARCH_SAMD)
#error "Select Nano 33 BLE or Nano 33 BLE Sense in Arduino IDE."
#endif

#define RA_BOARD "nano33_ble_sense"  // For the plain BLE use "nano33_ble".
#define RA_TFLM_VERSION "Chirale_TensorFlowLite"  // Record installed version separately.
#define ARENA_BYTES (30 * 1024)  // Same initial static capacity as the ESP32 tests.
#define REPEATS 500              // Per input, 1000 runs with the two exported CSI samples.
#define RA_BENCH_HEURISTICS 1
#define RA_MBED_STATS 1          // Only consult statistics available in the installed core.
#define USB_WINDOW_MS 60000UL
#define USB_TRIALS 3
#include "ble_bench.h"

void setup() {
  ra_ble::ra_setup();
  ra_ble::ra_benchmark();
}

void loop() {
  if (Serial.available()) {
    const int c = Serial.read();
    if (c == 'e' || c == 'E') ra_ble::ra_usb(0);
    if (c == 'w' || c == 'W') ra_ble::ra_usb(1);
    if (c == 'i' || c == 'I') ra_ble::ra_usb(2);
    if (c == 'm' || c == 'M') ra_ble::ra_log_memory("manual");
  }
  delay(10);
}
