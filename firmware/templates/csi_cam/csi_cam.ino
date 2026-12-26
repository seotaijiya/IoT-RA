// H32 INT8 wired replay. Open only this sketch, then close the monitor.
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

#define REPLAY_BOARD 1
#include "model_data.h"
#include "e2e_data.h"
#include "ra_pipeline.h"
#include "replay.h"

void setup() { csi_test::begin(); }
void loop() { csi_test::poll(); }
