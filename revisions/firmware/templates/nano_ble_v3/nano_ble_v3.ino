// H32 INT8 wired replay. Open only this sketch, then close the monitor.
#include <Arduino.h>
#include <Chirale_TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#if defined(ESP32) || defined(ARDUINO_ARCH_ESP32) || defined(ARDUINO_ARCH_SAMD)
#error "Select Nano 33 BLE or Nano 33 BLE Sense in Arduino IDE."
#endif

#define REPLAY_BOARD 2
#include "model_data.h"
#include "e2e_data.h"
#include "ra_pipeline.h"
#include "replay.h"

void setup() { csi_test::begin(); }
void loop() { csi_test::poll(); }
