// ESP32-WROOM-32 / seed 47 offline TS / H32 / INT8
#include <Arduino.h>
#if !defined(ESP32) && !defined(ARDUINO_ARCH_ESP32)
#error "Select the ESP32 WROOM target used for the previous benchmark."
#endif
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"
#include "e2e_data.h"
#include "ra_pipeline.h"
#include "replay.h"

void setup() { replay::begin(); }
void loop() { replay::poll(); }
