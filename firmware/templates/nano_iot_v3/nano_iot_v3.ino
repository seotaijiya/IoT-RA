// H32 INT8 wired replay. Open only this sketch, then close the monitor.
#include <Arduino.h>
#if !defined(ARDUINO_ARCH_SAMD) || !defined(ARDUINO_SAMD_NANO_33_IOT)
#error "Select Arduino Nano 33 IoT under Arduino SAMD Boards."
#endif
#include <Chirale_TensorFlowLite.h>
#define REPLAY_BOARD 3
#include "model_data.h"
#include "e2e_data.h"
#include "ra_pipeline.h"
#include "student_int8.h"
#include "replay.h"

void setup() { csi_test::begin(); }
void loop() { csi_test::poll(); }
