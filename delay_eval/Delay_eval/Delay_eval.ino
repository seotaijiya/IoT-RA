#include "Arduino.h"
#include "model_data.h" 
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "esp_psram.h"

// 모델 구조 정의
#define NUM_USER 30
#define NUM_CHANNEL 10
// <<< 1. 테스트할 랜덤 샘플의 수를 정의합니다.
#define NUM_TEST_SAMPLES 5000

// --- TFLite 관련 변수 (이전과 동일) ---
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output_probs = nullptr;
TfLiteTensor* output_powers = nullptr;

constexpr int kTensorArenaSize = 100 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

// 필요한 만큼 넉넉하게 텐서 아레나 크기를 설정합니다.
//constexpr int kTensorArenaSize = 52 * 1024; // 예: 150KB
// 배열 선언 앞에 'EXT_RAM_ATTR'을 붙여 PSRAM에 할당하도록 지시합니다.
//uint8_t tensor_arena[kTensorArenaSize];



void setup() {
  // ... (setup 함수는 이전 코드와 100% 동일합니다) ...
  Serial.begin(115200);
  tflite::InitializeTarget();


  model = tflite::GetModel(model_float32_8_30_student_only_tflite);
  //model = tflite::GetModel(model_float32_tflite); 
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    MicroPrintf("Model schema version not supported");
    return;
  }

  static tflite::MicroMutableOpResolver<10> op_resolver;
  op_resolver.AddFullyConnected();
  op_resolver.AddReshape();
  op_resolver.AddSoftmax();
  op_resolver.AddLogistic();
  op_resolver.AddAdd();

  static tflite::MicroInterpreter static_interpreter(
      model, op_resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    MicroPrintf("AllocateTensors() failed");
    return;
  }

  input = interpreter->input(0);
  
  TfLiteTensor* output0 = interpreter->output(0);
  TfLiteTensor* output1 = interpreter->output(1);
  if (output0->dims->size == 3 && output1->dims->size == 2) {
    output_probs = output0;
    output_powers = output1;
  } else if (output1->dims->size == 3 && output0->dims->size == 2) {
    output_probs = output1;
    output_powers = output0;
  } else {
    MicroPrintf("Error: Output tensor dimensions do not match expected shapes.");
    return;
  }
  
  MicroPrintf("Model loaded successfully. Starting performance analysis with random data...");
  run_performance_analysis();
}

void loop() {
  // 반복 없음
}

void run_performance_analysis() {
  long total_preprocessing_time = 0;
  long total_inference_time = 0;
  long total_postprocessing_time = 0;

  MicroPrintf("\n--- Running Inference on %d Randomly Generated Samples ---", NUM_TEST_SAMPLES);
  // CSV 헤더는 후처리 성능에 영향을 줄 수 있으므로, 원한다면 주석 처리
  // Serial.println("Sample,User,Power,Prob_Ch0,Prob_Ch1,Prob_Ch2,Prob_Ch3,Prob_Ch4");

  // <<< 2. BATCH_SIZE 대신 NUM_TEST_SAMPLES 만큼 반복합니다.
  for (int i = 0; i < NUM_TEST_SAMPLES; i++) {
    // --- 전처리(Preprocessing): 랜덤 데이터 생성 ---
    long prep_start_time = micros();
    int input_index = 0;
    for (int c = 0; c < NUM_CHANNEL; c++) {
      for (int h = 0; h < (NUM_USER + 1); h++) {
        for (int w = 0; w < (NUM_USER + 1); w++) {
          // <<< 3. test_data.h 대신 랜덤 float 값을 생성합니다.
          // 정규화된 데이터는 보통 -3.0 ~ 3.0 범위에 있으므로, 이와 유사하게 생성합니다.
          float random_value = random(-300, 300) / 100.0f;
          input->data.f[input_index++] = random_value;
        }
      }
    }
    long prep_end_time = micros();
    total_preprocessing_time += (prep_end_time - prep_start_time);

    // --- 추론(Inference) ---
    long inference_start_time = micros();
    if (interpreter->Invoke() != kTfLiteOk) {
      MicroPrintf("Invoke failed on sample %d!", i);
      return;
    }
    long inference_end_time = micros();
    total_inference_time += (inference_end_time - inference_start_time);

    // --- 후처리(Post-processing) ---
    long post_start_time = micros();
    // 후처리 로직은 그대로 유지. 단, 정확성 검증은 불가.
    // 성능 측정 시에는 Serial 출력을 최소화하는 것이 좋으므로,
    // 필요 없다면 아래 for 루프를 주석 처리할 수도 있습니다.
    for (int user = 0; user < NUM_USER; user++) {
      float power = output_powers->data.f[user];
      // Serial.printf("%d,%d,%.4f", i, user, power); // 성능 측정 시 주석 처리 가능
      for (int chan = 0; chan < NUM_CHANNEL; chan++) {
        int prob_index = user * NUM_CHANNEL + chan;
        float prob = output_probs->data.f[prob_index];
        // Serial.printf(",%.4f", prob); // 성능 측정 시 주석 처리 가능
      }
      // Serial.println(); // 성능 측정 시 주석 처리 가능
    }
    long post_end_time = micros();
    total_postprocessing_time += (post_end_time - post_start_time);
  }

  // --- 최종 성능 요약 보고서 (이전과 동일) ---
  MicroPrintf("\n--- Delay Performance Analysis Result ---");
  MicroPrintf("Total samples processed: %d", NUM_TEST_SAMPLES);
  
  float avg_prep_ms = (float)total_preprocessing_time / NUM_TEST_SAMPLES / 1000.0;
  float avg_inference_ms = (float)total_inference_time / NUM_TEST_SAMPLES / 1000.0;
  float avg_post_ms = (float)total_postprocessing_time / NUM_TEST_SAMPLES / 1000.0;
  float total_latency_ms = avg_prep_ms + avg_inference_ms + avg_post_ms;

  MicroPrintf(" - Average Pre-processing Time : %.3f ms", avg_prep_ms);
  MicroPrintf(" - Average Inference Time      : %.3f ms", avg_inference_ms);
  MicroPrintf(" - Average Post-processing Time: %.3f ms", avg_post_ms);
  MicroPrintf("-------------------------------------------");
  MicroPrintf(" -> Average Total Latency per Sample: %.3f ms", total_latency_ms);
  MicroPrintf("===========================================");
}