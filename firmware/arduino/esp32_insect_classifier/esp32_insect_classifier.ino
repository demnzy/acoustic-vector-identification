#include <Arduino.h>
#include <MicroTFLite.h>
#include <stdlib.h>
#include "model.h"

constexpr int kTensorArenaSize = 16 * 1024;
alignas(16) uint8_t tensorArena[kTensorArenaSize];

void runBootCheck() {
  for (int i = 0; i < kNumFeatures; i++) {
    float norm = (REF_RAW_INPUT[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];
    if (!ModelSetInput(norm, i)) {
      Serial.printf("Input error at index %d\n", i);
      return;
    }
  }

  unsigned long start_us = micros();
  if (!ModelRunInference()) {
    Serial.println("Boot inference failed");
    return;
  }
  unsigned long elapsed_us = micros() - start_us;

  int best_class = 0;
  float max_logit = -1e9f;
  float max_diff = 0.0f;

  for (int c = 0; c < kNumClasses; c++) {
    float logit = ModelGetOutput(c);
    float diff = fabsf(logit - REF_EXPECTED_LOGITS[c]);
    if (diff > max_diff) max_diff = diff;
    if (logit > max_logit) {
      max_logit = logit;
      best_class = c;
    }
  }

  Serial.printf("Boot check: %s (logit=%.4f, max_diff=%.6f, latency=%lu us)\n",
                SPECIES_NAMES[best_class], max_logit, max_diff, elapsed_us);
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(2000);
  while (!Serial) {
    delay(10);
  }
  delay(300);

  if (!ModelInit(model_data, tensorArena, kTensorArenaSize)) {
    Serial.println("ModelInit failed");
    while (true) {
      delay(1000);
    }
  }

  runBootCheck();
  Serial.println("READY");
}

void loop() {
  if (!Serial.available()) {
    delay(2);
    return;
  }

  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) {
    return;
  }

  float raw[kNumFeatures];
  const char* ptr = line.c_str();
  int count = 0;

  while (count < kNumFeatures && *ptr != '\0') {
    char* end_ptr = nullptr;
    float val = strtof(ptr, &end_ptr);
    if (end_ptr == ptr) break;
    raw[count++] = val;
    ptr = end_ptr;
    if (*ptr == ',') ptr++;
  }

  if (count != kNumFeatures) {
    Serial.printf("ERR,expected_%d_got_%d\n", kNumFeatures, count);
    return;
  }

  for (int i = 0; i < kNumFeatures; i++) {
    float norm = (raw[i] - SCALER_MEAN[i]) / SCALER_SCALE[i];
    if (!ModelSetInput(norm, i)) {
      Serial.println("ERR,set_input_failed");
      return;
    }
  }

  unsigned long start_us = micros();
  if (!ModelRunInference()) {
    Serial.println("ERR,inference_failed");
    return;
  }
  unsigned long elapsed_us = micros() - start_us;

  int pred = 0;
  float best = ModelGetOutput(0);
  for (int c = 1; c < kNumClasses; c++) {
    float logit = ModelGetOutput(c);
    if (logit > best) {
      best = logit;
      pred = c;
    }
  }

  Serial.printf("PRED,%d,%lu", pred, elapsed_us);
  for (int c = 0; c < kNumClasses; c++) {
    Serial.printf(",%.5f", ModelGetOutput(c));
  }
  Serial.println();
}
