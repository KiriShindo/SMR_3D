#include <SPI.h>
#include <stdlib.h>   // atof
#include <string.h>   // strtok

// ===== DAC設定 =====
const float VREF = 5.0;          // REF電圧 (5V)
const int   NUM_DAC = 2;
const int   NUM_CHANNELS = 15;   // グローバル ch 0〜14

// DACごとの CS ピン
// DAC1 → CS: 53, DAC2 → CS: 49
const int CS_PINS[NUM_DAC] = {
  53, // DAC1 の CS/LD
  49  // DAC2 の CS/LD
};

// === UI順の定義 ===
// Python側の送信順：
// [L1, C1, R1, L2, C2, R2, L3, C3, R3, L4, C4, R4, L5, C5, R5]
//
// ch の対応は setVoltageGlobal 内のコメント参照
const uint8_t UI_TO_CH[NUM_CHANNELS] = {
  5,   // L1
  4,   // C1
  3,   // R1
  0,   // L2
  1,   // C2
  2,   // R2
  11,  // L3
  10,  // C3
  9,   // R3
  6,   // L4
  7,   // C4
  8,   // R4
  14,  // L5  ← 修正
  13,  // C5
  12   // R5  ← 修正
};

// ===== プロトタイプ宣言 =====
void setVoltageGlobal(uint8_t ch, float v_set, float v_ref = VREF);
void setVoltage_DAC(uint8_t dacIndex, uint8_t localCh, float v_set, float v_ref = VREF);
void ltc1660_write(uint8_t dacIndex, uint8_t localCh, uint16_t code10);
void setAllZero();

// ===== セットアップ =====
void setup() {
  Serial.begin(9600);
  Serial.setTimeout(50); // 受信待ち上限(ミリ秒)

  SPI.begin();

  // CSピン初期化
  for (int i = 0; i < NUM_DAC; ++i) {
    pinMode(CS_PINS[i], OUTPUT);
    digitalWrite(CS_PINS[i], HIGH); // 非選択状態
  }

  // MOSI/SCK も安定させておく
  pinMode(51, OUTPUT);  // MOSI
  pinMode(52, OUTPUT);  // SCK
  digitalWrite(51, LOW);
  digitalWrite(52, LOW);

  // 全チャンネル 0V からスタート
  setAllZero();

  // Python側が待っている合図
  Serial.println("READY");
}

// ===== メインループ =====
void loop() {
  if (Serial.available() > 0) {
    String line = Serial.readStringUntil('\n');
    line.trim();

    if (line.startsWith("VOLT ")) {
      String params = line.substring(5);  // "x.x,x.x,..."

      char buf[160];
      params.toCharArray(buf, sizeof(buf));
      char* token = strtok(buf, ",");
      uint8_t idx = 0;

      // 受信した電圧を UI順 idx=0..NUM_CHANNELS-1 で読みつつ、
      // 実際には UI_TO_CH[idx] に対応する ch に流す
      while (token != NULL && idx < NUM_CHANNELS) {
        float v = atof(token);
        if (v < 0.0f)  v = 0.0f;
        if (v > VREF)  v = VREF;

        uint8_t ch = UI_TO_CH[idx];
        setVoltageGlobal(ch, v);

        idx++;
        token = strtok(NULL, ",");
      }

      // 足りない分があれば残りを 0V に
      for (; idx < NUM_CHANNELS; idx++) {
        uint8_t ch = UI_TO_CH[idx];
        setVoltageGlobal(ch, 0.0f);
      }

      Serial.println("APPLIED");
    }
    else if (line == "q") {
      // 全ゼロにして終了フラグ用にも使える
      setAllZero();
      Serial.println("APPLIED");
    }
  }
}

// ===== 便利関数：全チャンネル 0V =====
void setAllZero() {
  for (uint8_t ch = 0; ch < NUM_CHANNELS; ++ch) {
    setVoltageGlobal(ch, 0.0f);
  }
}

// ===== グローバルch → (DAC, localCh) への割り当て =====
//
//   ch0  → DAC1 A (localCh=0)
//   ch1  → DAC1 B (1)
//   ch2  → DAC1 C (2)
//   ch3  → DAC1 H (7)
//   ch4  → DAC1 G (6)
//   ch5  → DAC1 F (5)
//   ch6  → DAC2 A (0)
//   ch7  → DAC2 B (1)
//   ch8  → DAC2 C (2)
//   ch9  → DAC2 H (7)
//   ch10 → DAC2 G (6)
//   ch11 → DAC2 F (5)
//   ch12 → DAC1 D (3)  // どちらを R5/L5 にするかは UI_TO_CH 側で決める
//   ch13 → DAC1 E (4)  // C5
//   ch14 → DAC2 D (3)
void setVoltageGlobal(uint8_t ch, float v_set, float v_ref) {
  uint8_t dacIndex;
  uint8_t localCh;

  switch (ch) {
    case 0:  dacIndex = 0; localCh = 0; break; // DAC1 A
    case 1:  dacIndex = 0; localCh = 1; break; // DAC1 B
    case 2:  dacIndex = 0; localCh = 2; break; // DAC1 C
    case 3:  dacIndex = 0; localCh = 7; break; // DAC1 H
    case 4:  dacIndex = 0; localCh = 6; break; // DAC1 G
    case 5:  dacIndex = 0; localCh = 5; break; // DAC1 F
    case 6:  dacIndex = 1; localCh = 0; break; // DAC2 A
    case 7:  dacIndex = 1; localCh = 1; break; // DAC2 B
    case 8:  dacIndex = 1; localCh = 2; break; // DAC2 C
    case 9:  dacIndex = 1; localCh = 7; break; // DAC2 H
    case 10: dacIndex = 1; localCh = 6; break; // DAC2 G
    case 11: dacIndex = 1; localCh = 5; break; // DAC2 F
    case 12: dacIndex = 0; localCh = 3; break; // DAC1 D
    case 13: dacIndex = 0; localCh = 4; break; // DAC1 E
    case 14: dacIndex = 1; localCh = 3; break; // DAC2 D
    default:
      return; // 範囲外は無視
  }

  if (v_set < 0.0f)  v_set = 0.0f;
  if (v_set > v_ref) v_set = v_ref;

  // Vout ≒ Vref * code / 1023 (10bit)
  uint16_t code = (uint16_t)(v_set / v_ref * 1023.0f + 0.5f);
  ltc1660_write(dacIndex, localCh, code);
}

// ===== LTC1660 へ16bitワードを書き込む =====
void ltc1660_write(uint8_t dacIndex, uint8_t localCh, uint16_t code10) {
  if (dacIndex >= NUM_DAC) return;
  if (localCh > 7) return;

  code10 &= 0x03FF; // 10bit

  uint8_t addr = (localCh & 0x07) + 1;  // 1〜8
  uint16_t word = ((uint16_t)addr << 12) | (code10 << 2);

  digitalWrite(CS_PINS[dacIndex], LOW);
  SPI.beginTransaction(SPISettings(1000000, MSBFIRST, SPI_MODE0));
  SPI.transfer(highByte(word));
  SPI.transfer(lowByte(word));
  SPI.endTransaction();
  digitalWrite(CS_PINS[dacIndex], HIGH);
}
