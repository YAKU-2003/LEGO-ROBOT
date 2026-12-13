// LLM Matrix - the UNO Q's microcontroller side of the ME193 LLM agent.
//
// The agent (agent.py, on the board's Linux side) renders text/icons into an 8 x 13
// frame and calls the Bridge method "frame" with a 104-character string, row by row:
// '0' = LED off, '1'..'7' = brightness. Scrolling is done by the agent sending frames.
//
//   Bridge "frame"  (String px) -> draw it          returns true
//   Bridge "clear"  ()          -> all LEDs off     returns true

#include <Arduino_LED_Matrix.h>
#include <Arduino_RouterBridge.h>

const int ROWS = 8;
const int COLS = 13;

Arduino_LED_Matrix matrix;
uint8_t buf[ROWS * COLS];

bool frame(String px) {
  for (int i = 0; i < ROWS * COLS; i++) {
    char c = (i < (int)px.length()) ? px[i] : '0';
    buf[i] = (c >= '0' && c <= '7') ? (uint8_t)(c - '0') : 0;
  }
  matrix.draw(buf);
  return true;
}

bool clear_matrix() {
  matrix.clear();
  return true;
}

void setup() {
  matrix.begin();
  matrix.setGrayscaleBits(3);  // values 0..7
  matrix.clear();

  Bridge.begin();
  Bridge.provide("frame", frame);
  Bridge.provide("clear", clear_matrix);

  // boot marker: a dot in each corner until the agent draws something
  for (int i = 0; i < ROWS * COLS; i++) buf[i] = 0;
  buf[0] = buf[COLS - 1] = buf[(ROWS - 1) * COLS] = buf[ROWS * COLS - 1] = 7;
  matrix.draw(buf);
}

void loop() {
  delay(50);
}
