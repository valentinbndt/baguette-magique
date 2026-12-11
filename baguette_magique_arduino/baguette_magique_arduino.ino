#include <Wire.h>

const uint8_t MPU = 0x68;
const uint32_t PERIOD_US = 10000;  // 100 Hz
char mode = 'a';                   // 'a' = accel, 'g' = gyro, 't' = tout

void writeReg(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

void setup() {
  Serial.begin(115200);
  while (!Serial) {}
  delay(500);

  Wire.begin(5, 6);                // SDA = D4, SCL = D5
  Wire.setClock(400000);

  writeReg(0x6B, 0x00);            // réveil
  delay(100);
  writeReg(0x1A, 0x03);            // filtre gyro ~41 Hz
  writeReg(0x1B, 0x10);            // gyro ±1000 °/s
  writeReg(0x1C, 0x10);            // accel ±8 g
  writeReg(0x1D, 0x03);            // filtre accel ~45 Hz (MPU6500)
}

void loop() {
  static uint32_t next = micros();

  // Changer de mode en envoyant a, g ou t
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 'a' || c == 'g' || c == 't') mode = c;
  }

  if ((int32_t)(micros() - next) < 0) return;
  next += PERIOD_US;

  Wire.beginTransmission(MPU);
  Wire.write(0x3B);
  Wire.endTransmission(false);
  Wire.requestFrom(MPU, (uint8_t)14);

  int16_t r[7];
  for (int k = 0; k < 7; k++) r[k] = (Wire.read() << 8) | Wire.read();

  float ax = r[0] / 4096.0, ay = r[1] / 4096.0, az = r[2] / 4096.0;  // g
  float gx = r[4] / 32.8,   gy = r[5] / 32.8,   gz = r[6] / 32.8;    // °/s

  if (mode == 'a') {
    Serial.printf("ax:%.3f,ay:%.3f,az:%.3f\n", ax, ay, az);
  } else if (mode == 'g') {
    Serial.printf("gx:%.1f,gy:%.1f,gz:%.1f\n", gx, gy, gz);
  } else {
    // accel ×100 pour qu'elle reste visible à côté du gyro
    Serial.printf("ax_x100:%.1f,ay_x100:%.1f,az_x100:%.1f,gx:%.1f,gy:%.1f,gz:%.1f\n",
                  ax * 100, ay * 100, az * 100, gx, gy, gz);
  }
}