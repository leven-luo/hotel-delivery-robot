// Tray gravity feedforward for the hotel delivery robot (ESP32-S3, Arduino core 3.x / 4.x).
//
// Hardware: ESP32-S3-N16R8 dev board, MPU6050-family IMU on the chassis (I2C), two DS3218 servos
// (outer frame = pitch, inner tray = roll), servos on their own 6-6.8 V supply with a common ground.
//
// What it does (same law as DeliverySim.feedforward_command in sim/delivery.py):
//   The accelerometer on the chassis measures the specific force f = a - g in the chassis frame.
//   The cup feels pseudo-gravity g - a = -f, so the tray normal should point along f:
//       pitch = atan2(f_x, f_z),  roll = atan2(f_y, f_z)
//   Because f is measured in the chassis frame, chassis tilt (ramps, squat, body roll) is
//   included automatically. Commands are clamped to +-15 deg and rate limited, as in the sim.
//
// Modes (toggle with the BOOT button, or over serial):
//   FIXED        tray held at its trim position (experiment 1 baseline), RGB red
//   FEEDFORWARD  tray follows the law above, RGB green
//   No IMU found: tray held fixed, RGB blinks blue.
//
// Serial commands (115200 baud, one character):
//   f fixed   g feedforward   c recalibrate IMU (keep the robot still and level)
//   l toggle CSV log (50 Hz: t_ms,mode,fx,fy,fz,pitch_cmd_deg,roll_cmd_deg)
//   s print status

#include <Arduino.h>
#include <Wire.h>
#include <math.h>

// ---------------------------------------------------------------- wiring
constexpr int PIN_SDA = 8;
constexpr int PIN_SCL = 9;
constexpr int PIN_SERVO_PITCH = 4;   // outer frame, rotates about the chassis y axis
constexpr int PIN_SERVO_ROLL = 5;    // inner tray, rotates about the chassis x axis
constexpr int PIN_BUTTON = 0;        // on-board BOOT button (fine to use after boot)

// ---------------------------------------------------------------- IMU mounting
// Chassis frame: x forward, y left, z up. Map the IMU axes onto it here.
// Check with the 'l' log: level and still -> fz ~ +1 g; nose up or accelerating forward -> fx > 0;
// left side up -> fy > 0. Fix the mapping/signs below until all three hold.
constexpr int IMU_AXIS_X = 0, IMU_AXIS_Y = 1, IMU_AXIS_Z = 2;   // which IMU axis is chassis x/y/z
constexpr float IMU_SIGN_X = 1.0f, IMU_SIGN_Y = 1.0f, IMU_SIGN_Z = 1.0f;

// ---------------------------------------------------------------- servos
constexpr float SERVO_RANGE_DEG = 270.0f;   // DS3218 comes as 180 or 270 deg: set to yours
constexpr float SERVO_MIN_US = 500.0f, SERVO_MAX_US = 2500.0f;
constexpr float SERVO_SIGN_PITCH = 1.0f;    // flip if the tray tilts the wrong way
constexpr float SERVO_SIGN_ROLL = 1.0f;
float trimPitchDeg = 0.0f;                  // servo angle (deg from centre) at which the tray is level
float trimRollDeg = 0.0f;

// ---------------------------------------------------------------- control
constexpr float LOOP_HZ = 200.0f;           // inner loop rate, as in the simulator (PHYS_DT = 5 ms)
constexpr float MAX_TILT_DEG = 15.0f;       // tray limit, as in the simulator
constexpr float MAX_RATE_DEG_S = 300.0f;    // command rate limit (DS3218 ~ 400 deg/s unloaded)
constexpr float ACC_CUTOFF_HZ = 8.0f;       // low-pass on the accelerometer (vibration)
constexpr float LOG_HZ = 50.0f;

// ---------------------------------------------------------------- state
enum Mode { FIXED = 0, FEEDFORWARD = 1 };
Mode mode = FIXED;
bool imuOk = false, logging = false;
uint8_t imuAddr = 0x68;
float bias[3] = {0, 0, 0};                  // accelerometer bias in g (chassis frame)
float f[3] = {0, 0, 1};                     // filtered specific force in g (chassis frame)
float cmdPitch = 0, cmdRoll = 0;            // tray angle commands, deg (after limits)
uint32_t lastLoopUs = 0, lastLogMs = 0;

// ---------------------------------------------------------------- IMU (MPU6050 / 6500 / 9250 family)
bool i2cWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(imuAddr);
  Wire.write(reg);
  Wire.write(val);
  return Wire.endTransmission() == 0;
}

bool i2cRead(uint8_t reg, uint8_t* buf, size_t n) {
  Wire.beginTransmission(imuAddr);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(imuAddr, (uint8_t)n) != n) return false;
  for (size_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

bool imuInit() {
  for (uint8_t addr : {0x68, 0x69}) {
    imuAddr = addr;
    uint8_t who = 0;
    if (!i2cRead(0x75, &who, 1)) continue;   // WHO_AM_I
    Serial.printf("IMU at 0x%02X, WHO_AM_I = 0x%02X\n", addr, who);
    i2cWrite(0x6B, 0x80);                    // reset
    delay(100);
    i2cWrite(0x6B, 0x01);                    // wake, PLL clock
    i2cWrite(0x1A, 0x03);                    // DLPF ~44 Hz
    i2cWrite(0x19, 0x04);                    // 1 kHz / (1 + 4) = 200 Hz sample rate
    i2cWrite(0x1C, 0x08);                    // accel +-4 g (8192 LSB/g)
    delay(50);
    return true;
  }
  return false;
}

// Raw acceleration mapped to the chassis frame, in g, bias not removed.
bool imuReadAccel(float out[3]) {
  uint8_t b[6];
  if (!i2cRead(0x3B, b, 6)) return false;
  float raw[3];
  for (int i = 0; i < 3; i++) raw[i] = (int16_t)((b[2 * i] << 8) | b[2 * i + 1]) / 8192.0f;
  out[0] = IMU_SIGN_X * raw[IMU_AXIS_X];
  out[1] = IMU_SIGN_Y * raw[IMU_AXIS_Y];
  out[2] = IMU_SIGN_Z * raw[IMU_AXIS_Z];
  return true;
}

// Average 1 s at rest; assume the chassis is level, so the reading should be (0, 0, 1 g).
bool calibrate() {
  if (!imuOk) return false;
  Serial.println("Calibrating: keep the robot still and level...");
  float sum[3] = {0, 0, 0}, a[3];
  int n = 0;
  for (int i = 0; i < 200; i++) {
    if (imuReadAccel(a)) {
      for (int k = 0; k < 3; k++) sum[k] += a[k];
      n++;
    }
    delay(5);
  }
  if (n < 100) {
    Serial.println("Calibration failed: IMU reads dropped");
    return false;
  }
  bias[0] = sum[0] / n;
  bias[1] = sum[1] / n;
  bias[2] = sum[2] / n - 1.0f;
  f[0] = 0; f[1] = 0; f[2] = 1;
  Serial.printf("Bias (g): %.4f %.4f %.4f  (|z| near 1 means the axis mapping is right)\n",
                bias[0], bias[1], bias[2] + 1.0f);
  return true;
}

// ---------------------------------------------------------------- servos
void servoWriteDeg(int pin, float degFromCentre) {
  float us = 0.5f * (SERVO_MIN_US + SERVO_MAX_US) +
             degFromCentre * (SERVO_MAX_US - SERVO_MIN_US) / SERVO_RANGE_DEG;
  us = constrain(us, SERVO_MIN_US, SERVO_MAX_US);
  // 50 Hz, 14-bit: 20000 us period -> 16384 counts
  ledcWrite(pin, (uint32_t)(us * 16384.0f / 20000.0f));
}

void applyTray() {
  servoWriteDeg(PIN_SERVO_PITCH, trimPitchDeg + SERVO_SIGN_PITCH * cmdPitch);
  servoWriteDeg(PIN_SERVO_ROLL, trimRollDeg + SERVO_SIGN_ROLL * cmdRoll);
}

// ---------------------------------------------------------------- UI
void showMode() {
  if (!imuOk) return;  // blinking blue is handled in loop()
  if (mode == FEEDFORWARD) rgbLedWrite(RGB_BUILTIN, 0, 40, 0);
  else rgbLedWrite(RGB_BUILTIN, 40, 0, 0);
  Serial.printf("Mode: %s\n", mode == FEEDFORWARD ? "FEEDFORWARD" : "FIXED");
}

void setMode(Mode m) {
  if (m == FEEDFORWARD && !imuOk) {
    Serial.println("No IMU: staying in FIXED");
    m = FIXED;
  }
  mode = m;
  showMode();
}

void printStatus() {
  Serial.printf("imu=%s mode=%s f=(%.3f, %.3f, %.3f) g  cmd pitch=%.2f roll=%.2f deg  trim=(%.1f, %.1f)\n",
                imuOk ? "ok" : "MISSING", mode == FEEDFORWARD ? "FF" : "FIXED", f[0], f[1], f[2],
                cmdPitch, cmdRoll, trimPitchDeg, trimRollDeg);
}

void handleSerial() {
  while (Serial.available()) {
    char c = Serial.read();
    switch (c) {
      case 'f': setMode(FIXED); break;
      case 'g': setMode(FEEDFORWARD); break;
      case 'c': calibrate(); break;
      case 'l':
        logging = !logging;
        if (logging) Serial.println("t_ms,mode,fx,fy,fz,pitch_cmd_deg,roll_cmd_deg");
        break;
      case 's': printStatus(); break;
      default: break;
    }
  }
}

void handleButton() {
  static bool last = HIGH;
  static uint32_t lastChange = 0;
  bool now = digitalRead(PIN_BUTTON);
  if (now != last && millis() - lastChange > 50) {
    lastChange = millis();
    last = now;
    if (now == LOW) setMode(mode == FIXED ? FEEDFORWARD : FIXED);
  }
}

// ---------------------------------------------------------------- main
void setup() {
  Serial.begin(115200);
  delay(300);
  pinMode(PIN_BUTTON, INPUT_PULLUP);

  ledcAttach(PIN_SERVO_PITCH, 50, 14);
  ledcAttach(PIN_SERVO_ROLL, 50, 14);
  applyTray();  // tray to trim (level) before anything else

  Wire.begin(PIN_SDA, PIN_SCL, 400000);
  imuOk = imuInit();
  if (imuOk) {
    calibrate();
  } else {
    Serial.printf("No IMU found on SDA=%d SCL=%d: check wiring. Tray held fixed.\n", PIN_SDA, PIN_SCL);
  }
  setMode(FIXED);
  Serial.println("Commands: f fixed | g feedforward | c calibrate | l log | s status. BOOT button toggles mode.");
  lastLoopUs = micros();
}

void loop() {
  const uint32_t periodUs = (uint32_t)(1e6f / LOOP_HZ);
  uint32_t nowUs = micros();
  if (nowUs - lastLoopUs < periodUs) return;
  const float dt = (nowUs - lastLoopUs) * 1e-6f;
  lastLoopUs = nowUs;

  handleSerial();
  handleButton();

  if (!imuOk) {
    static uint32_t lastBlink = 0;
    static bool on = false;
    if (millis() - lastBlink > 400) {
      lastBlink = millis();
      on = !on;
      rgbLedWrite(RGB_BUILTIN, 0, 0, on ? 40 : 0);
    }
  } else {
    float a[3];
    if (imuReadAccel(a)) {
      const float alpha = 1.0f - expf(-2.0f * (float)M_PI * ACC_CUTOFF_HZ * dt);
      for (int k = 0; k < 3; k++) f[k] += alpha * ((a[k] - bias[k]) - f[k]);
    }
  }

  float targetPitch = 0, targetRoll = 0;
  if (mode == FEEDFORWARD && f[2] > 0.3f) {  // ignore nonsense (IMU upside down / free fall)
    targetPitch = atan2f(f[0], f[2]) * 180.0f / (float)M_PI;
    targetRoll = atan2f(f[1], f[2]) * 180.0f / (float)M_PI;
  }
  targetPitch = constrain(targetPitch, -MAX_TILT_DEG, MAX_TILT_DEG);
  targetRoll = constrain(targetRoll, -MAX_TILT_DEG, MAX_TILT_DEG);
  const float step = MAX_RATE_DEG_S * dt;
  cmdPitch += constrain(targetPitch - cmdPitch, -step, step);
  cmdRoll += constrain(targetRoll - cmdRoll, -step, step);
  applyTray();

  if (logging && millis() - lastLogMs >= (uint32_t)(1000.0f / LOG_HZ)) {
    lastLogMs = millis();
    Serial.printf("%lu,%d,%.4f,%.4f,%.4f,%.2f,%.2f\n", (unsigned long)lastLogMs, (int)mode, f[0], f[1], f[2],
                  cmdPitch, cmdRoll);
  }
}
