# Firmware (ESP32-S3)

## `tray_feedforward/`: gravity-feedforward tray (experiment 1 on hardware)

200 Hz loop on an ESP32-S3-N16R8 that reads a chassis-mounted IMU and drives the two tray servos
so the tray normal follows the measured specific force, the same law as
`DeliverySim.feedforward_command` in `sim/delivery.py`:

    pitch = atan2(f_x, f_z),   roll = atan2(f_y, f_z),   clamped to +-15 deg, rate limited to 300 deg/s

The BOOT button toggles **FIXED** (tray held level relative to the chassis, RGB red) and
**FEEDFORWARD** (RGB green). Blinking blue means no IMU was found.

### Wiring

| Signal | ESP32-S3 pin |
|---|---|
| IMU SDA / SCL (MPU6050 / 6500 / 9250, 3.3 V) | GPIO 8 / GPIO 9 |
| Pitch servo signal (outer frame) | GPIO 4 |
| Roll servo signal (inner tray) | GPIO 5 |

- Power the DS3218 servos from their own 6-6.8 V supply (>= 3 A each); never from the board's 5 V pin.
  Tie the servo supply ground to the ESP32 ground.
- Do not use GPIO 35-37 (taken by the octal PSRAM on N16R8) or the strapping pins 0, 3, 45, 46.

### Build and upload

Arduino IDE 2 with the Espressif `esp32` core (3.x or 4.x). Board **ESP32S3 Dev Module**, Flash Size
16MB, PSRAM **OPI PSRAM**, USB CDC On Boot **Enabled**. From a terminal:

    arduino-cli compile --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,CDCOnBoot=cdc" firmware/tray_feedforward
    arduino-cli upload -p /dev/cu.usbmodemXXXX --fqbn "esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,CDCOnBoot=cdc" firmware/tray_feedforward

If the upload cannot connect: hold BOOT, tap RST, release BOOT, upload, then tap RST.

### Bring-up checklist

1. **Servo range**: set `SERVO_RANGE_DEG` to 180 or 270 to match your DS3218 version.
2. **Trim**: with the servos powered and in FIXED mode, adjust `trimPitchDeg` / `trimRollDeg` until the tray is level.
3. **IMU axes**: send `l` over serial (115200) to stream `t_ms,mode,fx,fy,fz,pitch_cmd_deg,roll_cmd_deg`.
   Level and still gives fz ~ +1; nose up or accelerating forward gives fx > 0; left side up gives fy > 0.
   Fix `IMU_AXIS_*` / `IMU_SIGN_*` until all three hold, then send `c` to recalibrate on a level floor.
4. **Servo direction**: in FEEDFORWARD, slowly tilt the whole robot by hand. The tray should stay level
   in the world (it counter-rotates). If one axis makes it worse, flip `SERVO_SIGN_PITCH` / `SERVO_SIGN_ROLL`.
5. **Demo**: same hard-brake run with FIXED vs FEEDFORWARD; log both for comparison with simulation.

Serial commands: `f` fixed, `g` feedforward, `c` recalibrate, `l` toggle CSV log, `s` status.

## Planned

- Policy inference for groups B/C (the speed policy runs on a laptop at 25 Hz; the tray inner loop stays here).
- Logging over Wi-Fi so real runs can be compared with simulation.
