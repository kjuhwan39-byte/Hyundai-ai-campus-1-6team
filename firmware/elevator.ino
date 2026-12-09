// elevator.ino - 층 이동 + 문 서보 + PIN1 층 감지 + 비상 정지 (ESP32 Dev Module, core 3.x)
// 시리얼 115200, Newline
// 1~5 해당 층, u/d 한 층, s 정지, m<속도> 수동 / r l 문 수동 / c 센서값, f 현재 층
// w 비상: 다음 층 정지 + 문 열림 + LED 깜박임 + 조작 잠금 / e 비상 해제
// 층 감지: onFloor(층 위치 여부) 가 false -> true 로 바뀌는 순간 = 다음 층 도착
// 필요 라이브러리: Adafruit NeoPixel
#include <Adafruit_NeoPixel.h>

#define MOTOR_A_IN1 13
#define MOTOR_A_IN2 16
#define PIN_SERVO   18
#define PIN1        32
#define PIN_LED     23
#define LED_COUNT   25

const int UP_SPEED = 850;
const int DOWN_SPEED = -350;
const int STOP_TH = 500;         // 이 값보다 작으면 층 (2~5층 구멍)
const int FLOOR1_TH = 2000;      // 이 값보다 크면 1층
const int HYST = 300;           // 층 벗어남 판정 여유값 (경계 노이즈 방지, 0이면 여유 없음)
const int MIN_FLOOR = 1, MAX_FLOOR = 5;
const uint32_t MOVE_TIMEOUT_MS = 10000;
const uint32_t HOME_TIMEOUT_MS = 30000;
const uint32_t RUN_TIMEOUT_MS = 1000;
const uint32_t DOOR_OPEN_MS = 3000;
const uint32_t BLINK_MS = 300;   // 비상 LED 깜박임 주기
const int MOTOR_FREQ = 500, MOTOR_RES = 10;

Adafruit_NeoPixel strip(LED_COUNT, PIN_LED, NEO_GRB + NEO_KHZ800);

int currentSpeed = 0;
uint32_t lastCmdMs = 0;
int floorNow = 1;
int moveDir = 0;
int targetFloor = 0;
uint32_t moveStartMs = 0;
bool homing = false;
uint32_t homeStartMs = 0;

// ===== 층 감지 상태 =====
bool onFloor = true;   // true: 1~5층 중 한 곳 위치 / false: 층 사이

// 층 안으로 들어왔는가 (true 로 바꾸는 조건)
bool enteredFloor(int v) { return v < STOP_TH || v > FLOOR1_TH; }
// 층을 벗어났는가 (false 로 바꾸는 조건, HYST 만큼 확실히 벗어나야 함)
bool leftFloor(int v)    { return v > STOP_TH + HYST && v < FLOOR1_TH - HYST; }

// ===== 비상 =====
bool emergency = false;      // w 눌림 (해제 전까지 잠금)
bool emergencyOpen = false;  // 층에 도착해서 문 열린 상태
bool ledOn = false;
uint32_t lastBlinkMs = 0;

void motorWrite(int speed) {
  speed = constrain(speed, -1023, 1023);
  ledcWrite(MOTOR_A_IN1, speed > 0 ? speed : 0);
  ledcWrite(MOTOR_A_IN2, speed < 0 ? -speed : 0);
  if (speed != currentSpeed) Serial.printf("motor -> %d\n", speed);
  currentSpeed = speed;
}
void motorStop() { motorWrite(0); moveDir = 0; }

// ===== 문 서보 =====
const int SERVO_BITS = 14;
const int SERVO_MAX_DUTY = (1 << SERVO_BITS) - 1;
const int DOOR_CLOSED = 0, DOOR_OPEN = 180;
int servoDeg = DOOR_CLOSED;
bool doorTimer = false;
uint32_t doorOpenedMs = 0;

void servo_write_us(int us) { ledcWrite(PIN_SERVO, (long)us * SERVO_MAX_DUTY / 20000); }
void servo_write_deg(int deg) {
  deg = constrain(deg, 0, 180);
  servo_write_us(500 + deg * 2000 / 180);
}
void setDoor(int deg) {
  servoDeg = deg;
  servo_write_deg(deg);
  Serial.printf("door -> %d deg\n", deg);
}
void openDoorTimed() {
  setDoor(DOOR_OPEN);
  doorTimer = true;
  doorOpenedMs = millis();
}
void updateDoor() {
  if (doorTimer && millis() - doorOpenedMs >= DOOR_OPEN_MS) {
    doorTimer = false;
    setDoor(DOOR_CLOSED);
  }
}

// ===== LED =====
void ledAll(uint32_t color) {
  for (int i = 0; i < LED_COUNT; i++) strip.setPixelColor(i, color);
  strip.show();
}
void updateBlink() {
  if (!emergencyOpen) return;
  if (millis() - lastBlinkMs >= BLINK_MS) {
    lastBlinkMs = millis();
    ledOn = !ledOn;
    ledAll(ledOn ? strip.Color(255, 0, 0) : 0);
  }
}

void enterEmergencyOpen() {      // 층에 멈춘 상태에서 호출
  emergencyOpen = true;
  doorTimer = false;             // 자동 닫힘 안 함
  setDoor(DOOR_OPEN);
  Serial.printf("EMERGENCY at floor %d: door open, press e to release\n", floorNow);
}

void triggerEmergency() {
  if (emergency) { Serial.println("# already emergency"); return; }
  emergency = true;
  Serial.println("EMERGENCY triggered");
  if (homing) return;                          // 1층 도착하면 처리
  if (moveDir != 0) {
    targetFloor = constrain(floorNow + moveDir, MIN_FLOOR, MAX_FLOOR);  // 가던 방향 다음 층
    Serial.printf("emergency stop at next floor %d\n", targetFloor);
  } else {
    motorStop();                               // 수동 속도 중이었으면 정지
    enterEmergencyOpen();
  }
}

void releaseEmergency() {
  if (!emergency) { Serial.println("# no emergency"); return; }
  if (!emergencyOpen) { Serial.println("# wait, still moving to floor"); return; }
  emergency = false;
  emergencyOpen = false;
  ledAll(0);
  setDoor(DOOR_CLOSED);
  Serial.println("emergency released");
}

void startMove(int dir) {
  if (moveDir != 0) { Serial.println("# already moving"); return; }
  if (servoDeg != DOOR_CLOSED) { Serial.println("# door open, wait"); return; }
  if (dir > 0 && floorNow >= MAX_FLOOR) { Serial.println("# blocked: top floor"); return; }
  if (dir < 0 && floorNow <= MIN_FLOOR) { Serial.println("# blocked: 1st floor"); return; }
  onFloor = !leftFloor(analogRead(PIN1));      // 층 사이가 확실할 때만 false (구멍 가장자리면 층으로 봄)
  moveDir = dir;
  moveStartMs = millis();
  motorWrite(dir > 0 ? UP_SPEED : DOWN_SPEED);
}

void gotoFloor(int t) {
  if (t < MIN_FLOOR || t > MAX_FLOOR) { Serial.println("# error: floor 1~5 only"); return; }
  if (moveDir != 0) { Serial.println("# already moving"); return; }
  if (servoDeg != DOOR_CLOSED) { Serial.println("# door open, wait"); return; }
  if (t == floorNow) { Serial.printf("already at %d\n", t); return; }
  targetFloor = t;
  Serial.printf("goto %d\n", t);
  startMove(t > floorNow ? +1 : -1);
}

void updateHoming() {
  if (!homing) return;
  int v = analogRead(PIN1);
  bool done = v > FLOOR1_TH;
  if (done || millis() - homeStartMs > HOME_TIMEOUT_MS) {
    motorStop();
    homing = false;
    floorNow = 1;
    onFloor = !leftFloor(v);
    if (done) Serial.printf("homed: floor 1 (pin1=%d)\n", v);
    else Serial.println("# home timeout stop (1층 못 찾음, 1층으로 가정)");
    if (emergency) enterEmergencyOpen();
  }
}

void updateMove() {
  if (moveDir == 0 || homing) return;
  if (millis() - moveStartMs > MOVE_TIMEOUT_MS) {
    motorStop();
    targetFloor = 0;
    Serial.println("# move timeout stop");
    if (emergency) enterEmergencyOpen();       // 못 찾아도 그 자리에서 문 열기
    return;
  }

  int v = analogRead(PIN1);

  // 1) 층 위에 있는 동안: 벗어나는 순간만 확인 (true -> false)
  if (onFloor) {
    if (leftFloor(v)) {
      onFloor = false;
      Serial.printf("left floor %d (pin1=%d)\n", floorNow, v);
    }
    return;
  }

  // 2) 층 사이에 있는 동안: 다시 들어오는 순간 = 다음 층 도착 (false -> true)
  if (!enteredFloor(v)) return;
  onFloor = true;

  int dir = moveDir;
  motorStop();
  floorNow = (v > FLOOR1_TH) ? 1 : constrain(floorNow + dir, MIN_FLOOR, MAX_FLOOR);
  Serial.printf("floor -> %d (pin1=%d)\n", floorNow, v);

  if (emergency) {
    targetFloor = 0;
    enterEmergencyOpen();
  } else if (targetFloor != 0 && targetFloor != floorNow) {
    startMove(targetFloor > floorNow ? +1 : -1);
  } else {
    targetFloor = 0;
    Serial.printf("arrived %d\n", floorNow);
    openDoorTimed();
  }
}

bool isNumber(const String& s) {
  int i = (s[0] == '-') ? 1 : 0;
  if (i >= (int)s.length()) return false;
  for (; i < (int)s.length(); i++) if (!isDigit(s[i])) return false;
  return true;
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(20);
  delay(500);
  ledcAttach(MOTOR_A_IN1, MOTOR_FREQ, MOTOR_RES);
  ledcAttach(MOTOR_A_IN2, MOTOR_FREQ, MOTOR_RES);
  ledcAttach(PIN_SERVO, 50, SERVO_BITS);
  pinMode(PIN1, INPUT);
  strip.begin();
  strip.setBrightness(80);
  ledAll(0);
  motorStop();
  setDoor(DOOR_CLOSED);

  int v = analogRead(PIN1);
  if (v > FLOOR1_TH) {
    onFloor = true;
    Serial.printf("floor -> 1 (start, pin1=%d)\n", v);
  } else {
    Serial.printf("# not at floor 1 (pin1=%d), homing down...\n", v);
    homing = true;
    homeStartMs = millis();
    motorWrite(DOWN_SPEED);
  }
  Serial.println("commands: 1~5 u d s m<speed> | l r | c f | w e");
}

void loop() {
  if (Serial.available()) {
    String s = Serial.readStringUntil('\n');
    s.trim();
    if (s.length()) {
      if (s == "w") triggerEmergency();
      else if (s == "e") releaseEmergency();
      else if (s == "c") Serial.printf("pin1 analog=%d onFloor=%d\n", analogRead(PIN1), onFloor);
      else if (s == "f") Serial.printf("floor = %d\n", floorNow);
      else if (emergency) Serial.println("# EMERGENCY locked (e to release)");
      else if (homing && s != "s") Serial.println("# homing...");
      else if (s == "s") { homing = false; targetFloor = 0; motorStop(); Serial.println("# stop"); }
      else if (s == "u") { targetFloor = 0; startMove(+1); }
      else if (s == "d") { targetFloor = 0; startMove(-1); }
      else if (isNumber(s)) gotoFloor(s.toInt());
      else if (s[0] == 'm' && isNumber(s.substring(1))) {
        targetFloor = 0; moveDir = 0;
        motorWrite(s.substring(1).toInt());
        lastCmdMs = millis();
      }
      else if (s == "r" || s == "l") {
        if (moveDir != 0) Serial.println("# moving, door locked");
        else if (s == "r" && servoDeg >= DOOR_OPEN) Serial.println("# blocked: servo at 180");
        else if (s == "l" && servoDeg <= DOOR_CLOSED) Serial.println("# blocked: servo at 0");
        else { doorTimer = false; setDoor(s == "r" ? DOOR_OPEN : DOOR_CLOSED); }
      }
      else Serial.println("# unknown");
    }
  }
  updateHoming();
  updateMove();
  updateDoor();
  updateBlink();
  if (!homing && moveDir == 0 && currentSpeed != 0 && millis() - lastCmdMs > RUN_TIMEOUT_MS) {
    motorStop();
    Serial.println("# timeout stop");
  }
}