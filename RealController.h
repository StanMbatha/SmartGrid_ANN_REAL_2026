#pragma once
/*
  SMARTGRID-ANN | MEASURED HARDWARE CONTROLLER | 18 NOVEMBER 2026
  --------------------------------------------------------------
  - Actual INA219 voltage/current/power only. No invented scenarios.
  - Actual GPIO27 MOSFET operation, armed + automatic cutoff, ONLY when a
    verified, isolated ~5 V LOAD SUPPLY is physically present.
  - Relay 1/2 switching is LOCKED OUT: prior tests showed unsafe/unreliable
    3.3V->5V triggering and an unpowered LM2596 input.
  - MATLAB load/PV neural networks are used ONLY on 3 successive REAL
    30-minute measurements and verified RTC time. No synthetic live inputs.
  - The ANN models were trained on SYNTHETIC profiles, so predictions using
    real hardware data are preliminary, not validated real-world accuracy.
  - No battery or MPPT control. Never connect battery or PV with this sketch.

  Arduino dependencies (Adafruit): INA219, GFX, SSD1306, RTClib; Wire;
  ESP32 boards package. Pinout: SDA21, SCL22, MOSFET27, relay pins25/26.
*/
#include <Arduino.h>
#include <Wire.h>
#include <math.h>
#include <stdio.h>
#include <Adafruit_INA219.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <RTClib.h>
#include "smartgrid_ann_models.h"

static const uint8_t PIN_MOSFET = 27;
static const uint8_t PIN_RELAY1 = 26;
static const uint8_t PIN_RELAY2 = 25;
static const float MIN_LOAD_BUS_V = 4.50f;
static const float MAX_LOAD_BUS_V = 5.70f;
static const float MAX_SAFE_LOAD_A = 0.45f;
static const unsigned long MAX_LOAD_ON_MS = 5000UL;
static const unsigned long ARM_VALID_MS = 15000UL;

Adafruit_SSD1306 display(128, 64, &Wire, -1);
Adafruit_INA219 inaLoad(0x40), inaSolar(0x41), inaBattery(0x44);
RTC_DS3231 clockRTC;

struct Telemetry {
  bool present;
  float voltageV;
  float currentA;
  float powerW;
  Telemetry():present(false),voltageV(0),currentA(0),powerW(0){}
};
struct HistorySample {
  uint32_t halfHourSlot;
  float watts;
};
struct Forecast {
  bool ready;
  float nextWatts;
  bool outsideTrainingRange;
  Forecast():ready(false),nextWatts(0),outsideTrainingRange(false){}
};

bool displayOK=false, rtcHardwareOK=false, loadSensorOK=false;
bool solarSensorOK=false, batterySensorOK=false;
bool physicalLoadOn=false, loadArmed=false;
unsigned long loadBeganAt=0, armedAt=0, lastSenseAt=0;
unsigned long lastOLEDAt=0, lastReportAt=0, lastEnergyAt=0;
float actualEnergyWh=0.0f;
float selectedTariff = 2.4551f; // MANUAL standard; Homeflex R/kWh, not source meter.
const char* selectedTariffName = "STANDARD";
uint8_t screenPage=0;
String incomingLine="";
Telemetry measuredLoad, measuredSolar, measuredBattery;
HistorySample loadHistory[3], solarHistory[3];
uint8_t countLoad=0, countSolar=0;
Forecast loadForecast, solarForecast;
int32_t lastAttemptedSlot = -1;

void switchLoadOff(const char* message) {
  digitalWrite(PIN_MOSFET, LOW);
  if(physicalLoadOn && message) Serial.println(message);
  physicalLoadOn = false;
  loadArmed = false;
}

Telemetry getActualReading(Adafruit_INA219 &sensor, bool detected) {
  Telemetry r;
  if(!detected) return r;
  float bus = sensor.getBusVoltage_V();
  float shuntmV = sensor.getShuntVoltage_mV();
  float currentmA = sensor.getCurrent_mA();
  if(!isfinite(bus) || !isfinite(shuntmV) || !isfinite(currentmA)) return r;
  if(bus < -0.2f || bus > 26.0f || fabsf(currentmA)>3000.0f) return r;
  // The INA219 bus voltage is measured at VIN-. Adding shunt drop estimates VIN+.
  r.present=true;
  r.voltageV = bus + shuntmV/1000.0f;
  r.currentA = currentmA/1000.0f;
  // Very small current is indistinguishable from sensor offset/noise.
  if(fabsf(r.currentA) < 0.004f) r.currentA=0;
  r.powerW = r.voltageV*r.currentA;
  return r;
}

bool rtcTrusted() {
  if(!rtcHardwareOK) return false;
  if(clockRTC.lostPower()) return false;
  DateTime n=clockRTC.now();
  return n.year()>=2025 && n.year()<=2100;
}

void appendSample(HistorySample (&h)[3], uint8_t &count,
                  uint32_t slot, float measuredW) {
  if(count>=3) {
    h[0]=h[1]; h[1]=h[2]; count=2;
  }
  h[count].halfHourSlot=slot;
  h[count].watts=measuredW;
  count++;
}

Forecast computeOneStep(HistorySample (&h)[3],uint8_t count,
                        const ANNModel &model, bool isSolar) {
  Forecast result;
  if(count!=3) return result;
  if(h[1].halfHourSlot!=h[0].halfHourSlot+1 ||
     h[2].halfHourSlot!=h[1].halfHourSlot+1) return result;
  uint32_t targetSlot=h[2].halfHourSlot+1;
  // Slots are UTC seconds / 1800. Convert to LOCAL time from RTC instead
  // by deriving normalized hour from last RTC wall-clock sample (SAST).
  float timeFraction=(targetSlot%48)/48.0f;
  float features[4]={h[0].watts,h[1].watts,h[2].watts,timeFraction};
  float forecastW=predictANN(model,features);
  if(!isfinite(forecastW)) return result;
  result.ready=true;
  result.nextWatts=fmaxf(0.0f,forecastW);
  if(isSolar) result.nextWatts=fminf(25.0f,result.nextWatts);
  // Load ANN trained mainly on about 10-25 W, hardware may draw 1-2 W.
  float lower = isSolar ? 0.0f : 5.0f;
  float upper = isSolar ? 25.0f : 35.0f;
  for(int k=0;k<3;k++) {
    if(features[k]<lower || features[k]>upper) result.outsideTrainingRange=true;
  }
  return result;
}

void captureIfBoundary() {
  if(!rtcTrusted()) return;
  DateTime now=clockRTC.now();
  // Never pretend that three 5-second samples are three 30-minute readings.
  if((now.minute()%30)!=0 || now.second()>20) return;
  uint32_t slot=now.unixtime()/1800UL;
  if((int32_t)slot==lastAttemptedSlot) return;
  lastAttemptedSlot=(int32_t)slot;
  // Only store real positive measured power. Detecting INA219 over I2C alone
  // does not prove that its VIN+/- are receiving real power.
  bool gotLoad=measuredLoad.present && measuredLoad.voltageV>=4.0f &&
               measuredLoad.powerW>0.05f;
  bool gotSolar=measuredSolar.present && measuredSolar.powerW>0.05f;
  if(gotLoad) appendSample(loadHistory,countLoad,slot,measuredLoad.powerW);
  if(gotSolar) appendSample(solarHistory,countSolar,slot,measuredSolar.powerW);
  loadForecast=computeOneStep(loadHistory,countLoad,loadModel,false);
  solarForecast=computeOneStep(solarHistory,countSolar,solarModel,true);
  Serial.printf("REAL 30-MIN SAMPLE at %02d:%02d | Load=%s | Solar=%s\n",
      now.hour(),now.minute(),gotLoad?"recorded":"no physical power",
      gotSolar?"recorded":"no physical power");
}

void sampleHardware(){
  measuredLoad=getActualReading(inaLoad,loadSensorOK);
  measuredSolar=getActualReading(inaSolar,solarSensorOK);
  measuredBattery=getActualReading(inaBattery,batterySensorOK);
  if(physicalLoadOn) {
    bool unsafe=!measuredLoad.present || measuredLoad.voltageV<3.9f ||
                measuredLoad.voltageV>6.2f || measuredLoad.currentA>MAX_SAFE_LOAD_A ||
                measuredLoad.currentA< -0.03f;
    if(unsafe || millis()-loadBeganAt>=MAX_LOAD_ON_MS) {
      switchLoadOff("LOAD AUTO-OFF: timeout or voltage/current safety condition");
    } else if(millis()-loadBeganAt>2000UL && measuredLoad.powerW<0.05f) {
      switchLoadOff("LOAD AUTO-OFF: no real current confirmed by INA219");
    }
  }
  captureIfBoundary();
}

void reportSensor(const char* label, const Telemetry &t) {
  if(!t.present){Serial.printf("%s: SENSOR NOT DETECTED / INVALID\n",label); return;}
  Serial.printf("%s LIVE: V=%.3f V | I=%.1f mA | P=%.4f W\n",
                label,t.voltageV,t.currentA*1000.0f,t.powerW);
}

void printStatus(){
  Serial.println("\n========== SMARTGRID-ANN: PHYSICAL READINGS ==========");
  reportSensor("INA1 LOAD",measuredLoad);
  reportSensor("INA2 SOLAR",measuredSolar);
  reportSensor("INA3 BATTERY",measuredBattery);
  Serial.printf("MOSFET GPIO27=%s | verified power in load=%s\n",
      physicalLoadOn?"HIGH (test ON)":"LOW (OFF)",
      (physicalLoadOn && measuredLoad.powerW>0.05f)?"YES":"NO");
  Serial.println("RELAYS: LOCKED OUT: NO grid/solar transfer verified");
  Serial.printf("ENERGY FROM MEASURED LOAD (this run)=%.6f Wh\n",actualEnergyWh);
  Serial.printf("MANUAL TARIFF=%s R%.4f/kWh; estimated cost R%.8f, NOT a bill saving\n",
      selectedTariffName, selectedTariff, actualEnergyWh*selectedTariff/1000.0f);
  if(rtcTrusted()){
    DateTime n=clockRTC.now();
    Serial.printf("RTC: %04d-%02d-%02d %02d:%02d:%02d | next forecast +30m\n",
      n.year(),n.month(),n.day(),n.hour(),n.minute(),n.second());
  } else Serial.println("RTC not verified: no ANN live forecast possible");
  Serial.printf("LIVE SAMPLE HISTORY: LOAD=%u/3 SOLAR=%u/3 (each 30 min, real measured power)\n",
    countLoad,countSolar);
  if(loadForecast.ready)
    Serial.printf("ANN LOAD +30m (EXPERIMENTAL): %.3f W%s\n",
      loadForecast.nextWatts,loadForecast.outsideTrainingRange?" | OUTSIDE TRAINING RANGE":"");
  else Serial.println("ANN LOAD +30m: NOT READY (need 3 consecutive real 30-min samples)");
  if(solarForecast.ready)
    Serial.printf("ANN SOLAR +30m (EXPERIMENTAL): %.3f W%s\n",
      solarForecast.nextWatts,solarForecast.outsideTrainingRange?" | OUTSIDE TRAINING RANGE":"");
  else Serial.println("ANN SOLAR +30m: NOT READY (need 3 consecutive real 30-min samples)");
  Serial.println("Training used synthetic data. No measured savings claim.");
}

void drawOLED(){
  if(!displayOK) return;
  display.clearDisplay();display.setTextSize(1);display.setTextColor(SSD1306_WHITE);
  display.setCursor(0,0);display.println("SMARTGRID-ANN / REAL");
  display.println("--------------------");
  if(screenPage==0){
    display.println("INA1 PHYSICAL LOAD");
    if(measuredLoad.present){
      display.print("V: ");display.print(measuredLoad.voltageV,2);display.println(" V");
      display.print("I: ");display.print(measuredLoad.currentA*1000.0f,1);display.println(" mA");
      display.print("P: ");display.print(measuredLoad.powerW,3);display.println(" W");
    }else display.println("SENSOR NOT DETECTED");
    display.print("MOSFET: ");display.println(physicalLoadOn?"ON (5s max)":"OFF");
  }else if(screenPage==1){
    display.println("INA2 SOLAR INPUT");
    if(measuredSolar.present){
      display.print("V: ");display.print(measuredSolar.voltageV,2);display.println(" V");
      display.print("I: ");display.print(measuredSolar.currentA*1000.0f,1);display.println(" mA");
      display.print("P: ");display.print(measuredSolar.powerW,3);display.println(" W");
      if(measuredSolar.powerW<0.05f)display.println("NO PV POWER CONFIRMED");
    }else display.println("SENSOR NOT DETECTED");
  }else if(screenPage==2){
    display.println("ANN: REAL DATA ONLY");
    display.print("Load samples: ");display.println(countLoad);
    display.print("PV samples: ");display.println(countSolar);
    display.print("Load +30m: ");
    if(loadForecast.ready)display.println(loadForecast.nextWatts,2);
    else display.println("WAITING");
    display.print("PV +30m: ");
    if(solarForecast.ready)display.println(solarForecast.nextWatts,2);
    else display.println("WAITING");
  }else{
    display.println("SYSTEM STATUS");
    display.println("RELAY SWITCH LOCKED");
    display.print("Energy Wh: ");display.println(actualEnergyWh,4);
    display.print("Tariff: ");display.println(selectedTariffName);
    display.print("RTC: ");display.println(rtcTrusted()?"OK":"NOT SYNCED");
    display.println("NO FAKE GRID SAVINGS");
  }
  display.display();
}

void scanBus(){
  Serial.println("Scanning REAL I2C devices:");int found=0;
  for(int a=8;a<120;a++){
    Wire.beginTransmission((uint8_t)a);
    if(Wire.endTransmission()==0){Serial.printf("  0x%02X\n",a);found++;}
  }
  if(!found)Serial.println("  None; check SDA21/SCL22/3V3/GND");
}

void printHelp(){
  Serial.println("\nSMARTGRID-ANN REAL COMMANDS (115200 baud, newline):");
  Serial.println("STATUS       : live sensors, actual Wh, and ANN data readiness");
  Serial.println("SCAN         : find physically connected I2C addresses");
  Serial.println("ARM LOAD     : arm real MOSFET test ONLY after verified 5.0V supply");
  Serial.println("LOAD ON      : GPIO27 HIGH max 5 sec, only while armed+5V present");
  Serial.println("LOAD OFF     : GPIO27 LOW immediately");
  Serial.println("STOP         : cancel armed/active load; OFF");
  Serial.println("TARIFF OFFPEAK | TARIFF STANDARD | TARIFF PEAK");
  Serial.println("TIME YYYY-MM-DD HH:MM:SS : set connected DS3231 RTC from real time");
  Serial.println("SOURCE GRID / SOURCE SOLAR : BLOCKED (unsafe relay interface)");
  Serial.println("HELP         : this list");
}

void command(String cmd){
  cmd.trim();cmd.toUpperCase();
  if(cmd=="HELP")printHelp();
  else if(cmd=="STATUS"){sampleHardware();printStatus();}
  else if(cmd=="SCAN")scanBus();
  else if(cmd=="STOP" || cmd=="LOAD OFF"){
    switchLoadOff("MOSFET OFF by operator");Serial.println("GPIO27=LOW; real load OFF");
  } else if(cmd=="ARM LOAD"){
    // Cannot independently prove multimeter verification; operator must do it.
    sampleHardware();
    if(!measuredLoad.present || measuredLoad.voltageV<MIN_LOAD_BUS_V ||
       measuredLoad.voltageV>MAX_LOAD_BUS_V || fabsf(measuredLoad.currentA)>0.06f){
      Serial.println("ARM BLOCKED: INA1 must show ~5V bus, near-zero OFF current.");
      Serial.println("Verify LM2596 OUT+ to OUT- by meter before real test.");
    }else{
      loadArmed=true;armedAt=millis();
      Serial.println("ARMED 15 seconds. ONLY if LM2596 OUT verified 5.0V on multimeter");
      Serial.println("and 15-ohm 10W resistor, INA1, MOSFET source/gate wiring checked.");
      Serial.println("Type LOAD ON to energize for MAX 5 seconds, then automatic OFF.");
    }
  } else if(cmd=="LOAD ON"){
    if(physicalLoadOn){Serial.println("Already ON. 5-second cutoff still active.");return;}
    if(!loadArmed || millis()-armedAt>ARM_VALID_MS){
      loadArmed=false;Serial.println("BLOCKED: type ARM LOAD first. No unsafe auto-on.");return;
    }
    sampleHardware();
    if(!measuredLoad.present || measuredLoad.voltageV<MIN_LOAD_BUS_V ||
       measuredLoad.voltageV>MAX_LOAD_BUS_V){
       loadArmed=false;Serial.println("BLOCKED: physical 5V load supply absent/out of range.");return;
    }
    loadArmed=false;
    physicalLoadOn=true;loadBeganAt=millis();
    digitalWrite(PIN_MOSFET,HIGH);
    Serial.println("GPIO27 HIGH: REAL MOSFET command for max 5 seconds");
    Serial.println("Watch INA1 current; HIGH command alone is NOT proof of load power.");
  } else if(cmd=="SOURCE GRID"||cmd=="SOURCE SOLAR"||cmd=="SOURCE BATTERY"){
    Serial.println("BLOCKED: source relays NOT actuated; previous electrical tests unsafe.");
  } else if(cmd=="TARIFF OFFPEAK"){
    selectedTariff=1.9083f;selectedTariffName="OFFPEAK";
    Serial.println("Manual OFFPEAK tariff selected. Energy measurements unchanged.");
  } else if(cmd=="TARIFF STANDARD"){
    selectedTariff=2.4551f;selectedTariffName="STANDARD";
    Serial.println("Manual STANDARD tariff selected. Energy measurements unchanged.");
  } else if(cmd=="TARIFF PEAK"){
    selectedTariff=3.9455f;selectedTariffName="PEAK";
    Serial.println("Manual PEAK tariff selected. Energy measurements unchanged.");
  } else if(cmd.startsWith("TIME ")){
    if(!rtcHardwareOK){Serial.println("TIME FAILED: no DS3231 detected");return;}
    String ts=cmd.substring(5);
    int y=0,mo=0,d=0,h=0,mi=0,s=0;
    if(sscanf(ts.c_str(),"%d-%d-%d %d:%d:%d",&y,&mo,&d,&h,&mi,&s)!=6 ||
       y<2025||y>2100||mo<1||mo>12||d<1||d>31||h>23||h<0||mi>59||mi<0||s>59||s<0){
      Serial.println("TIME FAILED: enter TIME YYYY-MM-DD HH:MM:SS");return;
    }
    clockRTC.adjust(DateTime(y,mo,d,h,mi,s));
    countLoad=0;countSolar=0;lastAttemptedSlot=-1;
    loadForecast=Forecast();solarForecast=Forecast();
    Serial.println("RTC set from operator time; sample history reset.");
  }else Serial.println("Unknown command. Type HELP.");
}

void readSerial(){
  while(Serial.available()){
    char c=(char)Serial.read();
    if(c=='\n'||c=='\r'){
      if(incomingLine.length()>0){command(incomingLine);incomingLine="";}
    }else if(incomingLine.length()<65)incomingLine+=c;
    else incomingLine="";
  }
}

void setup(){
  // MOSFET OFF even before USB serial starts.
  digitalWrite(PIN_MOSFET,LOW);pinMode(PIN_MOSFET,OUTPUT);
  // Keep unverified relay outputs in input state; never drive source switches.
  pinMode(PIN_RELAY1,INPUT);pinMode(PIN_RELAY2,INPUT);
  Serial.begin(115200);delay(200);
  Wire.begin(21,22);Wire.setClock(10000); // validated slow I2C on user's breadboard
  displayOK=display.begin(SSD1306_SWITCHCAPVCC,0x3C);
  rtcHardwareOK=clockRTC.begin();
  loadSensorOK=inaLoad.begin();
  solarSensorOK=inaSolar.begin();
  batterySensorOK=inaBattery.begin();
  if(loadSensorOK)inaLoad.setCalibration_32V_2A();
  if(solarSensorOK)inaSolar.setCalibration_32V_2A();
  if(batterySensorOK)inaBattery.setCalibration_32V_2A();
  lastEnergyAt=millis();
  Serial.println("\nSMARTGRID-ANN | PHYSICAL TELEMETRY | NO SIMULATED DATA");
  Serial.printf("OLED=%s RTC=%s INA1=%s INA2=%s INA3=%s\n",
    displayOK?"OK":"FAIL",rtcHardwareOK?"OK":"FAIL",
    loadSensorOK?"OK":"FAIL",solarSensorOK?"OK":"FAIL",batterySensorOK?"OK":"FAIL");
  Serial.println("GPIO27 OFF. Relay outputs DISABLED. Battery disconnected.");
  Serial.println("ANN predictions require consecutive real 30min measurements + valid RTC.");
  printHelp();scanBus();sampleHardware();drawOLED();
}

void loop(){
  readSerial();
  unsigned long now=millis();
  if(loadArmed && now-armedAt>ARM_VALID_MS)loadArmed=false;
  // Hardware-safe timeout independent of sensor sample period.
  if(physicalLoadOn && now-loadBeganAt>=MAX_LOAD_ON_MS)
    switchLoadOff("LOAD AUTO-OFF: 5-second limit");
  if(now-lastSenseAt>=500UL){
    lastSenseAt=now;
    sampleHardware();
    unsigned long dt=now-lastEnergyAt;lastEnergyAt=now;
    if(physicalLoadOn && measuredLoad.present && measuredLoad.powerW>0.05f && dt<3000UL){
      actualEnergyWh+=measuredLoad.powerW*((float)dt/3600000.0f);
    }
  }
  if(now-lastOLEDAt>=1800UL){lastOLEDAt=now;drawOLED();screenPage=(screenPage+1)%4;}
  if(now-lastReportAt>=4000UL){lastReportAt=now;printStatus();}
}
