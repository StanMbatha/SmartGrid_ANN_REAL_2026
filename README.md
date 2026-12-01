# SmartGrid-ANN

**Electrical engineering capstone project | ESP32 | C++ | MATLAB-trained neural networks**

SmartGrid-ANN investigates artificial neural network forecasting for cost-optimised energy management in hybrid solar–battery–grid systems. This repository contains the experimental embedded firmware and exported neural network parameters, rather than the complete MATLAB research and simulation environment.

## What the firmware implements

- INA219 voltage, current and power telemetry for three measurement channels.
- DS3231 real-time clock and SSD1306 OLED status display.
- Two feedforward neural networks (load and solar), each with four inputs, ten hidden neurons with tanh activation and one output.
- Experimental 30-minute-ahead inference using three consecutive half-hour power samples and a time-of-day input.
- Measured load-energy accumulation during the MOSFET test and estimated energy cost using a manually selected tariff.
- Serial status reporting, I2C diagnostics and software limits on low-voltage load testing.

## Architecture

| Component | Role |
|---|---|
| INA219 sensors | Voltage/current/power telemetry |
| DS3231 | Time reference for forecast samples |
| ESP32 | Measurement processing and ANN inference |
| SSD1306 OLED | Local status display |
| MATLAB-exported model parameters | Load and solar forecasting |

## Source files

| File | Purpose |
|---|---|
| `SmartGrid_ANN_REAL_2026.ino` | Arduino sketch entry point |
| `RealController.h` | Embedded measurement, forecasting and control logic |
| `smartgrid_ann_models.h` | ANN weights, normalisation parameters and inference implementation |

## Development environment

Arduino IDE, ESP32 board support, Wire, Adafruit INA219, Adafruit GFX, Adafruit SSD1306 and RTClib. The sketch folder name matches the `.ino` filename. Compilation and hardware operation of this portfolio package have not been independently verified.

## Scope and limitations

The neural networks were trained on synthetic profiles; predictions from hardware measurements remain experimental. The firmware does not establish real-world forecasting accuracy or electricity bill savings. Relay-based source transfer is disabled in this firmware because earlier interface tests were unreliable. Battery charging, MPPT and automatic hybrid source dispatch are not implemented in this version. Software cutoffs are not a substitute for independent electrical protection. This is a research prototype, not a production energy management controller.

## Skills demonstrated

Embedded C++, sensor interfacing, I2C communication, neural network inference, measurement processing, electrical engineering, experimental prototyping and technical documentation.

## Developer

Sphesihle Zwane | Electrical Engineering and Software Development | [GitHub](https://github.com/StanMbatha)
