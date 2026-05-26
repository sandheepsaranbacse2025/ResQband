# Safety Sentinel – AI-Based Smart Health Monitoring Band

## Project Overview
Safety Sentinel is a low-cost, AI-powered wearable health monitoring system designed to detect early signs of medical emergencies and reduce response time. It continuously tracks vital parameters such as heart rate, oxygen level (SpO2), and body motion, and converts them into a simple 0–100 Safety Score for easy understanding.

The system predicts health risks before they become critical and automatically triggers alerts, making it highly useful for elderly individuals, patients, and people living alone.

## Problem Statement
Many health emergencies such as heart attacks, oxygen drops, and falls occur without warning and are often detected too late. Existing systems:
- Do not provide continuous monitoring
- Are expensive and inaccessible
- Fail to detect gradual deterioration
- Lack real-time emergency alerts

## Solution
Safety Sentinel solves this problem by:
- Continuously monitoring vital signs (BPM, SpO2, Motion)
- Detecting deteriorating health conditions using trend analysis
- Converting complex data into a 0–100 Safety Score
- Sending automatic alerts during critical conditions
- Running intelligent analysis using Edge AI and Python backend

## Key Features
- Predictive risk detection before emergency occurs
- 0–100 safety score system
- Real-time monitoring (24/7)
- Automatic alert and emergency escalation
- On-device edge AI support
- Fall and gait instability detection
- Low-cost and scalable design

## How It Works
1. Sensors collect real-time data:
   - Heart Rate (BPM)
   - Oxygen Level (SpO2)
   - Motion and fall detection

2. Data is sent to the processing unit

3. The Safety Sentinel Model:
   - Compares with baseline
   - Analyzes trends
   - Calculates risk

4. Generates a safety score (0–100)

5. If score < 30:
   - Emergency alert is triggered

## Safety Score Interpretation

| Score Range | Status     | Meaning             |
|------------|------------|---------------------|
| 90–100     | Optimal    | Safe condition      |
| 70–89      | Monitoring | Slight deviation    |
| 50–69      | Warning    | Needs attention     |
| 30–49      | High Risk  | Serious condition   |
| 0–29       | Critical   | Emergency situation |

## Tech Stack

### Backend
- Python
- Data processing and risk analysis
- Safety Sentinel model

### Frontend
- Web or mobile dashboard (optional)
- HTML, CSS, JavaScript

### Hardware
- ESP32 microcontroller
- MAX30102 (heart rate and SpO2 sensor)
- MPU6050 (motion and fall detection)
- Li-ion battery
- TP4056 charging module

## Hardware Setup
- MAX30102 for BPM and SpO2
- MPU6050 for motion detection
- ESP32 for data processing and communication
- Battery for power supply

## Simulation and Testing
Mock data is used to simulate:
- Normal conditions
- Increasing heart rate
- Oxygen drop
- Unstable motion
- Fall detection

## Output Example
Time | BPM | SpO2 | Motion | Score | Risk Level | Alert
------------------------------------------------------
10   | 72  | 98   | Stable | 95    | Optimal    | False
25   | 100 | 95   | Stable | 60    | Warning    | False
40   | 105 | 92   | Unstable | 30  | High Risk  | True
45   | 110 | 88   | Fall   | 10    | Critical   | True

## Applications
- Elderly care monitoring
- Patient health tracking
- Remote healthcare systems
- Fitness and safety wearables
- Industrial worker safety

## Innovation Highlights
- Predicts health deterioration early
- Edge AI for fast and offline decisions
- Smart safety score for easy understanding
- Automatic emergency response system
- Affordable healthcare solution

## Conclusion
Safety Sentinel provides an intelligent, real-time, and affordable solution for health monitoring. By combining AI, IoT, and wearable technology, it helps in early detection of medical risks, reduces emergency response time, and saves lives.

## Author
Sandheep Saran

## Future Enhancements
- Mobile app integration
- GPS location tracking
- Cloud data storage
- Doctor dashboard
- AI model optimization
