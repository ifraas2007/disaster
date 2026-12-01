# RESQ-X
### NavIC-Enabled Multi-Disaster Intelligence & Autonomous Rescue Simulator

RESQ-X is an explainable multi-agent disaster intelligence platform designed for Indian emergency response scenarios across **Floods**, **Earthquakes**, and **Cyclones**.

> **Hackathon Scope & Data Notice:** This is a software-only demonstration platform. Pre-loaded scenarios, rescue team staging bases, hospitals, relief centres, and demo NavIC readings are clearly labelled **SIMULATED**. RESQ-X does not claim live satellite telemetry, does not fabricate satellite counts or lock metrics, and does not claim structural building damage detection from general YOLOv8n object detection.

---

## Key Capabilities

1. **Emergency Command Centre**: Real-time KPI summary, priority ranking charts, and incident activity tracking.
2. **AI Vision Agent (`YOLOv8n`)**: Secure JPG/JPEG/PNG image validation, aspect-ratio resizing, SHA-256 inference caching, bounding-box annotation for people and vehicles, and graceful offline fallback.
3. **Five Modular Intelligent Agents**:
   - **Vision Agent (`agents/vision_agent.py`)**: Detects people and vehicles using YOLOv8n.
   - **Damage Assessment Agent (`agents/damage_agent.py`)**: Synthesizes disaster type, reported severity, road access, visual counts, and field indicators with explicit uncertainty bounds.
   - **Geospatial & NavIC Agent (`agents/navic_agent.py`)**: Implements `Receiver Interface → Input Parser → Coordinate Validation → Positioning Source Verification → Geospatial Processing`. Accepts external receiver JSON payloads, simulated NavIC demo packets, or manual fallback coordinates.
   - **Risk & Priority Agent (`agents/risk_agent.py`)**: Computes an explainable 0–100 emergency priority score across 5 weighted factors.
   - **Rescue Coordination Agent (`agents/rescue_agent.py`)**: Deterministically matches available rescue teams to prioritized incidents without double-booking any team.
4. **Signature Feature — What-If Disaster Simulator (`engine/simulator.py`)**: Dynamically modifies disaster severity, affected people, road accessibility, urgency, and team availability, then recalculates scores, priorities, team assignments, shortage warnings, and before/after comparisons.
5. **Rescue Coordination Map (`utils/map_utils.py`)**: Interactive Folium map with filters by disaster type, priority, severity, and rescue status.
6. **Validated Reports & Exports (`utils/export_utils.py`)**: Export Incidents CSV, Rescue Allocations CSV, Incident GeoJSON, and Simulation Comparison reports with timestamps and source labels.
7. **Alert & Dispatch Notification Centre (`engine/alerts.py`)**: Automatically flags CRITICAL incidents, team shortages, road cutoffs, high crowd exposure, and What-If coverage losses with acknowledgement tracking, simulated dispatch templates, and CSV export.
8. **Offline Command Assistant Chatbot (`agents/chatbot_agent.py`)**: 100% local, zero-paid-API chatbot answering operational questions directly from live incidents, 5-agent outputs, alerts, rescue teams, and What-If simulation results.

---

## Project Structure

```text
RESQ-X/
├── app.py
├── config.py
├── requirements.txt
├── README.md
├── agents/
│   ├── __init__.py
│   ├── vision_agent.py
│   ├── damage_agent.py
│   ├── navic_agent.py
│   ├── risk_agent.py
│   └── rescue_agent.py
├── engine/
│   ├── __init__.py
│   ├── coordinator.py
│   ├── simulator.py
│   └── scoring.py
├── utils/
│   ├── __init__.py
│   ├── validators.py
│   ├── image_processing.py
│   ├── map_utils.py
│   └── export_utils.py
├── tests/
│   ├── test_vision_agent.py
│   ├── test_navic_agent.py
│   ├── test_risk_agent.py
│   ├── test_rescue_agent.py
│   ├── test_simulator.py
│   └── test_integration.py
├── data/
│   └── sample_scenarios.json
└── outputs/
```

---

## Installation & Running on Windows

1. Open PowerShell or Command Prompt in the `RESQ-X` directory:
   ```powershell
   cd "C:\Users\My PC\RESQ-X"
   ```
2. Install required Python packages:
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Run the offline automated test suite:
   ```powershell
   python -m pytest -v
   ```
4. Launch the RESQ-X dashboard:
   ```powershell
   streamlit run app.py
   ```

---

## Quick Demo Walkthrough

1. Start on **1. Command Centre** to view the 5 simulated multi-disaster incidents across India and current team allocations.
2. Open **2. AI Image Analysis**, upload a JPG/PNG scene (or use manual counts if offline), and submit a new incident through the 5-agent pipeline.
3. Open **3. Agent Intelligence** to inspect the factor-by-factor risk breakdown and uncertainty explanation.
4. Open **4. NavIC Location Intelligence** to test the external NavIC receiver JSON parser vs simulated telemetry.
5. Open **5. Rescue Coordination Map** to filter incidents, teams, and simulated facilities.
6. Open **6. What-If Simulator**, increase severity or block roads and reduce available teams, then click **Run What-If Simulation** to observe live priority shifts and shortage alerts.
7. Open **7. Reports & Export** to download validated CSV, GeoJSON, and Simulation Comparison files.
