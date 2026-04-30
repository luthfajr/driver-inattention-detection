# Changelog

## [2026-04-30]
### Presentation File Update

- Updated the presentation file

## [2026-04-20]
### Refactor, WebSocket Implementation & Documentation Update

#### Code Structure
- Renamed `src/` → `core/` for clarity (core inference pipeline modules)
- Renamed `scripts/` → `utils/` for clarity (standalone analysis tools)
- Updated all imports in `app.py` and `utils/` scripts accordingly

#### WebSocket Server
- Added `server.py` — FastAPI + WebSocket backend as production-grade alternative to Streamlit
- Real-time frame streaming via WebSocket protocol with JPEG/base64 encoding
- Added `templates/index.html` — lightweight HTML/JS frontend with canvas rendering and stats panel
- Streamlit `app.py` retained for demo/reference purposes

#### Dependencies
- Added `requirements.in` — minimal direct dependencies file (human-maintained)
- Updated `requirements.txt` — recompiled with uv, added fastapi, uvicorn[standard], python-multipart
- Added compile instruction comment in `requirements.in`

#### Documentation
- Updated `README.md` project structure section: `src/` → `core/`, `scripts/` → `utils/`
- Added WebSocket Server section to README with comparison table vs Streamlit
- Fixed Model Comparison command: `scripts/` → `utils/`
- Added WebSocket entry to Table of Contents

## [2026-02-25]
### Initial Release
- RT-DETR + YOLO11n training on ~8,000 image custom dataset
- Streamlit app with sliding window state machine
- Driver Risk Profile CSV export
- Dataset published on Roboflow