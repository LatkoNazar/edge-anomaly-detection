# Edge-Optimized Quality Inspection System

This project is a real-time anomaly detection system designed for manufacturing quality inspection. 
It features a hardware-agnostic optimization approach, comparing baseline FP32 models with INT8 optimized versions.

## Key Features
- **Real-time Anomaly Detection**: Process camera feed < 100ms.
- **Edge Optimization**: Toggle between FP32 and INT8 for performance benchmarking.
- **Hardware Monitoring**: Live tracking of CPU, GPU, and RAM utilization.
- **Industrial Dashboard**: High-visibility UI designed for factory floor projectors.

## Tech Stack
- **Backend**: FastAPI, OpenCV, WebSockets, psutil.
- **Frontend**: React.js, HTML5 Canvas.
- **Optimization**: (Planned) TensorRT / OpenVINO.

## How to Run
1. **Backend**: 
   - `cd backend`
   - `pip install -r requirements.txt`
   - `python main.py`
2. **Frontend**:
   - `cd frontend`
   - `npm install`
   - `npm start`