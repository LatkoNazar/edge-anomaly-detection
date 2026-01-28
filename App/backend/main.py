import cv2
import base64
import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from engine.model_provider import provider
from utils.hardware import get_hardware_stats

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/ws/stream")
async def stream(websocket: WebSocket):
    await websocket.accept()
    camera = cv2.VideoCapture(0)

    try:
        while True:
            # 1. Listen for mode changes from frontend (non-blocking)
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                if msg in ["INT8", "FP32"]:
                    provider.set_mode(msg)
            except asyncio.TimeoutError:
                pass

            # 2. Capture Frame
            success, frame = camera.read()
            if not success: break

            # 3. Process with Model
            model = provider.get_active_model()
            detections, latency = model.predict(frame)

            # 4. Prepare Response
            _, buffer = cv2.imencode('.jpg', frame)
            img_str = base64.b64encode(buffer).decode('utf-8')

            await websocket.send_json({
                "image": img_str,
                "detections": detections,
                "metrics": {
                    "latency": latency,
                    "mode": provider.current_mode,
                    **get_hardware_stats()
                }
            })
            await asyncio.sleep(0.03)  # ~30 FPS

    except WebSocketDisconnect:
        print("Client disconnected")
    finally:
        camera.release()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)