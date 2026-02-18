import onnxruntime as ort
import numpy as np
import cv2
import time

class OnnxInference:
    def __init__(self, model_path, device='CPU'):
        self.name = "ONNX Runtime"
        self.device = device

        print(f"🔄 Loading ONNX: {model_path}")

        providers = ['CPUExecutionProvider']
        if device.lower() in ['gpu', 'cuda']:
            if 'CUDAExecutionProvider' in ort.get_available_providers():
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            elif 'TensorrtExecutionProvider' in ort.get_available_providers():
                providers = ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
            else:
                print("⚠️ CUDA не знайдена, використовуємо CPU.")

        try:
            self.session = ort.InferenceSession(model_path, providers=providers)
        except Exception as e:
            print(f"❌ Помилка створення сесії (можливо несумісний opset): {e}")
            raise e

        self.input_name = self.session.get_inputs()[0].name

        self.output_names = [meta.name for meta in self.session.get_outputs()]
        if 'pred_score' in self.output_names:
            self.score_name = 'pred_score'
        else:
            self.score_name = self.output_names[0]

        print(f"✅ Model loaded on {self.session.get_providers()[0]}")
        print(f"   Input: {self.input_name}, Output: {self.score_name}")
        self.threshold = 0.5


    def preprocess(self, image_path):
        img = cv2.imread(image_path)
        if img is None: return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (256, 256))

        img = img.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1)
        return np.expand_dims(img, 0)


    def predict(self, image_path):
        input_tensor = self.preprocess(image_path)
        if input_tensor is None: return 0.0, 0.0

        t0 = time.perf_counter()

        result = self.session.run([self.score_name], {self.input_name: input_tensor})
        score = result[0].item() if result[0].ndim == 0 else result[0][0].item()

        latency = (time.perf_counter() - t0) * 1000
        return float(score), latency

    def set_threshold(self, threshold):
        self.threshold = threshold