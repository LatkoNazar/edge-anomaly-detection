import torch
from torchvision import transforms
from PIL import Image
import numpy as np
import time
from anomalib.models import EfficientAd
import cv2
import openvino.runtime as ov

class TorchInference:
    def __init__(self, model_xml_path, device='cuda'):
        self.name = "OpenVINO (Float32)"
        self.device = device

        print(f"🔄 Loading OpenVINO: {model_xml_path}")
        core = ov.Core()
        model = core.read_model(model=model_xml_path)

        try:
            model.reshape([1, 3, 256, 256])
        except Exception:
            pass

        self.compiled_model = core.compile_model(model=model, device_name=device)
        self.infer_request = self.compiled_model.create_infer_request()
        self.input_layer = self.compiled_model.input(0)

        self.output_layer = None
        for out in self.compiled_model.outputs:
            if 'pred_score' in out.any_name:
                self.output_layer = out
                break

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

        t0 = time.time()

        results = self.infer_request.infer({self.input_layer: input_tensor})
        score = np.max(results[self.output_layer])


    def set_threshold(self, threshold):
        self.threshold = threshold