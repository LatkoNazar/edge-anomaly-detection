import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from efficient_ad_custom_training import EfficientAdModel
import cv2
import os


class EfficientAdInference:
    """Inference class for trained EfficientAD models"""

    def __init__(self, model_path, device='cuda', image_size=256):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.image_size = image_size


        # Load model
        self.model = EfficientAdModel(input_size=image_size)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()

        # Transform
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        print(f'✅ Model loaded from {model_path}')


    def preprocess_image(self, image_path):
        """Load and preprocess image"""
        image = Image.open(image_path).convert('RGB')
        original_image = np.array(image)
        image_tensor = self.transform(image).unsqueeze(0)
        return image_tensor, original_image


    def predict(self, image_path, return_heatmap=True):
        """
        Predict anomaly score for an image
        Returns:
            score: anomaly score (float)
            heatmap: anomaly heatmap (if return_heatmap=True)
        """
        image_tensor, original_image = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)

        with torch.no_grad():
            teacher_feat, student_feat, ae_output = self.model(image_tensor)

            # Calculate anomaly scores
            st_error = F.mse_loss(student_feat, teacher_feat, reduction='none')
            ae_error = F.mse_loss(ae_output, student_feat, reduction='none')

            # Combine errors
            anomaly_map = (st_error + ae_error).mean(dim=1, keepdim=True)

            # Overall score
            score = anomaly_map.mean().item()
            if return_heatmap:
                # Resize heatmap to original image size
                heatmap = F.interpolate(
                    anomaly_map,
                    size=(original_image.shape[0], original_image.shape[1]),
                    mode='bilinear',
                    align_corners=False
                )
                heatmap = heatmap.squeeze().cpu().numpy()

                # Normalize heatmap
                heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
                return score, heatmap, original_image
            else:
                return score


    def predict_batch(self, image_paths):
        """Predict on multiple images"""
        results = []
        for img_path in image_paths:
            score, heatmap, original = self.predict(img_path)
            results.append({
                'path': img_path,
                'score': score,
                'heatmap': heatmap,
                'image': original
            })
        return results


    def visualize_prediction(self, image_path, save_path=None, threshold=0.5):
        """Visualize prediction with heatmap overlay"""
        score, heatmap, original_image = self.predict(image_path)

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')

        # Heatmap
        im = axes[1].imshow(heatmap, cmap='jet')
        axes[1].set_title(f'Anomaly Heatmap\nScore: {score:.4f}')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1])

        # Overlay
        overlay = original_image.copy()
        heatmap_colored = cv2.applyColorMap(
            (heatmap * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Blend
        overlay = cv2.addWeighted(overlay, 0.6, heatmap_colored, 0.4, 0)
        axes[2].imshow(overlay)

        # Add classification
        is_anomaly = score > threshold
        status = "ANOMALY" if is_anomaly else "NORMAL"
        color = "red" if is_anomaly else "green"
        axes[2].set_title(f'Overlay - {status}', color=color, fontweight='bold')
        axes[2].axis('off')

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f'💾 Visualization saved to {save_path}')

        plt.show()
        return score, heatmap


class BatchInference:
    """Batch inference on directory of images"""

    def __init__(self, model_path, device='cuda'):
        self.inferencer = EfficientAdInference(model_path, device)

    def process_directory(self, image_dir, output_dir=None, threshold=0.5):
        """Process all images in a directory"""
        image_dir = Path(image_dir)
        image_paths = list(image_dir.glob('*.png')) + list(image_dir.glob('*.jpg'))

        print(f'🖼️  Found {len(image_paths)} images')

        results = []
        anomaly_count = 0

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        for img_path in image_paths:
            score, heatmap, original = self.inferencer.predict(str(img_path))

            is_anomaly = score > threshold
            if is_anomaly:
                anomaly_count += 1

            results.append({
                'filename': img_path.name,
                'score': score,
                'is_anomaly': is_anomaly
            })

            # Save visualization
            if output_dir:
                save_path = output_dir / f'{img_path.stem}_result.png'
                self.inferencer.visualize_prediction(
                    str(img_path),
                    save_path=str(save_path),
                    threshold=threshold
                )

        # Summary
        print(f'\n📊 Results Summary:')
        print(f'   Total images: {len(results)}')
        print(f'   Anomalies detected: {anomaly_count}')
        print(f'   Normal images: {len(results) - anomaly_count}')
        print(f'   Detection rate: {anomaly_count/len(results)*100:.2f}%')

        return results


def export_model_for_production(model_path, export_path, image_size=256):
    """
    Export model to ONNX format for production deployment
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load model
    model = EfficientAdModel(input_size=image_size)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Dummy input
    dummy_input = torch.randn(1, 3, image_size, image_size).to(device)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        export_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['teacher_feat', 'student_feat', 'ae_output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'teacher_feat': {0: 'batch_size'},
            'student_feat': {0: 'batch_size'},
            'ae_output': {0: 'batch_size'}
        }
    )
    print(f'✅ Model exported to ONNX: {export_path}')

    # Get model size
    size_mb = os.path.getsize(export_path) / (1024 * 1024)
    print(f'📦 Model size: {size_mb:.2f} MB')


# Example usage functions
def example_single_image_inference():
    """Example: Predict on single image"""

    # Initialize inferencer
    inferencer = EfficientAdInference(
        model_path='./models/bottle/best_model.pth',
        device='cuda'
    )

    # Predict
    score, heatmap, image = inferencer.predict('test_image.png')
    print(f'Anomaly score: {score:.4f}')

    # Visualize
    inferencer.visualize_prediction('test_image.png', save_path='result.png')


def example_batch_inference():
    """Example: Process directory of images"""

    batch_processor = BatchInference(
        model_path='./models/bottle/best_model.pth',
        device='cuda'
    )

    results = batch_processor.process_directory(
        image_dir='./test_images',
        output_dir='./results',
        threshold=0.5
    )


def example_export_model():
    """Example: Export model for production"""
    export_model_for_production(
        model_path='./models/bottle/best_model.pth',
        export_path='./models/bottle/model.onnx'
    )


if __name__ == '__main__':
    print('🔍 EfficientAD Inference Script')
    print('\nAvailable examples:')
    print('1. example_single_image_inference()')
    print('2. example_batch_inference()')
    print('3. example_export_model()')