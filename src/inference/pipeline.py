import torch
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from pytorch_grad_cam import GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

class ModelWrapper(torch.nn.Module):
    """Wraps the UnifiedModel to output a simple tensor for Grad-CAM."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        
    def forward(self, x):
        return self.model(x)['defect_logits']

def vit_reshape_transform(tensor, height=14, width=14):
    """Reshape 1D ViT sequence (with CLS token) to 2D spatial map."""
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def swin_reshape_transform(tensor, height=7, width=7):
    """Reshape 1D Swin sequence to 2D spatial map."""
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

# DefectTarget removed in favor of ClassifierOutputTarget

class GradCAMExplainer:
    def __init__(self, model, device, backbone_name=''):
        self.wrapper = ModelWrapper(model).to(device)
        self.wrapper.eval()
        self.device = device
        
        target_layers = []
        reshape_transform = None
        
        try:
            # Dynamically find the last spatial layer using timm's feature_info if available
            if hasattr(model.backbone, 'feature_info'):
                module_name = model.backbone.feature_info[-1]['module']
                def get_attr_by_path(obj, path):
                    for attr in path.split('.'):
                        obj = getattr(obj, attr)
                    return obj
                target_layers = [get_attr_by_path(model.backbone, module_name)]
            elif 'vit' in backbone_name: 
                target_layers = [model.backbone.blocks[-1].norm1]
                reshape_transform = vit_reshape_transform
            elif 'swin' in backbone_name: 
                target_layers = [model.backbone.layers[-1].blocks[-1].norm2]
                reshape_transform = swin_reshape_transform
            else:
                if hasattr(model.backbone, 'layer4'): target_layers = [model.backbone.layer4[-1]]
        except Exception as e:
            print(f"Grad-CAM Init Error: {e}")
            self.cam = None
            return
            
        self.cam = GradCAMPlusPlus(model=self.wrapper, target_layers=target_layers, reshape_transform=reshape_transform)

    def generate_heatmap(self, input_tensor, defect_class_idx, original_image):
        if self.cam is None:
            H, W = input_tensor.shape[2], input_tensor.shape[3]
            return np.zeros((H, W)), np.zeros((H, W), dtype=np.uint8), (original_image*255).astype(np.uint8)
            
        targets = [ClassifierOutputTarget(defect_class_idx)]
        
        # GradCAM generates the heatmap (0 to 1 range)
        grayscale_cam = self.cam(input_tensor=input_tensor, targets=targets)[0, :]
        
        # If gradients failed and returned all zeros, fallback to gradient-free EigenCAM
        if grayscale_cam.max() == 0:
            eigen_cam = EigenCAM(model=self.wrapper, target_layers=self.cam.target_layers, reshape_transform=self.cam.reshape_transform)
            grayscale_cam = eigen_cam(input_tensor=input_tensor, targets=targets)[0, :]
        
        # Fixed thresholding for robust mask generation (CAMs are normalized to 1.0)
        threshold = 0.35
        mask = (grayscale_cam > threshold).astype(np.uint8)
        
        visualization = show_cam_on_image(original_image, grayscale_cam, use_rgb=True)
        return grayscale_cam, mask, visualization

class InferencePipeline:
    def __init__(self, model, class_map, config):
        self.device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        
        self.class_map = class_map
        self.idx_to_product = {v: k for k, v in self.class_map['products'].items()}
        self.idx_to_global_defect = {v: k for k, v in self.class_map['global_defects'].items()}
        
        # Dynamically create transform using timm's data config for this specific backbone
        # This guarantees that the image is sized and normalized EXACTLY how the model expects it
        data_config = resolve_data_config({}, model=self.model.backbone)
        self.transform = create_transform(**data_config, is_training=False)
        self.img_size = data_config['input_size'][-1]
        
        self.explainer = GradCAMExplainer(self.model, self.device, backbone_name=config['model']['backbone'])
        self.conf_threshold = config['inference']['confidence_threshold']

    def calculate_statistics(self, mask):
        # Find contours (defect regions)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        num_regions = len(contours)
        defect_area = np.sum(mask)
        total_area = mask.shape[0] * mask.shape[1]
        defect_percentage = (defect_area / total_area) * 100
        
        bboxes = []
        centroids = []
        
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            bboxes.append((x, y, w, h))
            
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])
                centroids.append((cX, cY))
                
        return {
            'num_regions': num_regions,
            'defect_area_px': float(defect_area),
            'defect_percentage': float(defect_percentage),
            'bboxes': bboxes,
            'centroids': centroids
        }

    def assess_severity(self, defect_percentage):
        if defect_percentage == 0:
            return "None"
        elif defect_percentage < 2:
            return "Low"
        elif defect_percentage < 10:
            return "Medium"
        elif defect_percentage < 30:
            return "High"
        else:
            return "Critical"

    def run(self, pil_image, expected_product=None):
        # Prepare input
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        
        # Keep original image for overlay (resize to match tensor size for overlay)
        orig_img_resized = np.array(pil_image.resize((self.img_size, self.img_size))) / 255.0
        if len(orig_img_resized.shape) == 2: # Grayscale
            orig_img_resized = np.stack([orig_img_resized]*3, axis=-1)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            
            # Stage 2: Product Classification
            product_logits = outputs['product_logits'][0]
            product_idx = torch.argmax(product_logits).item()
            ai_product_name = self.idx_to_product[product_idx]
            
            # Override with expected product if provided by user
            product_name = expected_product if expected_product else ai_product_name
            
            # Stage 3: Binary Defect Detection
            is_defect_score = torch.sigmoid(outputs['is_defect_logits'][0]).item()
            is_defective = is_defect_score > self.config['inference']['confidence_threshold']
            
            # Stage 4: Defect Type Classification (with good-class contradiction resolution)
            defect_logits = outputs['defect_logits'][0]
            valid_defect_indices = [idx for name, idx in self.class_map['global_defects'].items() if name.startswith(f"{product_name}_")]
            good_defect_idx = self.class_map['global_defects'].get(f"{product_name}_good", -1)
            
            mask_tensor = torch.full_like(defect_logits, -float('inf'))
            
            if is_defective:
                # Mask out the 'good' class so it MUST pick a real defect
                for idx in valid_defect_indices:
                    if idx != good_defect_idx:
                        mask_tensor[idx] = defect_logits[idx]
                
                defect_idx = torch.argmax(mask_tensor).item()
            else:
                # Force the prediction to be 'good'
                defect_idx = good_defect_idx
                
            defect_name = self.idx_to_global_defect[defect_idx]
            defect_type = defect_name.replace(f"{product_name}_", "")
            
        # Stage 5 & 8: Generate segmentation mask and Grad-CAM
        if is_defective:
            # We enable gradients for Grad-CAM
            input_tensor.requires_grad = True
            heatmap, mask, visualization = self.explainer.generate_heatmap(input_tensor, defect_idx, orig_img_resized)
            
            # Stage 6: Calculate Statistics
            stats = self.calculate_statistics(mask)
            
            # Stage 7: Severity Assessment
            severity = self.assess_severity(stats['defect_percentage'])
        else:
            heatmap = np.zeros((self.img_size, self.img_size))
            mask = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
            visualization = orig_img_resized.copy()
            stats = self.calculate_statistics(mask)
            severity = "None"
            defect_type = "Good"

        # Stage 9: Final Inspection Report
        report = {
            'Product Category': product_name,
            'Pass / Fail Decision': 'Fail' if is_defective else 'Pass',
            'Defect Type': defect_type,
            'Confidence Score': float(is_defect_score) if is_defective else float(1.0 - is_defect_score),
            'Severity Level': severity,
            'Statistics': stats
        }
        
        return report, mask, visualization
