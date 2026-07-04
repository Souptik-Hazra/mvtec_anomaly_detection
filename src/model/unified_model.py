import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class UnifiedModel(nn.Module):
    def __init__(self, num_products=15, num_global_defects=100, backbone_name='swin_base_patch4_window7_224', pretrained=True, drop_rate=0.1):
        super(UnifiedModel, self).__init__()
        
        self.mc_dropout = False # Flag for Monte-Carlo Dropout during inference
        self.drop_rate = drop_rate
        
        # Load pre-trained model from timm, excluding the classifier head
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, drop_rate=drop_rate)
        
        # Get feature dimension dynamically based on the backbone
        if hasattr(self.backbone, 'num_features'):
            self.num_features = self.backbone.num_features
        else:
            # Fallback for some models
            with torch.no_grad():
                dummy_input = torch.zeros(1, 3, 224, 224)
                self.num_features = self.backbone(dummy_input).shape[1]
        
        # Head 1: Product Identification (15 classes)
        self.product_head = nn.Sequential(
            nn.Linear(self.num_features, 512),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(512, num_products)
        )
        
        # Head 2: Good / Defective Binary Classification
        self.is_defect_head = nn.Sequential(
            nn.Linear(self.num_features, 256),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(256, 1)
        )
        
        # Defect Head is now conditioned on the Product Head output (Hierarchical)
        self.defect_head = nn.Sequential(
            nn.Linear(self.num_features + num_products, 512),
            nn.ReLU(),
            nn.Dropout(drop_rate),
            nn.Linear(512, num_global_defects)
        )

    def forward(self, x):
        # Extract features (B, C)
        features = self.backbone(x)
        
        # Apply MC Dropout for OOD Calibration if enabled (even during eval mode)
        if not self.training and self.mc_dropout:
            features = F.dropout(features, p=self.drop_rate, training=True)
            
        product_logits = self.product_head(features)
        is_defect_logits = self.is_defect_head(features)
        
        # Condition defect head on the predicted product
        defect_input = torch.cat([features, product_logits], dim=1)
        defect_logits = self.defect_head(defect_input)
        
        return {
            'product_logits': product_logits,
            'is_defect_logits': is_defect_logits,
            'defect_logits': defect_logits,
            'features': features # Useful for some downstream tasks
        }

if __name__ == '__main__':
    # Test model forward pass
    for backbone in ['resnet50', 'densenet121', 'efficientnet_b0', 'swin_base_patch4_window7_224']:
        print(f"Testing {backbone}...")
        model = UnifiedModel(num_products=15, num_global_defects=70, backbone_name=backbone)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        print("Success, feature dim:", model.num_features)
