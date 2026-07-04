import os
import json
import random
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from collections import defaultdict

# Cache resolved data configs so we don't re-create dummy models
_DATA_CONFIG_CACHE = {}

def _get_data_config(backbone_name):
    """Get and cache the timm data config for a given backbone."""
    if backbone_name not in _DATA_CONFIG_CACHE:
        dummy_model = timm.create_model(backbone_name, pretrained=False, num_classes=0)
        _DATA_CONFIG_CACHE[backbone_name] = resolve_data_config({}, model=dummy_model)
        del dummy_model
    return _DATA_CONFIG_CACHE[backbone_name]


class MVTecDataset(Dataset):
    def __init__(self, data_dir, image_paths, mask_paths, product_labels, defect_labels, is_defect, backbone_name='resnet50', is_train=True, aug_config=None):
        self.data_dir = data_dir
        self.is_train = is_train

        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.product_labels = product_labels
        self.defect_labels = defect_labels
        self.is_defect = is_defect

        # Get the exact data config for the chosen backbone (cached)
        data_config = _get_data_config(backbone_name)
        
        # Save img_size for mask processing
        self.img_size = data_config['input_size'][-1]
        
        # Create transforms directly from timm (handles size, mean, std automatically)
        # We always use is_training=False here to get the clean Base transform (Resize + Normalize)
        self.base_transform = create_transform(**data_config, is_training=False)
        
        self.texture_classes = {'carpet', 'grid', 'leather', 'tile', 'wood'}
        
        # Domain-Specific Augmentations (applied to PIL image before base_transform)
        if self.is_train:
            aug_config = aug_config or {}
            tex_cfg = aug_config.get('texture', {'rotation_degrees': 90, 'brightness': 0.2, 'contrast': 0.2})
            obj_cfg = aug_config.get('object', {'affine_degrees': 5, 'translate': [0.05, 0.05], 'scale': [0.95, 1.05], 'brightness': 0.1, 'contrast': 0.1})
            
            self.texture_aug = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(tex_cfg.get('rotation_degrees', 90)),
                transforms.ColorJitter(brightness=tex_cfg.get('brightness', 0.2), contrast=tex_cfg.get('contrast', 0.2))
            ])
            self.object_aug = transforms.Compose([
                transforms.RandomAffine(
                    degrees=obj_cfg.get('affine_degrees', 5), 
                    translate=tuple(obj_cfg.get('translate', [0.05, 0.05])), 
                    scale=tuple(obj_cfg.get('scale', [0.95, 1.05]))
                ),
                transforms.ColorJitter(brightness=obj_cfg.get('brightness', 0.1), contrast=obj_cfg.get('contrast', 0.1))
            ])

        self.mask_transform = transforms.Compose([
            transforms.Resize((self.img_size, self.img_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # Ensure image is RGB (compatible with all 3-channel timm models)
        image = Image.open(img_path).convert('RGB')
        
        # Apply Domain-Specific Augmentations if training
        if self.is_train:
            # We need the product name to determine texture vs object
            # Product name is in the image path: .../Dataset/leather/train/good/...
            parts = img_path.split(os.sep)
            # Find 'train' or 'test' in path, the product is the directory before it
            if 'train' in parts:
                prod_name = parts[parts.index('train') - 1]
            elif 'test' in parts:
                prod_name = parts[parts.index('test') - 1]
            else:
                prod_name = 'unknown'
                
            if prod_name in self.texture_classes:
                image = self.texture_aug(image)
            else:
                image = self.object_aug(image)
                
        # Apply base normalization and tensor conversion
        if self.base_transform:
            image = self.base_transform(image)
            
        mask_path = self.mask_paths[idx]
        if mask_path is not None and os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')
            mask = self.mask_transform(mask)
        else:
            mask = torch.zeros((1, self.img_size, self.img_size))

        product_label = torch.tensor(self.product_labels[idx], dtype=torch.long)
        defect_label = torch.tensor(self.defect_labels[idx], dtype=torch.long)
        is_defect_val = torch.tensor(self.is_defect[idx], dtype=torch.float32)

        return {
            'image': image,
            'mask': mask,
            'product_label': product_label,
            'defect_label': defect_label,
            'is_defect': is_defect_val,
            'image_path': img_path
        }


def build_class_map(data_dir):
    """Dynamically scan the dataset folder to build product and defect class mappings."""
    products = [d for d in sorted(os.listdir(data_dir)) if os.path.isdir(os.path.join(data_dir, d))]
    product_idx_map = {prod: idx for idx, prod in enumerate(products)}
    global_defect_classes = []
    product_defect_map = {}
    
    for prod in products:
        test_path = os.path.join(data_dir, prod, 'test')
        if not os.path.exists(test_path):
            continue
        defect_types = sorted([d for d in os.listdir(test_path) if os.path.isdir(os.path.join(test_path, d))])
        product_defect_map[prod] = defect_types
        for defect in defect_types:
            global_defect_classes.append(f"{prod}_{defect}")

    global_defect_idx_map = {cls: idx for idx, cls in enumerate(global_defect_classes)}
    return {
        "products": product_idx_map,
        "product_defects": product_defect_map,
        "global_defects": global_defect_idx_map
    }


def get_dataloaders(config, backbone_name=None):
    """Build train and validation dataloaders from the MVTec AD dataset."""
    if backbone_name is None:
        backbone_name = config['model']['backbone']
        
    data_dir = config['dataset']['path']
    batch_size = config['dataset']['batch_size']
    num_workers = config['dataset']['num_workers']
    val_split = config['training'].get('val_split', 0.2)

    class_map = build_class_map(data_dir)
    products = class_map['products']
    global_defects = class_map['global_defects']

    all_image_paths = []
    all_mask_paths = []
    all_product_labels = []
    all_defect_labels = []
    all_is_defect = []

    for prod_name, prod_idx in products.items():
        prod_dir = os.path.join(data_dir, prod_name)
        
        # Load good images from train/good
        train_good_dir = os.path.join(prod_dir, 'train', 'good')
        if os.path.exists(train_good_dir):
            for img_name in sorted(os.listdir(train_good_dir)):
                if img_name.endswith(('.png', '.jpg')):
                    all_image_paths.append(os.path.join(train_good_dir, img_name))
                    all_mask_paths.append(None)
                    all_product_labels.append(prod_idx)
                    all_defect_labels.append(global_defects.get(f"{prod_name}_good", 0))
                    all_is_defect.append(0)

        # Load all images from test (good + all defect types)
        test_dir = os.path.join(prod_dir, 'test')
        gt_dir = os.path.join(prod_dir, 'ground_truth')
        if os.path.exists(test_dir):
            for def_type in sorted(os.listdir(test_dir)):
                def_dir = os.path.join(test_dir, def_type)
                if not os.path.isdir(def_dir):
                    continue
                for img_name in sorted(os.listdir(def_dir)):
                    if img_name.endswith(('.png', '.jpg')):
                        all_image_paths.append(os.path.join(def_dir, img_name))
                        all_product_labels.append(prod_idx)
                        all_defect_labels.append(global_defects.get(f"{prod_name}_{def_type}", 0))
                        
                        if def_type == 'good':
                            all_mask_paths.append(None)
                            all_is_defect.append(0)
                        else:
                            all_is_defect.append(1)
                            mask_path = os.path.join(gt_dir, def_type, img_name.split('.')[0] + '_mask.png')
                            all_mask_paths.append(mask_path if os.path.exists(mask_path) else None)

    print(f"  Total images found: {len(all_image_paths)}")

    # Stratified Split by Defect Type
    defect_to_indices = defaultdict(list)
    for i, def_idx in enumerate(all_defect_labels):
        defect_to_indices[def_idx].append(i)
        
    train_indices = []
    val_indices = []
    
    random.seed(42)
    for def_idx, idxs in defect_to_indices.items():
        random.shuffle(idxs)
        split = int(len(idxs) * (1 - val_split))
        train_indices.extend(idxs[:split])
        val_indices.extend(idxs[split:])
        
    # Shuffle the final lists to ensure batches are mixed
    random.shuffle(train_indices)
    random.shuffle(val_indices)

    def get_subset(idx_list):
        return (
            [all_image_paths[i] for i in idx_list],
            [all_mask_paths[i] for i in idx_list],
            [all_product_labels[i] for i in idx_list],
            [all_defect_labels[i] for i in idx_list],
            [all_is_defect[i] for i in idx_list]
        )

    train_data = get_subset(train_indices)
    val_data = get_subset(val_indices)

    train_dataset = MVTecDataset(data_dir, *train_data, backbone_name=backbone_name, is_train=True, aug_config=config.get('augmentations', {}))
    val_dataset = MVTecDataset(data_dir, *val_data, backbone_name=backbone_name, is_train=False, aug_config=config.get('augmentations', {}))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"  Train: {len(train_dataset)} images | Val: {len(val_dataset)} images")

    return train_loader, val_loader, class_map
