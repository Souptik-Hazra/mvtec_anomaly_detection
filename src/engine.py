import os
import copy
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report, precision_recall_curve
from tqdm import tqdm

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss

class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss

class Trainer:
    """
    Multi-task trainer with:
    - Two-phase training (freeze backbone → fine-tune all)
    - Gradient clipping
    - Early stopping
    - Per-epoch accuracy tracking
    - TensorBoard logging
    - Full checkpoint saving (model + metadata + training state)
    """
    def __init__(self, model, train_loader, val_loader, config, backbone_name=None, class_map=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.epochs = config['training']['epochs']
        self.checkpoint_dir = config['training']['checkpoint_dir']
        self.log_dir = config['training']['log_dir']
        self.backbone_name = backbone_name or config['model']['backbone']
        self.class_map = class_map
        self.config = config
        self.training_history = []
        
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # Loss functions (using Focal Loss to handle extreme class imbalance)
        self.criterion_ce = FocalLoss(gamma=2.0)
        self.criterion_bce = BinaryFocalLoss(gamma=2.0)
        
        # Training hyperparameters
        base_lr = config['training']['lr']
        batch_size = config['dataset']['batch_size']
        # Linear Scaling Rule: scale base LR proportionally to batch size (assuming base_lr tuned for bs=16)
        self.lr = base_lr * (batch_size / 16.0)
        
        self.weight_decay = config['training']['weight_decay']
        self.patience = config['training'].get('patience', 7)
        self.warmup_epochs = config['training'].get('warmup_epochs', 5)
        
        # Phase 1: Freeze backbone, train heads only
        self._freeze_backbone()
        self.optimizer = self._build_optimizer(heads_only=True)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=3, factor=0.5, min_lr=1e-7
        )

    def _freeze_backbone(self):
        for param in self.model.backbone.parameters():
            param.requires_grad = False

    def _unfreeze_backbone(self):
        for param in self.model.backbone.parameters():
            param.requires_grad = True

    def _build_optimizer(self, heads_only=False):
        if heads_only:
            params = list(self.model.product_head.parameters()) + \
                     list(self.model.is_defect_head.parameters()) + \
                     list(self.model.defect_head.parameters())
            return optim.AdamW(params, lr=self.lr * 10, weight_decay=self.weight_decay)
        else:
            param_groups = [
                {'params': self.model.backbone.parameters(), 'lr': self.lr * 0.1},
                {'params': self.model.product_head.parameters(), 'lr': self.lr},
                {'params': self.model.is_defect_head.parameters(), 'lr': self.lr},
                {'params': self.model.defect_head.parameters(), 'lr': self.lr},
            ]
            return optim.AdamW(param_groups, weight_decay=self.weight_decay)

    def compute_loss(self, outputs, batch):
        product_labels = batch['product_label'].to(self.device)
        is_defect_labels = batch['is_defect'].to(self.device)
        defect_labels = batch['defect_label'].to(self.device)
        
        loss_product = self.criterion_ce(outputs['product_logits'], product_labels)
        loss_is_defect = self.criterion_bce(outputs['is_defect_logits'].squeeze(1), is_defect_labels)
        loss_defect = self.criterion_ce(outputs['defect_logits'], defect_labels)
        
        total_loss = loss_product + 2.0 * loss_is_defect + loss_defect
        return total_loss, {
            'loss_product': loss_product.item(),
            'loss_is_defect': loss_is_defect.item(),
            'loss_defect': loss_defect.item(),
            'total_loss': total_loss.item()
        }

    def _compute_accuracy(self, outputs, batch):
        prod_preds = torch.argmax(outputs['product_logits'], dim=1).cpu().numpy()
        prod_labels = batch['product_label'].numpy()
        is_def_probs = torch.sigmoid(outputs['is_defect_logits'].squeeze(1)).cpu().numpy()
        is_def_preds = (is_def_probs > 0.5).astype(int)
        is_def_labels = batch['is_defect'].numpy().astype(int)
        defect_preds = torch.argmax(outputs['defect_logits'], dim=1).cpu().numpy()
        defect_labels = batch['defect_label'].numpy()
        return prod_preds, prod_labels, is_def_preds, is_def_labels, defect_preds, defect_labels

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        all_prod_p, all_prod_l = [], []
        all_def_p, all_def_l = [], []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.epochs} [Train]")
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss, loss_dict = self.compute_loss(outputs, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss_dict['total_loss']
            
            with torch.no_grad():
                pp, pl, _, _, dp, dl = self._compute_accuracy(outputs, batch)
                all_prod_p.extend(pp); all_prod_l.extend(pl)
                all_def_p.extend(dp); all_def_l.extend(dl)
            
            pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})
            step = epoch * len(self.train_loader) + batch_idx
            for k, v in loss_dict.items():
                self.writer.add_scalar(f"Train/{k}", v, step)
                
        avg_loss = total_loss / len(self.train_loader)
        prod_f1 = f1_score(all_prod_l, all_prod_p, average='macro', zero_division=0)
        defect_f1 = f1_score(all_def_l, all_def_p, average='macro', zero_division=0)
        self.writer.add_scalar("Train/product_f1", prod_f1, epoch)
        self.writer.add_scalar("Train/defect_f1", defect_f1, epoch)
        return avg_loss, prod_f1, defect_f1

    def validate(self, epoch):
        self.model.eval()
        total_loss = 0.0
        all_prod_p, all_prod_l = [], []
        all_isdef_scores, all_isdef_l = [], []
        all_def_p, all_def_l = [], []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{self.epochs} [Val]")
            for batch in pbar:
                images = batch['image'].to(self.device)
                outputs = self.model(images)
                loss, loss_dict = self.compute_loss(outputs, batch)
                total_loss += loss_dict['total_loss']
                
                # Get scores instead of 0.5 thresholded predictions for binary head
                is_def_probs = torch.sigmoid(outputs['is_defect_logits'].squeeze(1)).cpu().numpy()
                is_def_labels = batch['is_defect'].numpy().astype(int)
                
                # We still need the others from _compute_accuracy
                pp, pl, _, _, dp, dl = self._compute_accuracy(outputs, batch)
                all_prod_p.extend(pp); all_prod_l.extend(pl)
                all_isdef_scores.extend(is_def_probs); all_isdef_l.extend(is_def_labels)
                all_def_p.extend(dp); all_def_l.extend(dl)
                pbar.set_postfix({'loss': f"{loss_dict['total_loss']:.4f}"})
                
        # Calculate exact optimal threshold for F1-Score
        precisions, recalls, thresholds = precision_recall_curve(all_isdef_l, all_isdef_scores)
        f1_scores_curve = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = np.argmax(f1_scores_curve)
        optimal_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
        
        # Apply optimal threshold to get binary predictions
        all_isdef_p = (np.array(all_isdef_scores) > optimal_threshold).astype(int)
                
        avg_loss = total_loss / len(self.val_loader)
        prod_f1 = f1_score(all_prod_l, all_prod_p, average='macro', zero_division=0)
        isdef_f1 = f1_score(all_isdef_l, all_isdef_p, average='macro', zero_division=0)
        defect_f1 = f1_score(all_def_l, all_def_p, average='macro', zero_division=0)
        
        self.writer.add_scalar("Val/total_loss", avg_loss, epoch)
        self.writer.add_scalar("Val/product_f1", prod_f1, epoch)
        self.writer.add_scalar("Val/is_defect_f1", isdef_f1, epoch)
        self.writer.add_scalar("Val/defect_f1", defect_f1, epoch)
        
        print(f"  Val Loss: {avg_loss:.4f} | Product F1: {prod_f1:.2%} | Defect F1: {defect_f1:.2%} | Binary F1: {isdef_f1:.2%} (Thresh: {optimal_threshold:.2f})")
        
        return avg_loss, {'product_f1': prod_f1, 'is_defect_f1': isdef_f1, 'defect_f1': defect_f1, 'optimal_threshold': float(optimal_threshold)}

    def _save_full_checkpoint(self, epoch, val_loss, val_metrics, is_best=False):
        """Save a COMPLETE checkpoint: model weights + metadata + class_map + config."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'val_metrics': val_metrics,
            'optimal_threshold': val_metrics.get('optimal_threshold', 0.5),
            'backbone_name': self.backbone_name,
            'num_products': self.model.product_head[-1].out_features,
            'num_global_defects': self.model.defect_head[-1].out_features,
            'class_map': self.class_map,
            'config': self.config,
            'training_history': self.training_history,
        }
        
        # Always save latest
        torch.save(checkpoint, os.path.join(self.checkpoint_dir, "latest_checkpoint.pth"))
        
        if is_best:
            torch.save(checkpoint, os.path.join(self.checkpoint_dir, "best_checkpoint.pth"))
            # Also save a lightweight state_dict-only version for fast loading
            torch.save(self.model.state_dict(), os.path.join(self.checkpoint_dir, "best_model.pth"))

    def train(self):
        best_val_f1 = 0.0
        epochs_without_improvement = 0
        
        for epoch in range(1, self.epochs + 1):
            if epoch == self.warmup_epochs + 1:
                print(f"\n{'='*50}")
                print(f"Phase 2: Unfreezing backbone for fine-tuning (epoch {epoch})")
                print(f"{'='*50}")
                self._unfreeze_backbone()
                self.optimizer = self._build_optimizer(heads_only=False)
                self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    self.optimizer, mode='min', patience=3, factor=0.5, min_lr=1e-7
                )
            
            train_loss, train_prod_acc, train_def_acc = self.train_epoch(epoch)
            val_loss, val_metrics = self.validate(epoch)
            self.scheduler.step(val_loss)
            
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"  Train Loss: {train_loss:.4f} | LR: {current_lr:.2e}")
            
            # Record training history
            self.training_history.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'train_product_f1': train_prod_acc, # variable re-use
                'train_defect_f1': train_def_acc,
                'val_product_f1': val_metrics['product_f1'],
                'val_defect_f1': val_metrics['defect_f1'],
                'val_binary_f1': val_metrics['is_defect_f1'],
                'lr': current_lr,
            })
            
            # Early stopping now tracks the mean F1 score across all tasks
            current_val_f1 = (val_metrics['product_f1'] + val_metrics['defect_f1'] + val_metrics['is_defect_f1']) / 3.0
            is_best = current_val_f1 > best_val_f1
            
            if is_best:
                best_val_f1 = current_val_f1
                epochs_without_improvement = 0
                print(f"  ✓ Saved new best model (Avg Val F1: {best_val_f1:.4f})")
            else:
                epochs_without_improvement += 1
            
            # Save full checkpoint every epoch
            self._save_full_checkpoint(epoch, val_loss, val_metrics, is_best=is_best)
                
            if epochs_without_improvement >= self.patience:
                print(f"\nEarly stopping triggered after {self.patience} epochs without improvement.")
                break
        
        # Save training history as JSON for easy inspection
        history_path = os.path.join(self.checkpoint_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(self.training_history, f, indent=2)
        print(f"  Training history saved to {history_path}")
        
        # Save class_map as standalone JSON for portability
        if self.class_map:
            class_map_path = os.path.join(self.checkpoint_dir, "class_map.json")
            with open(class_map_path, 'w') as f:
                json.dump(self.class_map, f, indent=2)
            print(f"  Class map saved to {class_map_path}")
        
        self.writer.close()
        print(f"Training complete. Best Avg Val F1: {best_val_f1:.4f}")


class Evaluator:
    """Full evaluation with accuracy, F1-score, confusion matrix."""
    def __init__(self, model, dataloader, config):
        self.model = model
        self.dataloader = dataloader
        self.device = torch.device(config['training']['device'] if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.confidence_threshold = config['inference']['confidence_threshold']

    def evaluate(self):
        self.model.eval()
        all_prod_preds, all_prod_labels = [], []
        all_is_defect_preds, all_is_defect_labels = [], []
        all_defect_preds, all_defect_labels = [], []
        
        with torch.no_grad():
            for batch in tqdm(self.dataloader, desc="Evaluating"):
                images = batch['image'].to(self.device)
                outputs = self.model(images)
                all_prod_preds.extend(torch.argmax(outputs['product_logits'], dim=1).cpu().numpy())
                all_prod_labels.extend(batch['product_label'].numpy())
                is_defect_probs = torch.sigmoid(outputs['is_defect_logits'].squeeze(1)).cpu().numpy()
                all_is_defect_preds.extend((is_defect_probs > self.confidence_threshold).astype(int))
                all_is_defect_labels.extend(batch['is_defect'].numpy().astype(int))
                all_defect_preds.extend(torch.argmax(outputs['defect_logits'], dim=1).cpu().numpy())
                all_defect_labels.extend(batch['defect_label'].numpy())
                
        metrics = {
            'product_accuracy': accuracy_score(all_prod_labels, all_prod_preds),
            'product_f1': f1_score(all_prod_labels, all_prod_preds, average='weighted', zero_division=0),
            'is_defect_accuracy': accuracy_score(all_is_defect_labels, all_is_defect_preds),
            'is_defect_f1': f1_score(all_is_defect_labels, all_is_defect_preds, average='weighted', zero_division=0),
            'defect_accuracy': accuracy_score(all_defect_labels, all_defect_preds),
            'defect_f1': f1_score(all_defect_labels, all_defect_preds, average='weighted', zero_division=0),
        }
        
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        print(f"Product Classification  → Accuracy: {metrics['product_accuracy']:.2%}  F1: {metrics['product_f1']:.4f}")
        print(f"Binary Defect Detection → Accuracy: {metrics['is_defect_accuracy']:.2%}  F1: {metrics['is_defect_f1']:.4f}")
        print(f"Defect Type Classification → Accuracy: {metrics['defect_accuracy']:.2%}  F1: {metrics['defect_f1']:.4f}")
        print("="*60)
        
        return metrics


def load_checkpoint(checkpoint_path, device='cpu'):
    """
    Load a full checkpoint and reconstruct the model. 
    Returns (model, class_map, config, training_history).
    No need to know the backbone name or class counts ahead of time.
    """
    from src.model.unified_model import UnifiedModel
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model = UnifiedModel(
        num_products=checkpoint['num_products'],
        num_global_defects=checkpoint['num_global_defects'],
        backbone_name=checkpoint['backbone_name'],
        pretrained=False  # Don't download pretrained weights, we have our own
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    config = checkpoint['config']
    config['inference']['confidence_threshold'] = checkpoint.get('optimal_threshold', 0.5)
    
    return model, checkpoint['class_map'], config, checkpoint.get('training_history', [])
