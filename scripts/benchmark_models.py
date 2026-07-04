import os
import sys
# Add project root to python path so 'src' can be imported when running script directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
import copy
import yaml
import torch
import time
from src.model.unified_model import UnifiedModel
from src.dataset.dataloader import get_dataloaders
from src.engine import Trainer, Evaluator

def run_real_benchmark():
    models_to_test = [
        'resnet50',
        'densenet121',
        'efficientnet_b0',
        'vit_base_patch16_224',
        'swin_base_patch4_window7_224'
    ]
    
    print("="*60)
    print("  MVTec AD Multi-Model Benchmark")
    print("  Training and evaluating 5 architectures")
    print("="*60)
    
    with open('config.yaml', 'r') as f:
        base_config = yaml.safe_load(f)
        
    # Get class map sizes once (build_class_map is deterministic)
    _, _, class_map = get_dataloaders(base_config, backbone_name=models_to_test[0])
    num_products = len(class_map['products'])
    num_global_defects = len(class_map['global_defects'])
    
    print(f"\nDataset: {num_products} products, {num_global_defects} global defect classes\n")
    
    results = {}
    
    for backbone in models_to_test:
        # Deep copy config so each model gets its own paths
        config = copy.deepcopy(base_config)
        config['training']['checkpoint_dir'] = f"weights/{backbone}"
        config['training']['log_dir'] = f"outputs/logs/{backbone}"
        
        print(f"\n{'='*60}")
        print(f"  MODEL: {backbone}")
        print(f"{'='*60}")
        
        try:
            # 1. Get dataloaders with correct transforms for THIS backbone
            train_loader, val_loader, _ = get_dataloaders(config, backbone_name=backbone)
            print(f"  Train samples: {len(train_loader.dataset)} | Val samples: {len(val_loader.dataset)}")
            
            # 2. Initialize model
            model = UnifiedModel(
                num_products=num_products,
                num_global_defects=num_global_defects,
                backbone_name=backbone,
                pretrained=True
            )
            params_m = sum(p.numel() for p in model.parameters()) / 1_000_000
            print(f"  Parameters: {params_m:.1f}M")
            
            # 3. Train the model (pass backbone_name and class_map so they get saved in checkpoint)
            trainer = Trainer(model, train_loader, val_loader, config, 
                            backbone_name=backbone, class_map=class_map)
            trainer.train()
            
            # 4. Load best weights for evaluation
            best_weights = os.path.join(config['training']['checkpoint_dir'], "best_model.pth")
            if os.path.exists(best_weights):
                model.load_state_dict(torch.load(best_weights, map_location='cpu'))
                print(f"  Loaded best checkpoint from {best_weights}")
            
            # 5. Evaluate
            eval_start = time.time()
            evaluator = Evaluator(model, val_loader, config)
            metrics = evaluator.evaluate()
            eval_end = time.time()
            
            # Calculate inference time per image
            total_images = len(val_loader.dataset)
            inference_time_ms = ((eval_end - eval_start) / max(total_images, 1)) * 1000
            
            # 6. Store results
            results[backbone] = {
                'accuracy': round(metrics['defect_accuracy'], 4),
                'f1_score': round(metrics['defect_f1'], 4),
                'product_accuracy': round(metrics['product_accuracy'], 4),
                'is_defect_accuracy': round(metrics['is_defect_accuracy'], 4),
                'inference_time_ms': round(inference_time_ms, 2),
                'params_m': round(params_m, 1)
            }
            
            # 7. Save per-model evaluation report
            model_report_path = os.path.join(config['training']['checkpoint_dir'], "evaluation_report.json")
            with open(model_report_path, 'w') as f:
                json.dump({
                    'backbone': backbone,
                    'metrics': {k: round(v, 4) for k, v in metrics.items()},
                    'params_m': round(params_m, 1),
                    'inference_time_ms': round(inference_time_ms, 2)
                }, f, indent=2)
            
            print(f"\n  ✓ {backbone} complete: Accuracy={metrics['defect_accuracy']:.2%} F1={metrics['defect_f1']:.4f}")
            print(f"  Saved: checkpoint, class_map, training_history, evaluation_report")
            
            # Save intermediate benchmark results (crash safety)
            os.makedirs('outputs', exist_ok=True)
            with open('outputs/benchmark_results.json', 'w') as f:
                json.dump(results, f, indent=4)
                
            # Free GPU memory before next model
            del model, trainer, evaluator
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            
        except Exception as e:
            import traceback
            print(f"\n  ✗ FAILED: {backbone}")
            traceback.print_exc()
            results[backbone] = {'error': str(e)}
            
    # Final save
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    # Save a master summary of all trained models for easy reloading
    model_registry = {}
    for backbone in models_to_test:
        ckpt_path = f"weights/{backbone}/best_checkpoint.pth"
        if os.path.exists(ckpt_path):
            model_registry[backbone] = {
                'checkpoint_path': ckpt_path,
                'metrics': results.get(backbone, {}),
            }
    with open('outputs/model_registry.json', 'w') as f:
        json.dump(model_registry, f, indent=2)
    print(f"\n  Model registry saved to outputs/model_registry.json")
        
    print("\n" + "="*60)
    print("  BENCHMARK COMPLETE")
    print("="*60)
    for name, res in results.items():
        if 'error' not in res:
            print(f"  {name:35s} → Acc: {res['accuracy']:.2%}  F1: {res['f1_score']:.4f}  Params: {res['params_m']}M")
        else:
            print(f"  {name:35s} → FAILED: {res['error']}")
    print("="*60)
    print("\nAll model checkpoints saved under weights/<backbone_name>/")
    print("Each folder contains:")
    print("  - best_checkpoint.pth       (full checkpoint: weights + metadata + class_map)")
    print("  - best_model.pth            (lightweight state_dict only)")
    print("  - latest_checkpoint.pth     (latest epoch checkpoint)")
    print("  - training_history.json     (per-epoch metrics)")
    print("  - class_map.json            (product & defect mappings)")
    print("  - evaluation_report.json    (final test metrics)")

if __name__ == "__main__":
    run_real_benchmark()
