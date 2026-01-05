"""
评估模块：用于验证模型性能，计算精确率、召回率、F1分数
"""

import torch
import torch.nn as nn
import numpy as np


class Evaluator:
    def __init__(self, model, val_dataloaders, device, action_weights, writer=None):
        """
        Args:
            model: 训练的模型
            val_dataloaders: 验证集 DataLoader 字典 {'play': loader, 'action': loader, 'claim': loader}
            device: 设备 (cuda/cpu)
            action_weights: action 类型的 loss 权重
            writer: TensorBoard writer (可选)
        """
        self.model = model
        self.val_dataloaders = val_dataloaders
        self.device = device
        self.action_weights = action_weights
        self.writer = writer
        
        # 动作类型名称
        self.action_names = ['PASS', 'PLAY', 'HU', 'MINGGANG', 'ANGANG', 'BUGANG', 'PENG', 'CHI']
    
    def evaluate(self, epoch):
        """评估模型在验证集上的性能"""
        self.model.eval()
        
        print(f'\n{"="*80}')
        print(f'Validation - Epoch {epoch+1}')
        print(f'{"="*80}')
        
        with torch.no_grad():
            for kind in ['play', 'action', 'claim']:
                print(f'\nValidating {kind}...')
                
                # 收集所有预测和真实标签
                all_preds = []
                all_targets = []
                total_loss = 0
                
                dataloader = self.val_dataloaders[kind]
                
                for batch_idx, batch in enumerate(dataloader):
                    tile_feats = batch['tile_feats'].to(self.device)
                    game_feats = batch['game_feats'].to(self.device)
                    mask = batch['mask'].to(self.device)
                    target = batch['target'].to(self.device)
                    
                    # 前向传播
                    logits = self.model(tile_feats, game_feats, kind, mask)
                    
                    
                    loss = nn.CrossEntropyLoss()(logits, target)
                    
                    total_loss += loss.item()
                    
                    # 预测
                    pred = logits.argmax(dim=1)
                    all_preds.extend(pred.cpu().numpy())
                    all_targets.extend(target.cpu().numpy())
                
                # 转换为 numpy 数组
                all_preds = np.array(all_preds)
                all_targets = np.array(all_targets)
                
                # 计算整体指标
                avg_loss = total_loss / len(dataloader)
                accuracy = (all_preds == all_targets).mean()
                
                print(f'  Loss: {avg_loss:.4f} - Accuracy: {accuracy:.4f}')
                
                # 记录到 TensorBoard - 各个头的精度和损失
                if self.writer:
                    self.writer.add_scalar(f'Val/{kind}_Loss', avg_loss, epoch)
                    self.writer.add_scalar(f'Val/{kind}_Accuracy', accuracy, epoch)
                
                # 对于 action 类型，计算详细的分类指标（召回率、精确率、F1）
                if kind == 'action':
                    self._evaluate_action_details(all_preds, all_targets, epoch)
        
        print(f'{"="*80}\n')
    
    def _evaluate_action_details(self, all_preds, all_targets, epoch):
        """评估 action 类型的详细指标 - 每个动作的召回率、精确率、F1"""
        # 转换为torch tensor用于计算
        preds_tensor = torch.from_numpy(all_preds)
        targets_tensor = torch.from_numpy(all_targets)
        
        # 打印表头
        print(f'\n  {"Action":<12} {"Precision":<12} {"Recall":<12} {"F1":<12} {"Support":<12}')
        print(f'  {"-"*60}')
        
        # 计算每个动作的指标
        for i, name in enumerate(self.action_names):
            # 召回率（Recall）：真实为i且预测正确的比例
            true_mask = targets_tensor == i
            true_count = true_mask.sum().item()
            
            # 精确率（Precision）：预测为i且预测正确的比例
            pred_mask = preds_tensor == i
            pred_count = pred_mask.sum().item()
            
            # 计算召回率
            if true_count > 0:
                tp_count = (preds_tensor[true_mask] == i).sum().item()
                recall = tp_count / true_count
            else:
                recall = 0.0
            
            # 计算精确率
            if pred_count > 0:
                tp_count = (targets_tensor[pred_mask] == i).sum().item()
                precision = tp_count / pred_count
            else:
                precision = 0.0
            
            
            # 打印指标
            print(f'  {name:<12} {precision:<12.4f} {recall:<12.4f} {true_count:<8} {pred_count:<8}')
            
            # 记录到 TensorBoard - 各个动作的召回率、精确率、F1
            if self.writer:
                self.writer.add_scalar(f'Val_Action/{name}_Precision', precision, epoch)
                self.writer.add_scalar(f'Val_Action/{name}_Recall', recall, epoch)




# 独立评估脚本
def standalone_evaluate(model_path, dataset_path, device='cuda', val_split=0.1, batch_size=512):
    """
    独立评估脚本，可以单独运行评估已训练的模型
    
    Usage:
        python evaluate.py --model_path ../models/mahjong_model.pth --dataset_path ../dataset
    """
    import sys
    import os
    sys.path.append(os.path.dirname(__file__))
    from model import MahjongModel
    from train import MahjongDataset
    from torch.utils.data import DataLoader
    
    # 加载模型
    print(f'Loading model from {model_path}...')
    model = MahjongModel(
        tile_feat_depth=14,
        num_game_feats=24,
        num_tiles=34,
        num_actions=8
    )
    
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint['model'])
    
    model = model.to(device)
    model.eval()
    
    # 加载验证集
    print('Loading validation datasets...')
    val_datasets = {
        'play': MahjongDataset(dataset_path, 'play', val_split, is_train=False),
        'action': MahjongDataset(dataset_path, 'action', val_split, is_train=False),
        'claim': MahjongDataset(dataset_path, 'claim', val_split, is_train=False)
    }
    
    val_dataloaders = {
        kind: DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        for kind, dataset in val_datasets.items()
    }
    
    # 评估（不使用权重）
    action_weights = None
    
    evaluator = Evaluator(model, val_dataloaders, device, action_weights, writer=None)
    
    evaluator.evaluate(epoch=0)
    
    print('Evaluation complete!')


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Mahjong Model')
    parser.add_argument('--model_path', type=str, required=True, help='path to trained model')
    parser.add_argument('--dataset_path', type=str, default='../dataset', help='path to dataset folder')
    parser.add_argument('--val_split', type=float, default=0.1, help='validation split ratio')
    parser.add_argument('--batch_size', type=int, default=512, help='batch size')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    standalone_evaluate(args.model_path, args.dataset_path, device, args.val_split, args.batch_size)
