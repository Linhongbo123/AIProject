import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import glob
import argparse
from torch.utils.tensorboard import SummaryWriter
from model import MahjongModel
from evaluate import Evaluator

parser = argparse.ArgumentParser(description='Train Mahjong Model')
parser.add_argument('--dataset_path', type=str, default='../dataset', help='path to dataset folder')
parser.add_argument('--model_save_path', type=str, default='./models_gaoshou_1/mahjong_model', help='model save path')
parser.add_argument('--load_model', type=str, default=None, help='path to load pretrained model')
parser.add_argument('--batch_size', type=int, default=512, help='batch size')
parser.add_argument('--epochs', type=int, default=10, help='number of epochs')
parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
parser.add_argument('--log_dir', type=str, default='./logs/my_training_gaoshou_1', help='tensorboard log directory')
parser.add_argument('--save_interval', type=int, default=3000, help='save model every N steps')
parser.add_argument('--val_split', type=float, default=0.01, help='validation split ratio')
args = parser.parse_args()


class MahjongDataset(Dataset):
    def __init__(self, dataset_path, kind='play', val_split=0.1, is_train=True):
        """
        Args:
            dataset_path: 数据集文件夹路径
            kind: 'play', 'action', or 'claim'
            val_split: 验证集比例
            is_train: True为训练集，False为验证集
        """
        self.kind = kind
        self.data = {
            'tile_feats': [],
            'game_feats': [],
            'mask': [],
            'target': []
        }
        
        # 加载所有该类型的数据集文件
        pattern = f'{dataset_path}/{kind}_dataset_*.npz'
        files = sorted(glob.glob(pattern))
        
        print(f'Loading {kind} dataset from {len(files)} files...')
        for file in files:
            data = np.load(file)
            self.data['tile_feats'].append(data['tile_feats'])
            self.data['game_feats'].append(data['game_feats'])
            self.data['mask'].append(data['mask'])
            self.data['target'].append(data['target'])
        
        # 合并所有数据
        self.data['tile_feats'] = np.concatenate(self.data['tile_feats'], axis=0)
        self.data['game_feats'] = np.concatenate(self.data['game_feats'], axis=0)
        self.data['mask'] = np.concatenate(self.data['mask'], axis=0)
        self.data['target'] = np.concatenate(self.data['target'], axis=0)
        
        # 切分训练集和验证集
        total_samples = len(self.data['target'])
        indices = np.arange(total_samples)
        np.random.seed(42)  # 固定随机种子保证可复现
        np.random.shuffle(indices)
        
        val_size = int(total_samples * val_split)
        if is_train:
            self.indices = indices[val_size:]
            print(f'{kind} training set: {len(self.indices)} samples')
        else:
            self.indices = indices[:val_size]
            print(f'{kind} validation set: {len(self.indices)} samples')
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        return {
            'tile_feats': torch.FloatTensor(self.data['tile_feats'][real_idx]),
            'game_feats': torch.FloatTensor(self.data['game_feats'][real_idx]),
            'mask': torch.FloatTensor(self.data['mask'][real_idx]),
            'target': torch.LongTensor([self.data['target'][real_idx]])[0]
        }


class Trainer:
    def __init__(self, model, dataset_path, device, args):
        self.model = model.to(device)
        self.device = device
        self.args = args
        
        # 加载训练集和验证集
        print('='*80)
        print('Loading datasets...')
        self.train_datasets = {
            'play': MahjongDataset(dataset_path, 'play', args.val_split, is_train=True),
            'action': MahjongDataset(dataset_path, 'action', args.val_split, is_train=True),
            'claim': MahjongDataset(dataset_path, 'claim', args.val_split, is_train=True)
        }
        
        self.val_datasets = {
            'play': MahjongDataset(dataset_path, 'play', args.val_split, is_train=False),
            'action': MahjongDataset(dataset_path, 'action', args.val_split, is_train=False),
            'claim': MahjongDataset(dataset_path, 'claim', args.val_split, is_train=False)
        }
        
        # 创建训练DataLoader
        self.train_dataloaders = {
            kind: DataLoader(
                dataset, 
                batch_size=args.batch_size, 
                shuffle=True, 
                num_workers=0,
                pin_memory=True
            )
            for kind, dataset in self.train_datasets.items()
        }
        
        # 创建验证DataLoader
        self.val_dataloaders = {
            kind: DataLoader(
                dataset, 
                batch_size=args.batch_size, 
                shuffle=False, 
                num_workers=0,
                pin_memory=True
            )
            for kind, dataset in self.val_datasets.items()
        }
        
        # 动作类型的loss权重
        self.action_weights = torch.FloatTensor([1, 1, 8, 5, 5, 5, 5, 5]).to(device)
        

        # 优化器
        self.optimizer = optim.Adam(model.parameters(), lr=args.lr)
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=args.log_dir)
        
        self.global_step = 0
        print('='*80)
    
    def train_epoch(self, epoch):
        self.model.train()
        
        # 训练每种类型的数据
        for kind in ['play', 'action', 'claim']:
            dataloader = self.train_dataloaders[kind]
            total_loss = 0
            correct = 0
            total = 0
            
            print(f'\nEpoch {epoch+1} - Training {kind}...')
            
            for batch_idx, batch in enumerate(dataloader):
                tile_feats = batch['tile_feats'].to(self.device)
                game_feats = batch['game_feats'].to(self.device)
                mask = batch['mask'].to(self.device)
                target = batch['target'].to(self.device)
                
                # 前向传播
                self.optimizer.zero_grad()
                logits = self.model(tile_feats, game_feats, kind, mask)
                
                # 计算loss
                # if kind == 'action':
                #     loss = nn.CrossEntropyLoss(weight=self.action_weights)(logits, target)
                # else:
                loss = nn.CrossEntropyLoss()(logits, target)
                
                # 反向传播
                loss.backward()
                self.optimizer.step()
                
                # 统计
                total_loss += loss.item()
                pred = logits.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)
                
                self.global_step += 1
                
                # 记录到TensorBoard
                if batch_idx % 10 == 0:
                    self.writer.add_scalar(f'Train/{kind}_Loss', loss.item(), self.global_step)
                    self.writer.add_scalar(f'Train/{kind}_Accuracy', (pred == target).float().mean().item(), self.global_step)
                
                # 显示进度
                if batch_idx % 100 == 0:
                    print(f'\r  Batch {batch_idx}/{len(dataloader)} - Loss: {loss.item():.4f} - Acc: {correct/total:.4f}', end='', flush=True)
                
                # 保存模型
                if self.global_step % self.args.save_interval == 0:
                    self.save_checkpoint(f'checkpoint_step_{self.global_step}.pth')
            
            # Epoch统计
            avg_loss = total_loss / len(dataloader)
            accuracy = correct / total
            print(f'\n  {kind} - Avg Loss: {avg_loss:.4f} - Accuracy: {accuracy:.4f}')
            
            self.writer.add_scalar(f'Train/{kind}_Epoch_Loss', avg_loss, epoch)
            self.writer.add_scalar(f'Train/{kind}_Epoch_Accuracy', accuracy, epoch)
    
    def save_checkpoint(self, filename=None):
        if filename is None:
            filename = self.args.model_save_path
        else:
            filename = os.path.join(os.path.dirname(self.args.model_save_path), filename)
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'global_step': self.global_step
        }
        torch.save(checkpoint, filename)
        print(f'\nModel saved to {filename}')
    
    def load_checkpoint(self, path):
        print(f'Loading model from {path}...')
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint.get('global_step', 0)
        print(f'Model loaded (global_step: {self.global_step})')


def main():
    # 设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 创建模型
    model = MahjongModel(
        tile_feat_depth=14,
        num_game_feats=24,
        num_tiles=34,
        num_actions=8
    )
    
    # 创建训练器
    trainer = Trainer(model, args.dataset_path, device, args)
    
    # 加载预训练模型（如果指定）
    if args.load_model:
        trainer.load_checkpoint(args.load_model)
    
    # 创建评估器
    evaluator = Evaluator(model, trainer.val_dataloaders, device, trainer.action_weights, trainer.writer)
    
    # 训练
    print('\n' + '='*80)
    print('Start Training...')
    print('='*80)
    
    for epoch in range(args.epochs):
        print(f'\n{"="*80}')
        print(f'Epoch {epoch+1}/{args.epochs}')
        print(f'{"="*80}')
        
        # 训练
        trainer.train_epoch(epoch)
        
        # 验证
        evaluator.evaluate(epoch)
        
        # 每个epoch结束保存模型
        trainer.save_checkpoint(f'model_epoch_{epoch+1}.pth')
    
    # 保存最终模型
    trainer.save_checkpoint()
    
    print('\n' + '='*80)
    print('Training Complete!')
    print(f'Final model saved to {args.model_save_path}')
    print('='*80)
    
    trainer.writer.close()


if __name__ == '__main__':
    main()
