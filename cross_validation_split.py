import os
import numpy as np
from sklearn.model_selection import KFold
import torch
from torch.utils.data import Subset
import json
import datetime


def create_cross_validation_splits(dataset, config, num_folds=5, seed=42):
    """
    创建5折交叉验证的数据划分
    """
    # 创建保存划分的目录
    fold_dir = os.path.join(config.work_dir, 'cross_validation', 'folds')
    os.makedirs(fold_dir, exist_ok=True)

    # 生成所有样本的索引
    indices = list(range(len(dataset)))

    # 创建KFold划分
    kfold = KFold(n_splits=num_folds, shuffle=True, random_state=seed)

    folds_info = {}

    for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(indices)):
        fold_info = {
            'fold': fold_idx + 1,
            'train_indices': train_indices.tolist(),
            'val_indices': val_indices.tolist(),
            'num_train': len(train_indices),
            'num_val': len(val_indices),
            'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        # 保存划分信息到文件
        fold_file = os.path.join(fold_dir, f'fold_{fold_idx + 1}.json')
        with open(fold_file, 'w') as f:
            json.dump(fold_info, f, indent=2)

        folds_info[f'fold_{fold_idx + 1}'] = fold_info

        print(f'Fold {fold_idx + 1}: Train={len(train_indices)}, Val={len(val_indices)}')

    # 保存所有折的汇总信息
    summary_file = os.path.join(fold_dir, 'folds_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(folds_info, f, indent=2)

    return folds_info


def get_fold_datasets(dataset, fold_info, train_transform, val_transform):
    """
    根据划分信息创建训练集和验证集
    """
    train_indices = fold_info['train_indices']
    val_indices = fold_info['val_indices']

    # 创建训练集子集（应用训练数据增强）
    train_subset = Subset(dataset, train_indices)
    # 注意：Subset会保留原始数据集的transform，我们需要动态设置
    # 这里通过自定义DatasetWrapper来解决

    # 创建验证集子集（应用验证数据增强）
    val_subset = Subset(dataset, val_indices)

    return train_subset, val_subset


class TransformSubset(torch.utils.data.Dataset):
    """
    包装Subset以支持动态transform
    """

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, idx):
        img, target = self.subset[idx]
        if self.transform:
            img, target = self.transform(img, target)
        return img, target

    def __len__(self):
        return len(self.subset)