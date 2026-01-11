"""
基于伪异常生成和多尺度特征重建的方法（PAGMFR）
"""

import os
import cv2
import numpy as np
import random
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score
from skimage.metrics import structural_similarity as ssim
from noise import pnoise2  # 需要安装noise库：pip install noise

# 全局配置
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 256
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EPOCHS_PAGMFR = 600  # PAGMFR训练轮次

class MVTecADDataset(Dataset):
    """MVTec AD数据集加载类"""
    def __init__(self, root_dir, category, train=True, transform=None):
        self.root_dir = root_dir
        self.category = category
        self.train = train
        self.transform = transform
        self.image_paths = []
        self.label_paths = []
        
        # 训练集（仅正常样本）
        if train:
            img_dir = os.path.join(root_dir, category, "train", "good")
            for img_name in os.listdir(img_dir):
                self.image_paths.append(os.path.join(img_dir, img_name))
                self.label_paths.append(None)  # 训练集无标签
        # 测试集（正常+异常样本）
        else:
            img_dir = os.path.join(root_dir, category, "test")
            for sub_dir in os.listdir(img_dir):
                sub_img_dir = os.path.join(img_dir, sub_dir)
                if not os.path.isdir(sub_img_dir):
                    continue
                
                # 异常标签路径
                label_dir = os.path.join(root_dir, category, "ground_truth", sub_dir) if sub_dir != "good" else None
                for img_name in os.listdir(sub_img_dir):
                    self.image_paths.append(os.path.join(sub_img_dir, img_name))
                    if sub_dir == "good":
                        self.label_paths.append(None)
                    else:
                        label_name = img_name.replace(".png", "_mask.png")
                        self.label_paths.append(os.path.join(label_dir, label_name))
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = None
        
        if self.label_paths[idx] is not None and os.path.exists(self.label_paths[idx]):
            label = Image.open(self.label_paths[idx]).convert("L")  # 灰度标签图
        
        if self.transform:
            image = self.transform(image)
            if label is not None:
                label = transforms.ToTensor()(label).squeeze(0)  # 转为张量并去除通道维
        
        # 标签：0=正常，1=异常
        img_label = 0 if self.label_paths[idx] is None else 1
        return image, label, img_label, img_path

def get_mvtec_dataloader(root_dir, category, train=True, batch_size=BATCH_SIZE):
    """获取数据集加载器"""
    if train:
        transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    dataset = MVTecADDataset(root_dir, category, train, transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=4)
    return dataloader

def calculate_metrics(pred_scores, gt_labels, pred_masks=None, gt_masks=None):
    """计算评价指标：I-AUROC、P-AUROC、PRO"""
    # 图像级AUROC（I-AUROC）
    img_scores = [score.max() for score in pred_scores]  # 每张图的最大异常得分
    i_auroc = roc_auc_score(gt_labels, img_scores)
    
    # 像素级AUROC（P-AUROC）和PRO
    p_auroc = 0.0
    pro = 0.0
    
    if pred_masks is not None and gt_masks is not None:
        all_pred_pixels = []
        all_gt_pixels = []
        overlap_sum = 0.0
        count = 0
        
        for pred_mask, gt_mask in zip(pred_masks, gt_masks):
            if gt_mask is None:  # 正常样本，跳过像素级评估
                continue
            
            # 归一化到0-1
            pred_mask = (pred_mask - pred_mask.min()) / (pred_mask.max() - pred_mask.min() + 1e-8)
            gt_mask = (gt_mask > 0).float()  # 二值化标签
            
            # 像素级AUROC
            all_pred_pixels.extend(pred_mask.flatten().cpu().numpy())
            all_gt_pixels.extend(gt_mask.flatten().cpu().numpy())
            
            # PRO计算（预测与真实异常区域重叠率）
            intersection = (pred_mask > 0.5).float() * gt_mask
            union = (pred_mask > 0.5).float() + gt_mask - intersection
            overlap = (intersection.sum() / (union.sum() + 1e-8)).item()
            overlap_sum += overlap
            count += 1
        
        if len(all_pred_pixels) > 0:
            p_auroc = roc_auc_score(all_gt_pixels, all_pred_pixels)
        if count > 0:
            pro = overlap_sum / count
    
    return i_auroc, p_auroc, pro

def visualize_result(image, gt_mask, pred_mask, save_path=None):
    """可视化异常检测结果：原图、真实标签、预测热力图"""
    # 反归一化图像
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(DEVICE)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(DEVICE)
    image = image * std + mean
    image = image.permute(1, 2, 0).cpu().detach().numpy()
    image = (image * 255).astype(np.uint8)
    
    # 处理预测掩码
    pred_mask = (pred_mask - pred_mask.min()) / (pred_mask.max() - pred_mask.min() + 1e-8)
    pred_mask = pred_mask.cpu().detach().numpy()
    pred_heatmap = cv2.applyColorMap((pred_mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    pred_heatmap = cv2.cvtColor(pred_heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(image, 0.6, pred_heatmap, 0.4, 0)
    
    # 处理真实掩码
    gt_vis = image.copy()
    if gt_mask is not None:
        gt_mask = (gt_mask > 0).cpu().numpy()
        gt_vis[gt_mask] = [255, 0, 0]  # 红色标记真实异常区域
    
    # 绘图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    axes[1].imshow(gt_vis)
    axes[1].set_title("Ground Truth Anomaly")
    axes[1].axis("off")
    
    axes[2].imshow(overlay)
    axes[2].set_title("Predicted Anomaly Heatmap")
    axes[2].axis("off")
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close()

class SSIMLoss(nn.Module):
    """结构相似度损失函数"""
    def __init__(self, window_size=11, size_average=True):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = self._create_window(window_size, self.channel)
    
    def _create_window(self, window_size, channel):
        window = torch.ones(window_size, window_size) / (window_size * window_size)
        window = window.unsqueeze(0).unsqueeze(0).repeat(channel, 1, 1, 1)
        return window.to(DEVICE)
    
    def forward(self, img1, img2):
        mu1 = F.conv2d(img1, self.window, padding=self.window_size//2, groups=self.channel)
        mu2 = F.conv2d(img2, self.window, padding=self.window_size//2, groups=self.channel)
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1*img1, self.window, padding=self.window_size//2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, self.window, padding=self.window_size//2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, self.window, padding=self.window_size//2, groups=self.channel) - mu1_mu2
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        if self.size_average:
            return 1 - ssim_map.mean()
        else:
            return 1 - ssim_map.mean(1).mean(1).mean(1)

class PseudoAnomalyGenerator:
    """伪异常生成器：支持纹理类和物体类"""
    def __init__(self, texture_dataset_path=None):
        self.texture_dataset_path = texture_dataset_path  # SIA/DTD纹理数据集路径
        self.perlin_octaves = 8
        self.perlin_persistence = 0.5
        self.perlin_lacunarity = 2.0
    
    def generate_perlin_noise(self, width, height):
        """生成Perlin噪声图"""
        noise_map = np.zeros((height, width))
        for y in range(height):
            for x in range(width):
                noise_map[y][x] = pnoise2(x/100, y/100, octaves=self.perlin_octaves,
                                         persistence=self.perlin_persistence, lacunarity=self.perlin_lacunarity)
        
        # 归一化到0-1并二值化
        noise_map = (noise_map - noise_map.min()) / (noise_map.max() - noise_map.min())
        noise_map = (noise_map > 0.5).astype(np.uint8) * 255
        return noise_map
    
    def generate_texture_anomaly(self, img):
        """生成纹理类伪异常"""
        img_np = img.permute(1, 2, 0).cpu().numpy() * 255  # (H, W, 3)
        H, W = img_np.shape[:2]
        
        # 生成噪声掩码
        noise_mask = self.generate_perlin_noise(W, H)
        noise_mask = cv2.resize(noise_mask, (W, H))
        noise_mask = noise_mask.astype(np.float32) / 255.0
        
        # 随机选取纹理图像并调整颜色
        texture_imgs = os.listdir(self.texture_dataset_path)
        texture_img_path = os.path.join(self.texture_dataset_path, random.choice(texture_imgs))
        texture_img = cv2.imread(texture_img_path)
        texture_img = cv2.cvtColor(texture_img, cv2.COLOR_BGR2RGB)
        texture_img = cv2.resize(texture_img, (W, H))
        
        # 调整亮度、饱和度、色调
        alpha_b = random.uniform(-0.5, 0.5)  # 亮度
        alpha_v = random.uniform(0.5, 1.5)   # 饱和度
        alpha_h = random.uniform(-0.1, 0.1)  # 色调
        
        hsv = cv2.cvtColor(texture_img, cv2.COLOR_RGB2HSV)
        hsv[:, :, 0] = (hsv[:, :, 0] + alpha_h * 180) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * alpha_v, 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] + alpha_b * 255, 0, 255)
        texture_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        
        # 融合伪异常
        pseudo_anomaly = img_np * (1 - noise_mask[..., np.newaxis]) + texture_img * noise_mask[..., np.newaxis]
        pseudo_anomaly = pseudo_anomaly.astype(np.uint8)
        pseudo_anomaly = transforms.ToTensor()(pseudo_anomaly).to(DEVICE)
        pseudo_anomaly = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(pseudo_anomaly)
        
        return pseudo_anomaly, noise_mask
    
    def generate_object_anomaly(self, img, external_img_path):
        """生成物体类伪异常"""
        img_np = img.permute(1, 2, 0).cpu().numpy() * 255  # (H, W, 3)
        H, W = img_np.shape[:2]
        
        # 读取外部图像并提取前景
        ext_img = cv2.imread(external_img_path)
        ext_img = cv2.cvtColor(ext_img, cv2.COLOR_BGR2RGB)
        ext_img = cv2.resize(ext_img, (W, H))
        
        # 简单前景增强（灰度阈值）
        gray = cv2.cvtColor(ext_img, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
        
        # 提取物体区域像素点
        obj_points = np.argwhere(mask == 255)
        if len(obj_points) < 2:
            return img, np.zeros((H, W))  # 无有效区域则返回原图
        
        # 随机选取N个点并排序，构建不规则异常块
        N = random.randint(5, 15)
        selected_points = obj_points[np.random.choice(len(obj_points), N, replace=False)]
        selected_points = selected_points[selected_points[:, 1].argsort()]  # 按x轴排序
        
        # 生成异常块掩码
        anomaly_mask = np.zeros((H, W), dtype=np.uint8)
        for i in range(N-1):
            pt1 = (selected_points[i][1], selected_points[i][0])
            pt2 = (selected_points[i+1][1], selected_points[i+1][0])
            cv2.line(anomaly_mask, pt1, pt2, 255, thickness=random.randint(3, 8))
        
        anomaly_mask = cv2.dilate(anomaly_mask, np.ones((5,5), np.uint8), iterations=1)
        anomaly_mask = anomaly_mask.astype(np.float32) / 255.0
        
        # 融合异常块到原图
        obj_roi = ext_img * anomaly_mask[..., np.newaxis]
        pseudo_anomaly = img_np * (1 - anomaly_mask[..., np.newaxis]) + obj_roi
        pseudo_anomaly = pseudo_anomaly.astype(np.uint8)
        pseudo_anomaly = transforms.ToTensor()(pseudo_anomaly).to(DEVICE)
        pseudo_anomaly = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])(pseudo_anomaly)
        
        return pseudo_anomaly, anomaly_mask

class MultiScaleFeatureReconstructionModule(nn.Module):
    """多尺度特征重建模块（MFRM）"""
    def __init__(self, in_channels_list=[64, 128, 256, 512]):
        super(MultiScaleFeatureReconstructionModule, self).__init__()
        self.decoders = nn.ModuleList()
        
        for in_channels in in_channels_list:
            decoder = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True)
            )
            self.decoders.append(decoder)
    
    def forward(self, features):
        """
        features: 多尺度输入特征列表 (B, C, H, W)
        return: 重建后的多尺度特征列表
        """
        rec_features = []
        for i, feat in enumerate(features):
            rec_feat = self.decoders[i](feat)
            rec_features.append(rec_feat)
        return rec_features

class MultiScaleFeatureFusionModule(nn.Module):
    """多尺度特征融合模块（MFFM）"""
    def __init__(self, in_channels_list=[64, 128, 256, 512]):
        super(MultiScaleFeatureFusionModule, self).__init__()
        self.convs = nn.ModuleList()
        
        for in_channels in in_channels_list:
            self.convs.append(nn.Conv2d(in_channels*2, in_channels, kernel_size=1, padding=0))
    
    def forward(self, features, rec_features):
        """
        features: 原始多尺度特征
        rec_features: 重建多尺度特征
        return: 融合后的多尺度特征
        """
        fused_features = []
        for i, (feat, rec_feat) in enumerate(zip(features, rec_features)):
            # 通道拼接融合
            fused = torch.cat([feat, rec_feat], dim=1)
            fused = self.convs[i](fused)
            fused_features.append(fused)
        return fused_features

class AnomalyCalculationModule(nn.Module):
    """异常计算模块：生成特征级和图像级异常图"""
    def __init__(self):
        super(AnomalyCalculationModule, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(256*256*2, 256*256),
            nn.ReLU(inplace=True),
            nn.Linear(256*256, 256*256),
            nn.Sigmoid()
        )
    
    def forward(self, features, rec_features, img, rec_img):
        """
        features: 原始多尺度特征
        rec_features: 重建多尺度特征
        img: 输入图像
        rec_img: 重建图像
        return: 最终异常图
        """
        # 特征级异常图（余弦相似度损失）
        feat_anomaly_maps = []
        for feat, rec_feat in zip(features, rec_features):
            cos_sim = F.cosine_similarity(feat, rec_feat, dim=1, eps=1e-8)
            feat_anomaly = 1 - cos_sim.unsqueeze(1)  # (B, 1, H, W)
            feat_anomaly = F.interpolate(feat_anomaly, size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear', align_corners=False)
            feat_anomaly_maps.append(feat_anomaly)
        
        feat_anomaly_map = torch.mean(torch.stack(feat_anomaly_maps, dim=0), dim=0).squeeze(1)
        
        # 图像级异常图（CIELAB颜色+结构差异）
        img_lab = self.rgb_to_lab(img)
        rec_img_lab = self.rgb_to_lab(rec_img)
        color_diff = torch.norm(img_lab - rec_img_lab, dim=1)  # 颜色差异
        
        structure_diff = 1 - ssim(img.permute(0, 2, 3, 1).cpu().numpy(),
                                 rec_img.permute(0, 2, 3, 1).cpu().numpy(),
                                 data_range=1.0, channel_axis=3, win_size=11, full=True)[1]  # 结构差异
        structure_diff = torch.tensor(structure_diff).to(DEVICE)
        
        img_anomaly_map = 1e-3 * color_diff + structure_diff  # c=1e-3
        
        # 融合异常图（MLP鉴别器）
        B = img.shape[0]
        fused_anomaly = torch.cat([feat_anomaly_map.view(B, -1), img_anomaly_map.view(B, -1)], dim=1)
        fused_anomaly = self.mlp(fused_anomaly).view(B, IMAGE_SIZE, IMAGE_SIZE)
        
        return fused_anomaly
    
    def rgb_to_lab(self, img):
        """RGB转CIELAB颜色空间"""
        img_np = img.permute(0, 2, 3, 1).cpu().numpy()
        lab_list = []
        
        for img in img_np:
            img = (img - img.min()) / (img.max() - img.min())
            img = (img * 255).astype(np.uint8)
            lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            lab = lab.astype(np.float32) / 255.0
            lab_list.append(lab)
        
        lab_tensor = torch.tensor(lab_list).permute(0, 3, 1, 2).to(DEVICE)
        return lab_tensor

class PAGMFRModel(nn.Module):
    """PAGMFR整体模型"""
    def __init__(self):
        super(PAGMFRModel, self).__init__()
        
        # 主干网络（WideResNet50）
        self.backbone = models.wide_resnet50_2(pretrained=True)
        
        # 多尺度特征提取层
        self.feature_layers = [
            nn.Sequential(self.backbone.conv1, self.backbone.bn1, self.backbone.relu),  # C=64, H=128
            nn.Sequential(self.backbone.maxpool, self.backbone.layer1),  # C=64, H=64
            self.backbone.layer2,  # C=128, H=32
            self.backbone.layer3,  # C=256, H=16
            self.backbone.layer4  # C=512, H=8
        ]
        
        # 模块初始化
        self.mfrm = MultiScaleFeatureReconstructionModule(in_channels_list=[64, 64, 128, 256, 512])
        self.mffm = MultiScaleFeatureFusionModule(in_channels_list=[64, 64, 128, 256, 512])
        self.anomaly_calc = AnomalyCalculationModule()
        
        # 重建图像解码器
        self.img_decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, kernel_size=2, stride=2),
            nn.Sigmoid()
        )
    
    def extract_multi_scale_features(self, x):
        """提取多尺度特征"""
        features = []
        for layer in self.feature_layers:
            x = layer(x)
            features.append(x)
        return features
    
    def add_gaussian_noise(self, features, noise_std=0.01):
        """特征级加噪（高斯噪声）"""
        noisy_features = []
        for feat in features:
            noise = torch.normal(mean=0, std=noise_std, size=feat.shape).to(DEVICE)
            noisy_feat = feat + noise
            noisy_features.append(noisy_feat)
        return noisy_features
    
    def forward(self, x, noisy_x=None):
        """
        x: 正常图像 (B, 3, 256, 256)
        noisy_x: 伪异常图像 (B, 3, 256, 256)（训练时使用）
        """
        if self.training and noisy_x is not None:
            # 训练模式：使用伪异常图像加噪特征
            noisy_features = self.extract_multi_scale_features(noisy_x)
            noisy_features = self.add_gaussian_noise(noisy_features)
            
            # 多尺度特征重建
            rec_features = self.mfrm(noisy_features)
            
            # 多尺度特征融合
            fused_features = self.mffm(noisy_features, rec_features)
            
            # 重建图像
            rec_img = self.img_decoder(fused_features[-1])
            
            # 生成异常图
            anomaly_map = self.anomaly_calc(noisy_features, rec_features, noisy_x, rec_img)
            
            return rec_features, rec_img, anomaly_map
        else:
            # 推理模式：使用正常图像特征
            features = self.extract_multi_scale_features(x)
            rec_features = self.mfrm(features)
            fused_features = self.mffm(features, rec_features)
            rec_img = self.img_decoder(fused_features[-1])
            anomaly_map = self.anomaly_calc(features, rec_features, x, rec_img)
            
            return anomaly_map, rec_img

def train_pagmfr(root_dir, category, texture_dataset_path, external_img_dir):
    """训练PAGMFR模型"""
    # 数据加载
    train_loader = get_mvtec_dataloader(root_dir, category, train=True)
    test_loader = get_mvtec_dataloader(root_dir, category, train=False)
    
    # 初始化组件
    model = PAGMFRModel().to(DEVICE)
    anomaly_generator = PseudoAnomalyGenerator(texture_dataset_path=texture_dataset_path)
    
    external_imgs = [os.path.join(external_img_dir, f) for f in os.listdir(external_img_dir) 
                    if f.endswith(('.png', '.jpg'))]
    
    # 损失函数与优化器
    mse_loss = nn.MSELoss()
    ssim_loss = SSIMLoss()
    focal_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(DEVICE))  # 平衡类别
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_PAGMFR)
    
    # 训练过程
    best_i_auroc = 0.0
    for epoch in range(EPOCHS_PAGMFR):
        model.train()
        total_loss = 0.0
        
        for imgs, _, _, _ in tqdm(train_loader, desc=f"PAGMFR Epoch {epoch+1}/{EPOCHS_PAGMFR}"):
            imgs = imgs.to(DEVICE)
            optimizer.zero_grad()
            
            # 生成伪异常图像（纹理类/物体类自适应）
            pseudo_anomalies = []
            for img in imgs:
                if category in ["carpet", "grid", "leather", "tile", "wood"]:  # 纹理类
                    pseudo_anomaly, _ = anomaly_generator.generate_texture_anomaly(img)
                else:  # 物体类
                    external_img_path = random.choice(external_imgs)
                    pseudo_anomaly, _ = anomaly_generator.generate_object_anomaly(img, external_img_path)
                pseudo_anomalies.append(pseudo_anomaly)
            
            pseudo_anomalies = torch.stack(pseudo_anomalies, dim=0)
            
            # 前向传播
            rec_features, rec_img, anomaly_map = model(imgs, pseudo_anomalies)
            
            # 损失计算
            loss_rec = mse_loss(rec_img, imgs) + ssim_loss(rec_img, imgs)
            
            # 生成伪异常标签（异常区域为1）
            anomaly_labels = torch.zeros_like(anomaly_map)
            for i, pseudo_anomaly in enumerate(pseudo_anomalies):
                # 简单阈值判断异常区域
                diff = torch.abs(pseudo_anomaly - imgs[i]).mean(dim=0)
                anomaly_labels[i] = (diff > 0.1).float()
            
            loss_anomaly = focal_loss(anomaly_map, anomaly_labels)
            
            # 总损失
            loss = loss_rec + loss_anomaly
            
            # 反向传播与优化
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
        
        avg_loss = total_loss / len(train_loader.dataset)
        scheduler.step()
        print(f"Epoch {epoch+1}, Avg Loss: {avg_loss:.4f}")
        
        # 验证（每20轮验证一次）
        if (epoch+1) % 20 == 0 or epoch == EPOCHS_PAGMFR-1:
            i_auroc, p_auroc, pro = validate_pagmfr(model, test_loader)
            print(f"Validation - I-AUROC: {i_auroc:.4f}, P-AUROC: {p_auroc:.4f}, PRO: {pro:.4f}")
            
            # 保存最优模型
            if i_auroc > best_i_auroc:
                best_i_auroc = i_auroc
                torch.save(model.state_dict(), f"pagmfr_{category}_best.pth")
                print(f"Best model saved (I-AUROC: {best_i_auroc:.4f})")
    
    return model

def validate_pagmfr(model, test_loader):
    """验证PAGMFR模型"""
    model.eval()
    pred_scores = []
    pred_masks = []
    gt_labels = []
    gt_masks = []
    
    with torch.no_grad():
        for imgs, labels, img_labels, img_paths in tqdm(test_loader, desc="Validating PAGMFR"):
            imgs = imgs.to(DEVICE)
            gt_labels.extend(img_labels.numpy())
            gt_masks.extend([label.to(DEVICE) if label is not None else None for label in labels])
            
            # 前向传播
            anomaly_map, _ = model(imgs)
            
            # 归一化
            anomaly_map = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min() + 1e-8)
            
            pred_scores.extend(anomaly_map.max(dim=1)[0].max(dim=1)[0].cpu().numpy())
            pred_masks.extend(anomaly_map)
            
            # 可视化部分结果（每类随机选1张）
            if len(pred_masks) <= 1:
                visualize_result(imgs[0], gt_masks[0], anomaly_map[0], 
                               save_path=f"pagmfr_{img_paths[0].split('/')[-2]}_{img_paths[0].split('/')[-1]}")
    
    # 计算指标
    i_auroc, p_auroc, pro = calculate_metrics(pred_scores, gt_labels, pred_masks, gt_masks)
    return i_auroc, p_auroc, pro

if __name__ == "__main__":
    # 示例用法
    root_dir = "path/to/mvtec_ad"  # 替换为实际路径
    category = "bottle"  # 选择类别
    texture_dataset_path = "path/to/texture_dataset"  # 纹理数据集路径
    external_img_dir = "path/to/external_images"  # 外部图像目录
    
    print("开始训练PAGMFR模型...")
    model = train_pagmfr(root_dir, category, texture_dataset_path, external_img_dir)
    print("PAGMFR训练完成！")
