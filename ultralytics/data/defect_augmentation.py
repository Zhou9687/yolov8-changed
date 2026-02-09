"""
缺陷数据增强：基于掩码的对抗生成方法
包含：缺陷掩码提取、星型掩码、随机形状掩码、Copy-Paste 增强
"""

import cv2
import numpy as np
import random
from pathlib import Path
import os


class DefectMaskGenerator:
    """缺陷掩码生成器"""
    
    @staticmethod
    def extract_defect_mask(label_path, img_shape):
        """
        从 YOLO 标签提取缺陷掩码
        
        Args:
            label_path: YOLO 格式标签文件路径
            img_shape: (H, W) 图像尺寸
        
        Returns:
            list of (class_id, mask, bbox) 元组
        """
        H, W = img_shape
        defects = []
        
        if not os.path.exists(label_path):
            return defects
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                cls_id = int(parts[0])
                x_center, y_center, w, h = map(float, parts[1:5])
                
                # 转换为像素坐标
                x1 = int((x_center - w / 2) * W)
                y1 = int((y_center - h / 2) * H)
                x2 = int((x_center + w / 2) * W)
                y2 = int((y_center + h / 2) * H)
                
                # 确保边界有效
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W, x2), min(H, y2)
                
                # 创建矩形掩码
                mask = np.zeros((H, W), dtype=np.uint8)
                mask[y1:y2, x1:x2] = 255
                
                defects.append((cls_id, mask, (x1, y1, x2, y2)))
        
        return defects
    
    @staticmethod
    def star_mask(size, num_rays=8, inner_ratio=0.3):
        """
        生成星型掩码 - 模拟放射状裂纹 (crazing)
        
        Args:
            size: (H, W) 掩码尺寸
            num_rays: 射线数量
            inner_ratio: 内圈半径比例
        """
        H, W = size
        mask = np.zeros((H, W), dtype=np.uint8)
        center = (W // 2, H // 2)
        radius = min(H, W) // 2
        inner_radius = int(radius * inner_ratio)
        
        # 绘制星型
        points = []
        for i in range(num_rays * 2):
            angle = i * np.pi / num_rays
            if i % 2 == 0:
                r = radius
            else:
                r = inner_radius
            x = int(center[0] + r * np.cos(angle))
            y = int(center[1] + r * np.sin(angle))
            points.append([x, y])
        
        points = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
        
        return mask
    
    @staticmethod
    def random_irregular_mask(size, num_vertices=8):
        """
        生成随机不规则形状掩码
        
        Args:
            size: (H, W) 掩码尺寸
            num_vertices: 顶点数量
        """
        H, W = size
        mask = np.zeros((H, W), dtype=np.uint8)
        
        # 随机生成顶点
        center_x, center_y = W // 2, H // 2
        radius = min(H, W) // 3
        
        points = []
        for i in range(num_vertices):
            angle = 2 * np.pi * i / num_vertices + random.uniform(-0.3, 0.3)
            r = radius * random.uniform(0.5, 1.2)
            x = int(center_x + r * np.cos(angle))
            y = int(center_y + r * np.sin(angle))
            x = np.clip(x, 0, W - 1)
            y = np.clip(y, 0, H - 1)
            points.append([x, y])
        
        points = np.array(points, dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
        
        return mask
    
    @staticmethod
    def crack_mask(size, num_cracks=3, thickness=2):
        """
        生成裂纹形状掩码 - 专门模拟 crazing
        
        Args:
            size: (H, W) 掩码尺寸
            num_cracks: 裂纹数量
            thickness: 裂纹粗细
        """
        H, W = size
        mask = np.zeros((H, W), dtype=np.uint8)
        
        for _ in range(num_cracks):
            # 随机起点
            start_x = random.randint(W // 4, 3 * W // 4)
            start_y = random.randint(H // 4, 3 * H // 4)
            
            # 随机游走生成裂纹
            points = [(start_x, start_y)]
            for _ in range(random.randint(10, 30)):
                dx = random.randint(-15, 15)
                dy = random.randint(-15, 15)
                new_x = np.clip(points[-1][0] + dx, 0, W - 1)
                new_y = np.clip(points[-1][1] + dy, 0, H - 1)
                points.append((new_x, new_y))
            
            # 绘制裂纹
            for i in range(len(points) - 1):
                cv2.line(mask, points[i], points[i + 1], 255, thickness)
        
        return mask


class DefectAugmentor:
    """缺陷数据增强器"""
    
    def __init__(self, defect_bank_path=None):
        """
        Args:
            defect_bank_path: 缺陷样本库路径（用于 Copy-Paste）
        """
        self.mask_generator = DefectMaskGenerator()
        self.defect_bank = []
        
        if defect_bank_path and os.path.exists(defect_bank_path):
            self._load_defect_bank(defect_bank_path)
    
    def _load_defect_bank(self, path):
        """加载缺陷样本库"""
        img_dir = Path(path) / 'images'
        label_dir = Path(path) / 'labels'
        
        for img_path in img_dir.glob('*.jpg'):
            label_path = label_dir / f"{img_path.stem}.txt"
            if label_path.exists():
                img = cv2.imread(str(img_path))
                if img is not None:
                    H, W = img.shape[:2]
                    defects = self.mask_generator.extract_defect_mask(str(label_path), (H, W))
                    for cls_id, mask, bbox in defects:
                        x1, y1, x2, y2 = bbox
                        defect_patch = img[y1:y2, x1:x2].copy()
                        mask_patch = mask[y1:y2, x1:x2].copy()
                        self.defect_bank.append({
                            'class_id': cls_id,
                            'patch': defect_patch,
                            'mask': mask_patch
                        })
        
        print(f"加载缺陷样本库: {len(self.defect_bank)} 个缺陷")
    
    def copy_paste_augment(self, img, labels, num_paste=2):
        """
        Copy-Paste 增强：将缺陷粘贴到新位置
        
        Args:
            img: 原始图像
            labels: YOLO 格式标签列表 [[cls, x, y, w, h], ...]
            num_paste: 粘贴次数
        
        Returns:
            augmented_img, augmented_labels
        """
        if not self.defect_bank:
            return img, labels
        
        aug_img = img.copy()
        aug_labels = [l.copy() for l in labels]
        H, W = img.shape[:2]
        
        for _ in range(num_paste):
            # 随机选择缺陷
            defect = random.choice(self.defect_bank)
            patch = defect['patch']
            mask = defect['mask']
            cls_id = defect['class_id']
            
            ph, pw = patch.shape[:2]
            
            # 随机缩放
            scale = random.uniform(0.5, 1.5)
            new_pw, new_ph = int(pw * scale), int(ph * scale)
            if new_pw < 10 or new_ph < 10:
                continue
            
            patch = cv2.resize(patch, (new_pw, new_ph))
            mask = cv2.resize(mask, (new_pw, new_ph))
            
            # 随机位置
            max_x = W - new_pw
            max_y = H - new_ph
            if max_x <= 0 or max_y <= 0:
                continue
            
            x = random.randint(0, max_x)
            y = random.randint(0, max_y)
            
            # 融合粘贴
            mask_3c = cv2.merge([mask, mask, mask]) / 255.0
            roi = aug_img[y:y + new_ph, x:x + new_pw]
            aug_img[y:y + new_ph, x:x + new_pw] = (
                roi * (1 - mask_3c) + patch * mask_3c
            ).astype(np.uint8)
            
            # 添加标签
            cx = (x + new_pw / 2) / W
            cy = (y + new_ph / 2) / H
            w = new_pw / W
            h = new_ph / H
            aug_labels.append([cls_id, cx, cy, w, h])
        
        return aug_img, aug_labels
    
    def synthetic_defect_augment(self, img, labels, defect_type='crack', intensity=0.3):
        """
        合成缺陷增强：在图像上生成合成缺陷
        
        Args:
            img: 原始图像
            labels: 原始标签
            defect_type: 'crack', 'star', 'random'
            intensity: 缺陷强度 (0-1)
        
        Returns:
            augmented_img, augmented_labels
        """
        aug_img = img.copy()
        aug_labels = [l.copy() for l in labels]
        H, W = img.shape[:2]
        
        # 生成缺陷区域参数
        defect_size = random.randint(30, 100)
        cx = random.randint(defect_size, W - defect_size)
        cy = random.randint(defect_size, H - defect_size)
        
        # 生成掩码
        if defect_type == 'crack':
            mask = self.mask_generator.crack_mask((defect_size * 2, defect_size * 2))
        elif defect_type == 'star':
            mask = self.mask_generator.star_mask((defect_size * 2, defect_size * 2))
        else:
            mask = self.mask_generator.random_irregular_mask((defect_size * 2, defect_size * 2))
        
        # 放置掩码到图像
        x1 = cx - defect_size
        y1 = cy - defect_size
        x2 = cx + defect_size
        y2 = cy + defect_size
        
        # 应用缺陷效果（暗化或亮化）
        roi = aug_img[y1:y2, x1:x2].astype(float)
        mask_norm = mask.astype(float) / 255.0
        
        # 随机选择暗化或亮化
        if random.random() > 0.5:
            effect = roi * (1 - intensity * mask_norm[:, :, np.newaxis])
        else:
            effect = roi + intensity * 50 * mask_norm[:, :, np.newaxis]
        
        aug_img[y1:y2, x1:x2] = np.clip(effect, 0, 255).astype(np.uint8)
        
        # 添加标签 (crazing = class 0)
        label_cx = cx / W
        label_cy = cy / H
        label_w = defect_size * 2 / W
        label_h = defect_size * 2 / H
        aug_labels.append([0, label_cx, label_cy, label_w, label_h])  # 0 = crazing
        
        return aug_img, aug_labels


def augment_dataset(src_dir, dst_dir, augment_factor=2):
    """
    批量增强数据集
    
    Args:
        src_dir: 源数据集目录 (包含 images/ 和 labels/)
        dst_dir: 目标目录
        augment_factor: 增强倍数
    """
    src_path = Path(src_dir)
    dst_path = Path(dst_dir)
    
    (dst_path / 'images').mkdir(parents=True, exist_ok=True)
    (dst_path / 'labels').mkdir(parents=True, exist_ok=True)
    
    augmentor = DefectAugmentor(str(src_path / 'train'))
    
    img_files = list((src_path / 'train' / 'images').glob('*.jpg'))
    print(f"处理 {len(img_files)} 张图像，增强 {augment_factor} 倍...")
    
    for img_path in img_files:
        label_path = src_path / 'train' / 'labels' / f"{img_path.stem}.txt"
        
        # 读取原始数据
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        labels = []
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        labels.append([float(x) for x in parts[:5]])
        
        # 复制原始
        cv2.imwrite(str(dst_path / 'images' / img_path.name), img)
        with open(dst_path / 'labels' / f"{img_path.stem}.txt", 'w') as f:
            for label in labels:
                f.write(' '.join(map(str, label)) + '\n')
        
        # 生成增强版本
        for i in range(augment_factor):
            aug_img = img.copy()
            aug_labels = [l.copy() for l in labels]
            
            # 随机选择增强方法
            if random.random() > 0.5 and augmentor.defect_bank:
                aug_img, aug_labels = augmentor.copy_paste_augment(aug_img, aug_labels)
            
            if random.random() > 0.3:
                defect_type = random.choice(['crack', 'star', 'random'])
                aug_img, aug_labels = augmentor.synthetic_defect_augment(
                    aug_img, aug_labels, defect_type
                )
            
            # 保存
            aug_name = f"{img_path.stem}_aug{i}"
            cv2.imwrite(str(dst_path / 'images' / f"{aug_name}.jpg"), aug_img)
            with open(dst_path / 'labels' / f"{aug_name}.txt", 'w') as f:
                for label in aug_labels:
                    f.write(' '.join(map(str, label)) + '\n')
    
    print(f"✓ 增强完成! 输出目录: {dst_path}")


# ============================================================================
# 测试和演示
# ============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("缺陷掩码生成演示")
    print("=" * 60)
    
    # 生成各类掩码示例
    size = (200, 200)
    
    print("\n生成掩码示例:")
    
    # 星型掩码
    star = DefectMaskGenerator.star_mask(size, num_rays=8)
    cv2.imwrite('mask_star.png', star)
    print("  ✓ 星型掩码 -> mask_star.png")
    
    # 随机掩码
    random_mask = DefectMaskGenerator.random_irregular_mask(size)
    cv2.imwrite('mask_random.png', random_mask)
    print("  ✓ 随机掩码 -> mask_random.png")
    
    # 裂纹掩码
    crack = DefectMaskGenerator.crack_mask(size, num_cracks=5)
    cv2.imwrite('mask_crack.png', crack)
    print("  ✓ 裂纹掩码 -> mask_crack.png")
    
    print("\n" + "=" * 60)
    print("使用方法:")
    print("=" * 60)
    print("""
1. 批量增强数据集:
   from defect_augmentation import augment_dataset
   augment_dataset('datasets/NEU-DET', 'datasets/NEU-DET-AUG', augment_factor=2)

2. 单图增强:
   augmentor = DefectAugmentor('datasets/NEU-DET/train')
   aug_img, aug_labels = augmentor.copy_paste_augment(img, labels)
   aug_img, aug_labels = augmentor.synthetic_defect_augment(img, labels, 'crack')
""")
