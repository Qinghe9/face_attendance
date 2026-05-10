#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据预处理脚本
功能：对两个班级的人脸数据进行数据增强
"""

import os
import cv2
import numpy as np
import random
import shutil
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 配置路径
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'data'
OUTPUT_DIR = BASE_DIR / 'dataset'
AUGMENTS_PER_IMAGE = 3  # 每张图生成3-5张增强图

# 增强参数
BRIGHTNESS_RANGE = (0.7, 1.3) # 亮度调整范围（0.7~1.3倍）
CONTRAST_RANGE = (0.7, 1.3) # 对比度调整范围（0.7~1.3倍）
ROTATE_ANGLE = (-15, 15)    # 旋转角度范围（-15° ~ 15°）
SCALE_RANGE = (0.8, 1.2)    # 缩放范围（0.8~1.2倍）
GAUSS_BLUR_PROB = 0.2   # 高斯模糊概率
COLOR_SHIFT_PROB = 0.2 # 色域偏移概率

#光照变化：转换到 HSV 色彩空间，随机调整亮度（V通道）和对比度。模拟教室灯光忽明忽暗或背光的情况
def random_brightness_contrast(img):
    """随机亮度 + 对比度调整"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    brightness = random.uniform(*BRIGHTNESS_RANGE)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * brightness, 0, 255)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    contrast = random.uniform(*CONTRAST_RANGE)
    img = np.clip((img - 127.5) * contrast + 127.5, 0, 255).astype(np.uint8)
    return img


#几何变换：随机水平翻转、旋转（-15° ~ 15°）和缩放（0.8~1.2倍）。模拟学生在不同角度和距离摄像头的情况
def random_horizontal_flip(img):
    """随机水平翻转"""
    if random.random() > 0.5:
        img = cv2.flip(img, 1)
    return img


def random_rotate(img):
    """随机旋转（-15° ~ 15°）"""
    angle = random.uniform(*ROTATE_ANGLE)
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]

    img = cv2.warpAffine(img, M, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
    img = cv2.resize(img, (w, h))
    return img


def random_scale(img):
    """随机缩放（0.8~1.2 倍）"""
    scale = random.uniform(*SCALE_RANGE)
    h, w = img.shape[:2]
    new_h, new_w = int(h * scale), int(w * scale)
    img = cv2.resize(img, (new_w, new_h))

    if scale < 1.0:
        pad_h = (h - new_h) // 2
        pad_w = (w - new_w) // 2
        img = cv2.copyMakeBorder(img, pad_h, h - new_h - pad_h, pad_w, w - new_w - pad_w, cv2.BORDER_REPLICATE)
    else:
        crop_h = (new_h - h) // 2
        crop_w = (new_w - w) // 2
        img = img[crop_h:crop_h + h, crop_w:crop_w + w]
    return img

# 模糊和色域变换：随机应用高斯模糊（概率20%）或色域偏移（概率20%）。模拟摄像头对焦不准或色彩失真的情况
def random_gaussian_blur(img):
    """随机高斯模糊（概率 20%）"""
    if random.random() < GAUSS_BLUR_PROB:
        ksize = random.choice([3, 5])
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)
    return img


def random_color_shift(img):
    """随机色域偏移（BGR 通道随机变化）"""
    if random.random() < COLOR_SHIFT_PROB:
        img = img.astype(np.float32)
        img[:, :, 0] *= random.uniform(0.8, 1.2)
        img[:, :, 1] *= random.uniform(0.8, 1.2)
        img[:, :, 2] *= random.uniform(0.8, 1.2)
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def augment_image(img):
    """对单张图片应用随机增强"""
    # 随机选择1-2种增强方式组合
    aug_img = img.copy()

    # 基础增强：亮度对比度 + 翻转
    aug_img = random_brightness_contrast(aug_img)
    aug_img = random_horizontal_flip(aug_img)

    # 随机添加旋转或缩放
    if random.random() > 0.5:
        aug_img = random_rotate(aug_img)
    else:
        aug_img = random_scale(aug_img)

    # 随机添加模糊或色域偏移
    if random.random() > 0.5:
        aug_img = random_gaussian_blur(aug_img)
    else:
        aug_img = random_color_shift(aug_img)

    return aug_img


def process_class(class_path, output_path, class_name):
    """
    处理单个班级的数据集
    - 遍历train/val/test目录
    - 对每张图进行增强
    - 保存到对应目录
    """
    print(f"\n处理班级: {class_name}")

    splits = ['train', 'val', 'test']
    total_original = 0
    total_augmented = 0

    for split in splits:
        split_path = class_path / split
        if not split_path.exists():
            continue

        print(f"\n  处理 {split} 集...")

        # 遍历每个学生的目录
        student_dirs = [d for d in split_path.iterdir() if d.is_dir()]

        for student_dir in tqdm(student_dirs, desc=f"    {split}"):
            student_name = student_dir.name

            # 创建输出目录
            out_student_dir = output_path / split / student_name / 'original'
            out_aug_dir = output_path / split / student_name / 'augmented'
            out_student_dir.mkdir(parents=True, exist_ok=True)
            out_aug_dir.mkdir(parents=True, exist_ok=True)

            # 获取该学生的所有图片
            img_files = list(student_dir.glob('*.jpg')) + list(student_dir.glob('*.png'))

            for img_file in img_files:
                # 使用 np.fromfile 读取图片（解决中文路径问题）
                img = cv2.imdecode(np.fromfile(str(img_file), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue

                # 保存原图
                shutil.copy(img_file, out_student_dir / img_file.name)
                total_original += 1

                # 生成增强图
                num_aug = random.randint(AUGMENTS_PER_IMAGE, AUGMENTS_PER_IMAGE + 2)
                for i in range(num_aug):
                    aug_img = augment_image(img)
                    aug_filename = f"{img_file.stem}_aug{i+1}{img_file.suffix}"
                    # 使用 cv2.imencode 保存（解决中文路径问题）
                    cv2.imencode('.jpg', aug_img)[1].tofile(out_aug_dir / aug_filename)
                    total_augmented += 1

    return total_original, total_augmented


def visualize_augmentation(sample_img_path, output_dir):
    """可视化数据增强效果"""
    img = cv2.imdecode(np.fromfile(str(sample_img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(16, 8))

    # 原图
    plt.subplot(2, 4, 1)
    plt.imshow(img_rgb)
    plt.title('Original', fontsize=12)
    plt.axis('off')

    # 增强后的图
    augments = [
        ('Brightness + Contrast', random_brightness_contrast(img.copy())),
        ('Horizontal Flip', random_horizontal_flip(img.copy())),
        ('Rotation', random_rotate(img.copy())),
        ('Scale', random_scale(img.copy())),
        ('Gaussian Blur', random_gaussian_blur(img.copy())),
        ('Color Shift', random_color_shift(img.copy())),
    ]

    for i, (title, aug_img) in enumerate(augments, start=2):
        aug_rgb = cv2.cvtColor(aug_img, cv2.COLOR_BGR2RGB)
        plt.subplot(2, 4, i)
        plt.imshow(aug_rgb)
        plt.title(title, fontsize=12)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(output_dir / 'augmentation_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"增强效果可视化已保存到: {output_dir / 'augmentation_visualization.png'}")


def main():
    """主函数"""
    print("=" * 60)
    print("数据预处理脚本 - 人脸数据增强")
    print("=" * 60)

    # 获取两个班级的数据路径
    class1_path = DATA_DIR / 'face_dataset_23人工智能1班' / '23人工智能1班'
    class2_path = DATA_DIR / 'face_dataset_23人工智能2班' / '23人工智能2班'

    # 创建输出目录
    output1_path = OUTPUT_DIR / '23人工智能1班_augmented'
    output2_path = OUTPUT_DIR / '23人工智能2班_augmented'

    output1_path.mkdir(parents=True, exist_ok=True)
    output2_path.mkdir(parents=True, exist_ok=True)

    # 处理两个班级
    stats = {}

    if class1_path.exists():
        # 可视化示例（使用第一个学生的第一张图）
        sample_student = list((class1_path / 'train').iterdir())[0] if (class1_path / 'train').exists() else None
        if sample_student:
            sample_img = list(sample_student.glob('*.jpg'))[0] if any(sample_student.glob('*.jpg')) else None
            if sample_img:
                visualize_augmentation(sample_img, output1_path.parent)

        orig1, aug1 = process_class(class1_path, output1_path, '23人工智能1班')
        stats['23人工智能1班'] = {'original': orig1, 'augmented': aug1}
    else:
        print(f"警告: {class1_path} 不存在，跳过")

    if class2_path.exists():
        orig2, aug2 = process_class(class2_path, output2_path, '23人工智能2班')
        stats['23人工智能2班'] = {'original': orig2, 'augmented': aug2}
    else:
        print(f"警告: {class2_path} 不存在，跳过")

    # 打印统计信息
    print("\n" + "=" * 60)
    print("数据预处理完成！统计信息：")
    print("=" * 60)
    for class_name, stat in stats.items():
        print(f"\n{class_name}:")
        print(f"  原始图片: {stat['original']} 张")
        print(f"  增强图片: {stat['augmented']} 张")
        print(f"  总计: {stat['original'] + stat['augmented']} 张")

    print(f"\n输出目录: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
