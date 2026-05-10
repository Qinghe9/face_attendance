#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试人脸识别是否正常工作
"""
import os
import sys
import pickle
from pathlib import Path
import numpy as np
from PIL import Image

# 设置UTF-8编码
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.face_recognition import FaceRecognizer, load_registry
from config import REGISTRY_DIR


def test_recognition():
    """测试人脸识别"""
    print("=" * 60)
    print("测试人脸识别")
    print("=" * 60)

    # 初始化识别器
    recognizer = FaceRecognizer()

    # 加载1班特征库
    registry_path = os.path.join(REGISTRY_DIR, 'registry_23人工智能1班.pkl')
    if not os.path.exists(registry_path):
        print(f"错误: 特征库不存在 {registry_path}")
        return

    registry = load_registry(registry_path)
    print(f"\n加载特征库: {len(registry)} 人")

    # 查看前3个注册人员
    print("\n前5个注册人员:")
    for i, (key, feat) in enumerate(list(registry.items())[:5]):
        print(f"  {key}: 特征维度={feat.shape}, 前5个值={np.round(feat[:5], 4)}")

    # 使用第一个人的图片测试
    # 找到数据集路径
    import glob
    dataset_dirs = glob.glob(str(BASE_DIR.parent / 'face_dataset_23人工智能1班'))
    if dataset_dirs:
        data_path = Path(dataset_dirs[0]) / '23人工智能1班' / 'train'
        student_dirs = [d for d in data_path.iterdir() if d.is_dir()]
        if student_dirs:
            # 取第一个学生
            first_student_dir = student_dirs[0]
            img_files = list(first_student_dir.glob('*.jpg'))
            if img_files:
                test_img_path = img_files[0]
                print(f"\n使用测试图片: {test_img_path}")

                # 读取图片并检测人脸
                img = Image.open(test_img_path)
                img_rgb = np.array(img.convert('RGB'))
                img.close()

                print(f"图片尺寸: {img_rgb.shape}")

                # 检测人脸
                face_tensor = recognizer.detect_and_align(img_rgb)
                if face_tensor is None:
                    print("错误: 未检测到人脸!")
                    return

                print(f"检测到人脸: {face_tensor.shape}")

                # 提取特征
                feature = recognizer.extract_feature(face_tensor)
                print(f"提取特征: {feature.shape}")

                # 与特征库比对
                threshold = 0.584
                matched_name, distance = recognizer.recognize(face_tensor, registry, threshold)

                if matched_name:
                    print(f"\n✅ 识别成功!")
                    print(f"   匹配到: {matched_name}")
                    print(f"   距离: {distance:.4f}")
                    print(f"   阈值: {threshold}")
                else:
                    print(f"\n❌ 识别失败!")
                    print(f"   最小距离: {distance if distance else 'N/A'}")
                    print(f"   阈值: {threshold}")

                    # 显示与特征库中所有人的距离
                    keys = list(registry.keys())
                    embeddings = np.array(list(registry.values()))
                    dists = np.linalg.norm(embeddings - feature, axis=1)
                    sorted_idx = np.argsort(dists)

                    print(f"\n距离最近的前5个人:")
                    for i in sorted_idx[:5]:
                        print(f"   {keys[i]}: {dists[i]:.4f}")

    print("\n" + "=" * 60)


if __name__ == '__main__':
    test_recognition()