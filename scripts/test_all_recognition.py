#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试用不同图片识别人脸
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
from config import REGISTRY_DIR, get_class_registry_dir


def test_recognition_variations():
    """测试用不同图片识别人脸"""
    print("=" * 60)
    print("测试人脸识别 - 用不同图片")
    print("=" * 60)

    # 初始化识别器
    recognizer = FaceRecognizer()

    # 加载特征库
    registry_path = os.path.join(get_class_registry_dir('23人工智能1班'), 'registry.pkl')
    registry = load_registry(registry_path)
    print(f"\n加载特征库: {len(registry)} 人")

    # 找数据集路径
    dataset_path = BASE_DIR / 'dataset' / '23人工智能1班_augmented' / 'val'
    if not dataset_path.exists():
        print("未找到数据集")
        return

    # 测试3个不同的学生，每个学生用不同的图片
    student_dirs = [d for d in dataset_path.iterdir() if d.is_dir()][:3]

    for student_dir in student_dirs:
        student_name = student_dir.name
        # 分割学号和姓名
        parts = student_name.split('_', 1)
        if len(parts) != 2:
            continue
        student_no, name = parts

        # 查找图片（original 或 augmented 目录）
        img_files = []
        original_dir = student_dir / 'original'
        augmented_dir = student_dir / 'augmented'
        if original_dir.exists():
            img_files.extend(list(original_dir.glob('*.jpg')))
        if augmented_dir.exists():
            img_files.extend(list(augmented_dir.glob('*.jpg')))

        if len(img_files) < 2:
            continue

        test_img_path = img_files[1]  # 用第2张图

        # 读取图片并检测人脸
        img = Image.open(test_img_path)
        img_rgb = np.array(img.convert('RGB'))
        img.close()

        # 检测人脸
        face_tensor = recognizer.detect_and_align(img_rgb)
        if face_tensor is None:
            print(f"\n❌ {student_name}: 未检测到人脸 ({test_img_path.name})")
            continue

        # 提取特征
        feature = recognizer.extract_feature(face_tensor)

        # 与特征库比对
        threshold = 0.584
        matched_name, distance = recognizer.recognize(face_tensor, registry, threshold)

        if matched_name:
            # 比较姓名部分（matched_name格式: 230110_张创, student_name格式: 10_张创）
            matched_name_part = matched_name.split('_', 1)[-1]
            student_name_part = student_name.split('_', 1)[-1]
            is_correct = (matched_name_part == student_name_part)
            status = "✅" if is_correct else "❌"
            print(f"\n{status} {student_name}")
            print(f"   测试图片: {test_img_path.name}")
            print(f"   匹配到: {matched_name} (姓名: {matched_name_part})")
            print(f"   距离: {distance:.4f}")
            if not is_correct:
                print(f"   注意: 匹配到了错误的人!")
        else:
            # 显示距离最近的几个人
            keys = list(registry.keys())
            embeddings = np.array(list(registry.values()))
            dists = np.linalg.norm(embeddings - feature, axis=1)
            sorted_idx = np.argsort(dists)

            print(f"\n❌ {student_name}")
            print(f"   测试图片: {test_img_path.name}")
            print(f"   未识别到!")
            print(f"   最小距离: {dists[sorted_idx[0]]:.4f}")
            print(f"   距离最近的前3个:")
            for i in sorted_idx[:3]:
                print(f"      {keys[i]}: {dists[i]:.4f}")

    print("\n" + "=" * 60)


if __name__ == '__main__':
    test_recognition_variations()