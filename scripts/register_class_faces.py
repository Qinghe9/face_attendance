#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
按班级注册人脸特征库
为每个班级创建一个独立的特征库文件
"""

import os
import sys
import pickle
from pathlib import Path

# 设置UTF-8编码
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 添加项目根目录到路径
BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

import glob


def register_class_faces():
    """按班级注册人脸特征库"""
    print("=" * 60)
    print("按班级注册人脸特征库")
    print("=" * 60)

    from utils.face_recognition import FaceRecognizer, REGISTRY_DIR, build_student_no

    # 初始化人脸识别器
    recognizer = FaceRecognizer()

    # 查找数据集目录
    dataset_dirs = glob.glob(str(BASE_DIR.parent / 'face_dataset_*'))
    print(f"发现数据集目录: {len(dataset_dirs)} 个")

    for dataset_path in dataset_dirs:
        dataset_name = Path(dataset_path).name
        # 从目录名提取班级名 (如 face_dataset_23人工智能1班 -> 23人工智能1班)
        class_name = dataset_name.replace('face_dataset_', '')
        # train目录路径
        full_path = Path(dataset_path) / class_name / 'train'

        if not full_path.exists():
            print(f"\n警告: {full_path} 不存在，跳过")
            continue

        print(f"\n处理班级: {class_name}")
        print(f"数据路径: {full_path}")

        # 构建该班级的特征库
        registry = {}

        # 遍历每个学生的目录
        student_dirs = [d for d in full_path.iterdir() if d.is_dir()]

        for student_dir in student_dirs:
            student_name = student_dir.name
            # 目录名格式: 学号_姓名，如 "10_张创"
            parts = student_name.split('_', 1)
            if len(parts) != 2:
                print(f"  跳过无效目录: {student_name}")
                continue

            student_no = parts[0]
            name = parts[1]

            # 跳过学号重复的（同班内用 学号| 唯一前缀检测）
            if any(k.endswith(f"{student_no}|{name}") for k in registry):
                print(f"  {student_no} - {name} 已处理过，跳过重复")
                continue

            # 获取该学生的所有图片
            img_files = list(student_dir.glob('*.jpg')) + list(student_dir.glob('*.png'))
            if not img_files:
                print(f"  跳过无图片学生: {student_name}")
                continue

            # 使用第一张图片提取特征
            img_file = img_files[0]
            print(f"  处理: {student_no} - {name}")

            try:
                import numpy as np
                from PIL import Image
                img = Image.open(img_file)
                img_rgb = img.convert('RGB')
                img_array = np.array(img_rgb)

                face_tensor = recognizer.detect_and_align(img_array)
                if face_tensor is None:
                    print(f"    警告: 未检测到人脸")
                    continue

                feature = recognizer.extract_feature(face_tensor)
                if feature is None:
                    print(f"    警告: 特征提取失败")
                    continue

                unique_student_no = build_student_no(class_name, student_no)
                registry[f"{unique_student_no}_{name}"] = feature
                print(f"    成功!")

            except Exception as e:
                print(f"    错误: {e}")

        # 保存该班级的特征库
        if registry:
            from config import get_class_registry_dir
            class_dir = get_class_registry_dir(class_name)
            os.makedirs(class_dir, exist_ok=True)
            registry_path = os.path.join(class_dir, 'registry.pkl')
            with open(registry_path, 'wb') as f:
                pickle.dump(registry, f)
            print(f"\n  特征库已保存: {registry_path}")
            print(f"  注册人数: {len(registry)}")

    print("\n" + "=" * 60)
    print("班级特征库注册完成!")
    print("=" * 60)


if __name__ == '__main__':
    register_class_faces()