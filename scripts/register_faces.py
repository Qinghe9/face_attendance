#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量注册人脸脚本
从增强后的数据集目录读取学生图片，提取人脸特征并注册到系统
"""

import os
import sys
import pickle
import cv2
import numpy as np
from pathlib import Path

# 设置UTF-8编码
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 添加项目根目录到路径
BASE_DIR = Path(__file__).parent.parent

sys.path.insert(0, str(BASE_DIR))

from app import app, db
from models.database import Student
from utils.face_recognition import FaceRecognizer, build_student_no
from config import get_class_registry_dir


def extract_face_features(recognizer, img_rgb):
    """从图片提取人脸特征，失败返回None"""
    face_tensor = recognizer.detect_and_align(img_rgb)
    if face_tensor is None:
        return None
    feature = recognizer.extract_feature(face_tensor)
    return feature


def register_faces_from_dataset():
    """从增强后的数据集目录注册人脸"""
    print("=" * 60)
    print("批量注册人脸（使用增强后的数据）")
    print("=" * 60)

    # 初始化人脸识别器
    recognizer = FaceRecognizer()

    # 数据集路径
    dataset_base = BASE_DIR / 'dataset'
    if not dataset_base.exists():
        print(f"错误: 数据集目录不存在: {dataset_base}")
        return

    # 查找所有班级目录
    class_dirs = [d for d in dataset_base.iterdir() if d.is_dir()]
    print(f"发现班级目录: {len(class_dirs)} 个")

    app.app_context().push()

    total_registered = 0
    total_failed = 0
    total_skipped = 0

    for class_dir in class_dirs:
        class_name = class_dir.name.replace('_augmented', '')
        print(f"\n处理班级: {class_name}")
        print(f"数据路径: {class_dir}")

        # 获取所有学生目录
        train_path = class_dir / 'train'
        if not train_path.exists():
            print(f"  警告: {train_path} 不存在，跳过")
            continue

        student_dirs = [d for d in train_path.iterdir() if d.is_dir()]
        if not student_dirs:
            print(f"  警告: 没有学生目录")
            continue

        # 该班级的注册库文件夹
        registry_dir = get_class_registry_dir(class_name)
        os.makedirs(registry_dir, exist_ok=True)

        # 该班级的完整特征注册表
        class_registry = {}

        for student_dir in student_dirs:
            student_name = student_dir.name
            # 目录名格式: 学号_姓名，如 "10_张创"
            parts = student_name.split('_', 1)
            if len(parts) != 2:
                print(f"  跳过无效目录: {student_name}")
                continue

            student_no = parts[0]
            name = parts[1]

            # 获取所有图片（original 和 augmented 目录）
            original_dir = student_dir / 'original'
            augmented_dir = student_dir / 'augmented'

            img_files = []
            if original_dir.exists():
                img_files.extend(list(original_dir.glob('*.jpg')))
                img_files.extend(list(original_dir.glob('*.png')))
            if augmented_dir.exists():
                img_files.extend(list(augmented_dir.glob('*.jpg')))
                img_files.extend(list(augmented_dir.glob('*.png')))

            if not img_files:
                print(f"  跳过无图片学生: {student_name}")
                continue

            print(f"  处理: {student_no} - {name} ({len(img_files)} 张图片)")

            # 提取所有图片的特征
            all_features = []
            successful_imgs = 0

            for img_file in img_files:
                try:
                    # 使用np.fromfile读取图片
                    img_bytes = np.fromfile(str(img_file), dtype=np.uint8)
                    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
                    if img is None:
                        continue

                    # BGR转RGB
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    feature = extract_face_features(recognizer, img_rgb)
                    if feature is not None:
                        all_features.append(feature)
                        successful_imgs += 1
                except Exception as e:
                    continue

            if not all_features:
                print(f"    警告: 特征提取失败 ({successful_imgs}/{len(img_files)} 张成功)")
                total_failed += 1
                continue

            # 对特征求平均并归一化
            avg_feature = np.mean(all_features, axis=0)
            avg_feature = avg_feature / np.linalg.norm(avg_feature)

            # 查找或创建学生记录
            unique_student_no = build_student_no(class_name, student_no)
            student = Student.query.filter_by(student_no=unique_student_no).first()

            if not student:
                student = Student(
                    username=unique_student_no,
                    student_no=unique_student_no,
                    name=name,
                    class_name=class_name
                )
                student.set_password('123456')
                db.session.add(student)
                db.session.flush()
                print(f"    创建学生记录 (学号: {unique_student_no})")
            elif student.name != name:
                print(f"    学号 {unique_student_no} 已存在（姓名为 {student.name})，跳过")
                total_skipped += 1
                continue

            # 保存人脸特征到班级注册库
            feature_path = os.path.join(registry_dir, f'face_{unique_student_no}.pkl')
            with open(feature_path, 'wb') as f:
                pickle.dump(avg_feature, f)

            # 更新班级注册表
            class_registry[f"{unique_student_no}_{name}"] = avg_feature

            student.face_feature_path = feature_path
            student.is_registered = True
            db.session.commit()

            print(f"    注册成功! ({successful_imgs}/{len(img_files)} 张图片，平均特征)")
            total_registered += 1

        # 保存班级注册表
        registry_path = os.path.join(registry_dir, 'registry.pkl')
        with open(registry_path, 'wb') as f:
            pickle.dump(class_registry, f)
        print(f"  班级注册表已保存: {registry_path} ({len(class_registry)} 人)")

    print("\n" + "=" * 60)
    print(f"注册完成! 成功: {total_registered}, 失败: {total_failed}, 跳过: {total_skipped}")
    print("=" * 60)


if __name__ == '__main__':
    register_faces_from_dataset()