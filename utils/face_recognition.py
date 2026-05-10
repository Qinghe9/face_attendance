#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
人脸识别核心模块
功能：
1. MTCNN人脸检测与对齐
2. FaceNet特征提取
3. 构建人脸注册库
4. 人脸比对识别
"""

import os
import re
import torch
import numpy as np
import pickle
from pathlib import Path
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1
from tqdm import tqdm

# 导入配置
from config import FACE_SIZE, FACE_FEATURE_DIM, DEFAULT_THRESHOLD, MTCNN_MODEL_PATH, FACENET_WEIGHTS_PATH, REGISTRY_DIR, get_class_registry_dir


class FaceRecognizer:
    """人脸识别器类"""

    def __init__(self, device=None):
        """
        初始化人脸识别器
        :param device: torch.device, 默认自动选择GPU/CPU
        """
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"人脸识别器初始化中... 设备: {self.device}")

        # 初始化MTCNN（人脸检测+对齐）
        self.mtcnn = MTCNN(
            image_size=FACE_SIZE, #输出人脸尺寸
            margin=0, #人脸裁剪边距，0表示不添加额外边距
            keep_all=False,  # 只保留最清晰的人脸
            device=self.device
        )

        # 初始化FaceNet
        self.resnet = InceptionResnetV1(classify=False) #不使用分类层，只提取特征
        self._load_facenet_weights()

        self.resnet.eval()  # 评估模式
        self.resnet = self.resnet.to(self.device)

        print("人脸识别器初始化完成！")

    def _load_facenet_weights(self):
        """加载FaceNet预训练权重"""
        if FACENET_WEIGHTS_PATH and os.path.exists(FACENET_WEIGHTS_PATH):
            state_dict = torch.load(FACENET_WEIGHTS_PATH, map_location=self.device)
            # 过滤掉分类层权重
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith('logits')}
            self.resnet.load_state_dict(state_dict)
            print(f"已加载FaceNet权重: {FACENET_WEIGHTS_PATH}")
        else:
            print("警告: 未找到FaceNet权重文件")

    def detect_and_align(self, img_rgb):
        """
        检测并对齐人脸
        :param img_rgb: RGB格式的numpy数组或PIL图像
        :return: 对齐后的人脸张量，或None（未检测到人脸）
        """
        if isinstance(img_rgb, Image.Image):
            img_rgb = np.array(img_rgb.convert('RGB'))

        # MTCNN检测人脸
        face_tensor = self.mtcnn(img_rgb)
        return face_tensor

    def extract_feature(self, face_tensor):
        """
        提取人脸特征向量
        :param face_tensor: MTCNN对齐后的人脸张量 (3, 160, 160)
        :return: 512维特征向量，或None
        """
        if face_tensor is None:
            return None

        with torch.no_grad():
            # 添加batch维度并移动到设备
            face_batch = face_tensor.unsqueeze(0).to(self.device)
            # 提取特征
            feature = self.resnet(face_batch)
            # 转为numpy数组
            feature_np = feature.cpu().numpy()[0]

        return feature_np

    def recognize(self, face_tensor, registry, threshold=DEFAULT_THRESHOLD):
        """
        人脸识别：与注册库中的人脸进行比对
        :param face_tensor: 对齐后的人脸张量
        :param registry: 注册库字典 {姓名: 特征向量}
        :param threshold: 识别阈值（欧氏距离）
        :return: (匹配到的姓名, 欧氏距离) 或 (None, None)
        """
        if face_tensor is None or not registry:
            return None, None

        # 提取特征
        feature = self.extract_feature(face_tensor)
        if feature is None:
            return None, None

        # 计算与注册库中所有特征的欧氏距离
        keys = list(registry.keys())
        embeddings = np.array(list(registry.values()))

        # 批量计算欧氏距离
        dists = np.linalg.norm(embeddings - feature, axis=1)

        # 找最小距离
        min_idx = np.argmin(dists)
        min_dist = dists[min_idx]

        # 判断是否匹配
        if min_dist <= threshold:
            return keys[min_idx], min_dist
        return None, None

    def process_image_file(self, img_path):
        """
        处理单张图片：检测+对齐+特征提取
        :param img_path: 图片路径
        :return: 人脸特征向量，或None
        """
        try:
            img = Image.open(img_path)
            img_rgb = img.convert('RGB')
            img_np = np.array(img_rgb)

            face_tensor = self.detect_and_align(img_np)
            if face_tensor is not None:
                return self.extract_feature(face_tensor)
        except Exception as e:
            print(f"处理图片失败 {img_path}: {e}")

        return None


def build_registry(data_dir, class_name, output_path, recognizer=None):
    """
    为某个班级构建人脸注册库
    :param data_dir: 数据集目录（包含train/val/test子目录）
    :param class_name: 班级名称
    :param output_path: 注册库保存路径
    :param recognizer: FaceRecognizer实例
    :return: 注册库字典
    """
    if recognizer is None:
        recognizer = FaceRecognizer()

    registry = {}
    data_path = Path(data_dir)

    print(f"\n开始构建 {class_name} 的注册库...")

    # 遍历train目录（主要训练数据）
    train_dir = data_path / 'train'
    if not train_dir.exists():
        print(f"警告: 训练目录不存在 {train_dir}")
        return registry

    # 遍历每个学生的目录
    student_dirs = [d for d in train_dir.iterdir() if d.is_dir()]
    print(f"找到 {len(student_dirs)} 个学生")

    for student_dir in tqdm(student_dirs, desc=f"处理 {class_name}"):
        student_name = student_dir.name  # 格式: 10_张创

        # 获取该学生的所有图片
        img_files = list(student_dir.glob('*.jpg')) + list(student_dir.glob('*.png'))
        if not img_files:
            continue

        # 使用第一张图片提取特征作为该学生的注册特征
        feature = recognizer.process_image_file(img_files[0])
        if feature is not None:
            registry[student_name] = feature

    # 保存注册库
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(registry, f)

    print(f"注册库构建完成！共 {len(registry)} 人")
    print(f"保存路径: {output_path}")

    return registry


def load_registry(registry_path):
    """
    加载注册库
    :param registry_path: 注册库文件路径
    :return: 注册库字典
    """
    if not os.path.exists(registry_path):
        print(f"注册库文件不存在: {registry_path}")
        return {}

    with open(registry_path, 'rb') as f:
        registry = pickle.load(f)

    print(f"已加载注册库: {registry_path}, 共 {len(registry)} 人")
    return registry


def save_registry(registry, registry_path):
    """
    保存注册库
    :param registry: 注册库字典
    :param registry_path: 注册库文件路径
    """
    os.makedirs(os.path.dirname(registry_path), exist_ok=True)
    with open(registry_path, 'wb') as f:
        pickle.dump(registry, f)
    print(f"注册库已保存: {registry_path}, 共 {len(registry)} 人")


def get_student_prefix(class_name: str) -> str:
    """根据班级名称生成学号前缀，例如 23人工智能1班 -> 2301"""
    if not class_name:
        return ''

    m = re.search(r'23人工智能(\d+)班', class_name)
    if m:
        return f"230{m.group(1)}"

    digits = re.findall(r'\d+', class_name)
    return ''.join(digits) if digits else ''


def build_student_no(class_name: str, student_seq: str) -> str:
    """构建标准学号，例如 23人工智能1班 + 27 -> 230127"""
    prefix = get_student_prefix(class_name)
    seq = str(student_seq).lstrip('0') or '0'
    return f"{prefix}{seq}"


def parse_registry_key(matched_name: str, class_name: str = None):
    """解析注册库中的键，返回学号和姓名。支持多种旧格式兼容。"""
    if not matched_name:
        return None, None

    if '|' in matched_name:
        left, right = matched_name.split('|', 1)
        if '_' in left:
            student_no = left.split('_')[-1]
        else:
            student_no = left
        return student_no, right

    parts = matched_name.split('_', 2)
    if len(parts) == 3 and parts[0].startswith('23AI') and parts[1].isdigit():
        return parts[1], parts[2]

    if '_' in matched_name:
        student_no, student_name = matched_name.split('_', 1)
        return student_no, student_name

    return matched_name, None


def get_registry_path(class_name):
    """
    根据班级名称获取注册库路径
    """
    return os.path.join(get_class_registry_dir(class_name), 'registry.pkl')


def get_threshold_path(class_name):
    """
    根据班级名称获取阈值文件路径
    """
    return os.path.join(get_class_registry_dir(class_name), 'threshold.txt')


def load_threshold(class_name):
    """
    加载某个班级的最优阈值
    """
    threshold_path = get_threshold_path(class_name)
    if os.path.exists(threshold_path):
        with open(threshold_path, 'r') as f:
            return float(f.read().strip())
    return DEFAULT_THRESHOLD


def save_threshold(class_name, threshold):
    """
    保存某个班级的最优阈值
    """
    threshold_path = get_threshold_path(class_name)
    os.makedirs(os.path.dirname(threshold_path), exist_ok=True)
    with open(threshold_path, 'w') as f:
        f.write(str(threshold))
    print(f"阈值已保存: {threshold_path} = {threshold}")


# 全局单例
_recognizer_instance = None


def get_recognizer():
    """获取全局人脸识别器实例（单例模式）"""
    global _recognizer_instance
    if _recognizer_instance is None:
        _recognizer_instance = FaceRecognizer()
    return _recognizer_instance


if __name__ == '__main__':
    # 测试代码
    print("测试人脸识别模块...")

    recognizer = FaceRecognizer()
    print(f"设备: {recognizer.device}")

    # 测试特征提取
    from PIL import Image
    if os.path.exists('test.jpg'):
        feature = recognizer.process_image_file('test.jpg')
        if feature is not None:
            print(f"特征提取成功，维度: {feature.shape}")
