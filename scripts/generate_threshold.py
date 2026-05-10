#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
阈值调优脚本 - 生成真实的threshold.txt文件
功能：
1. 加载人脸注册库
2. 对测试集中的已注册学生图片计算召回率
3. 对测试集中的陌生人图片计算误识率
4. 遍历不同阈值，找出最佳阈值
"""

import os
import cv2
import pickle
import numpy as np
import torch
from pathlib import Path
from facenet_pytorch import MTCNN, InceptionResnetV1

# 配置
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
THRESHOLD_START = 0.4
THRESHOLD_END = 1.2
THRESHOLD_STEP = 0.016
RECALL_TARGET = 0.95  # 考勤要求：召回率≥95%
FPR_TARGET = 0.05    # 考勤要求：误识率≤5%


def load_registry(registry_dir):
    """加载人脸注册库，返回 {完整学号: 特征} 和 {缩写学号: 特征} 的映射"""
    registry_full = {}
    registry_short = {}
    for pkl_file in Path(registry_dir).glob('*.pkl'):
        try:
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            if isinstance(data, np.ndarray) and data.shape == (512,):
                student_id = pkl_file.stem.replace('face_', '')
                registry_full[student_id] = data
                # 缩写学号：230110 -> 10, 230111 -> 11
                if len(student_id) == 6:
                    short_id = student_id[4:]  # 230110 -> 10
                elif len(student_id) == 5:
                    short_id = student_id[3:]  # 23011 -> 11
                else:
                    short_id = student_id
                registry_short[short_id] = data
        except Exception as e:
            print(f"加载注册库失败 {pkl_file}: {e}")
    return registry_full, registry_short


def extract_feature(img_path, mtcnn, resnet):
    """从图片提取人脸特征"""
    try:
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        boxes, probs = mtcnn(img_rgb, return_prob=True)
        if boxes is None or len(boxes) == 0:
            return None

        # 确保boxes和probs是正确的numpy数组
        boxes = boxes.cpu().numpy() if hasattr(boxes, 'cpu') else np.array(boxes)
        probs = probs.cpu().numpy() if hasattr(probs, 'cpu') else np.array(probs)

        # 处理只有一个检测结果的情况
        if len(boxes) == 1:
            box = boxes[0]
        else:
            # probs可能是0维或1维
            probs_1d = probs.flatten() if probs.ndim > 1 else probs
            best_idx = int(np.argmax(probs_1d))
            box = boxes[best_idx]

        # 确保box是1D数组
        box = np.array(box).flatten()
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])

        # 检查人脸区域是否有效
        if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0:
            return None

        face = img_rgb[y1:y2, x1:x2]
        if face.size == 0:
            return None
        face = cv2.resize(face, (160, 160))
        face = (face.astype(np.float32) - 127.5) / 128.0
        face = torch.from_numpy(face).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            embedding = resnet(face).cpu().numpy().flatten()
        return embedding
    except Exception as e:
        print(f"特征提取失败 {img_path}: {e}")
        return None


def compute_cosine_similarity(feat1, feat2):
    """计算余弦相似度"""
    return np.dot(feat1, feat2) / (np.linalg.norm(feat1) * np.linalg.norm(feat2) + 1e-8)


def evaluate_threshold(registry_full, registry_short, test_registered_dir, test_strangers_dir, threshold, mtcnn, resnet):
    """评估给定阈值下的召回率和误识率"""
    registered_correct = 0
    registered_total = 0

    for student_dir in Path(test_registered_dir).iterdir():
        if not student_dir.is_dir():
            continue
        student_id = student_dir.name.split('_')[0]

        # 匹配注册库
        registry_feat = None
        if student_id in registry_full:
            registry_feat = registry_full[student_id]
        elif student_id in registry_short:
            registry_feat = registry_short[student_id]

        if registry_feat is None:
            continue

        # 查找图片：先查original目录，再查augmented目录
        img_paths = []
        original_dir = student_dir / 'original'
        augmented_dir = student_dir / 'augmented'
        if original_dir.exists():
            img_paths.extend(list(original_dir.glob('*.jpg')))
        if augmented_dir.exists():
            img_paths.extend(list(augmented_dir.glob('*.jpg')))
        if not img_paths:
            continue

        for img_path in img_paths:
            feat = extract_feature(img_path, mtcnn, resnet)
            if feat is None:
                continue
            similarity = compute_cosine_similarity(feat, registry_feat)
            registered_total += 1
            if similarity >= threshold:
                registered_correct += 1

    recall = registered_correct / registered_total if registered_total > 0 else 0

    stranger_wrong = 0
    stranger_total = 0

    # 遍历所有其他班级的学生作为陌生人
    for stranger_dir in Path(test_strangers_dir).iterdir():
        if not stranger_dir.is_dir():
            continue
        # 查找图片：先查original目录，再查augmented目录
        img_paths = []
        original_dir = stranger_dir / 'original'
        augmented_dir = stranger_dir / 'augmented'
        if original_dir.exists():
            img_paths.extend(list(original_dir.glob('*.jpg')))
        if augmented_dir.exists():
            img_paths.extend(list(augmented_dir.glob('*.jpg')))
        if not img_paths:
            continue

        for img_path in img_paths:
            feat = extract_feature(img_path, mtcnn, resnet)
            if feat is None:
                continue
            max_similarity = 0
            for reg_feat in registry_full.values():
                sim = compute_cosine_similarity(feat, reg_feat)
                max_similarity = max(max_similarity, sim)
            stranger_total += 1
            if max_similarity >= threshold:
                stranger_wrong += 1

    fpr = stranger_wrong / stranger_total if stranger_total > 0 else 0

    return recall, fpr


def tune_threshold(class_name, base_dir):
    """对指定班级进行阈值调优"""
    print(f"\n{'='*60}")
    print(f"开始对 {class_name} 进行阈值调优")
    print(f"{'='*60}")

    print("加载FaceNet模型...")
    mtcnn = MTCNN(image_size=160, margin=0, keep_all=False, device=DEVICE)
    resnet = InceptionResnetV1(classify=False).eval()
    state_dict = torch.load(base_dir / '20180402-114759-vggface2.pt', map_location=DEVICE,
                           weights_only=False)
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('logits.')}
    resnet.load_state_dict(state_dict)
    resnet.to(DEVICE)
    print(f"模型加载完成，运行设备: {DEVICE}")

    registry_dir = base_dir / 'registries' / class_name
    registry_full, registry_short = load_registry(registry_dir)
    print(f"注册库人数: {len(registry_full)}")
    print(f"注册库short映射示例: {dict(list(registry_short.items())[:5])}")

    test_registered_dir = base_dir / 'dataset' / f'{class_name}_augmented' / 'test'
    other_class = '23人工智能2班' if '1班' in class_name else '23人工智能1班'
    test_strangers_dir = base_dir / 'dataset' / f'{other_class}_augmented' / 'test'

    print(f"已注册学生测试集: {test_registered_dir}")
    print(f"陌生人测试集(其他班级): {test_strangers_dir}")

    thresholds = np.arange(THRESHOLD_START, THRESHOLD_END, THRESHOLD_STEP)
    results = []

    print(f"\n开始遍历 {len(thresholds)} 个阈值...")

    for i, threshold in enumerate(thresholds):
        recall, fpr = evaluate_threshold(
            registry_full, registry_short, test_registered_dir, test_strangers_dir,
            threshold, mtcnn, resnet
        )
        results.append((threshold, recall, fpr))

        if (i + 1) % 5 == 0:
            print(f"进度: {i+1}/{len(thresholds)} - 当前阈值: {threshold:.3f}, Recall: {recall:.4f}, FPR: {fpr:.4f}")

    valid_results = [(th, rec, fpr) for th, rec, fpr in results if rec >= RECALL_TARGET and fpr <= FPR_TARGET]

    if valid_results:
        best_result = valid_results[0]
        best_threshold = best_result[0]
    else:
        best_idx = np.argmax([rec for _, rec, _ in results])
        best_threshold = results[best_idx][0]

    # 保存到registries文件夹下
    output_file = base_dir / 'registries' / class_name / f'threshold_{class_name}.txt'
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"注册库共 {len(registry_full)} 人\n")
        f.write(f"最佳阈值: {best_threshold:.3f}\n")
        f.write(f"召回率目标: {RECALL_TARGET*100}%\n")
        f.write(f"误识率目标: {FPR_TARGET*100}%\n")
        f.write("-" * 50 + "\n")
        for threshold, recall, fpr in results:
            f.write(f"Threshold = {threshold:.3f}: Recall = {recall:.4f}, FPR = {fpr:.4f}\n")

    print(f"\n阈值调优完成！结果已保存到: {output_file}")

    best_rec, best_fpr = None, None
    for th, rec, fpr in results:
        if abs(th - best_threshold) < 0.001:
            best_rec, best_fpr = rec, fpr
            break
    print(f"\n关键结果:")
    print(f"  最佳阈值: {best_threshold:.3f}")
    print(f"  对应召回率: {best_rec:.4f}")
    print(f"  对应误识率: {best_fpr:.4f}")

    return results, best_threshold


def main():
    """主函数"""
    BASE_DIR = Path(__file__).parent.parent

    tune_threshold('23人工智能1班', BASE_DIR)
    tune_threshold('23人工智能2班', BASE_DIR)

    print("\n" + "=" * 60)
    print("所有班级的阈值调优完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()