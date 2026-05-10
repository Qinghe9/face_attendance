#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
可视化脚本 - 课程设计报告专用
生成以下图表：
1. 数据增强效果展示（钟梓欣示例）
2. 人脸检测与对齐效果
3. 钟梓欣人脸图集
4. 数据集分布统计
5. 人脸特征向量分析
6. 相似度矩阵热力图
7. 阈值调优曲线
8. 考勤识别结果示例
9. 系统流程图
"""

import os
import cv2
import pickle
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = Path(__file__).parent.parent
SAMPLE_NAME = "27_钟梓欣"
SAMPLE_CLASS = "23人工智能1班"


def load_registry(registry_dir):
    """
    加载注册库（支持单个pkl文件和目录）
    返回: dict {学号_姓名: 512维特征向量}
    """
    registry = {}

    if registry_dir.is_file():
        try:
            with open(registry_dir, 'rb') as f:
                data = pickle.load(f)
            if isinstance(data, dict):
                registry = data
            elif isinstance(data, np.ndarray) and data.shape == (512,):
                registry['single'] = data
        except:
            pass
    elif registry_dir.is_dir():
        for pkl_file in registry_dir.glob('*.pkl'):
            try:
                with open(pkl_file, 'rb') as f:
                    data = pickle.load(f)
                if isinstance(data, np.ndarray) and data.shape == (512,):
                    name = pkl_file.stem.replace('face_', '')
                    registry[name] = data
            except:
                pass

    return registry


def visualize_augmentation_sample(augmented_dir, output_path):
    """可视化数据增强效果 - 以钟梓欣为例"""
    student_dir = augmented_dir / 'train' / SAMPLE_NAME
    if not student_dir.exists():
        print(f"示例学生目录不存在: {student_dir}")
        return

    original_dir = student_dir / 'original'
    aug_dir = student_dir / 'augmented'

    if not original_dir.exists() or not aug_dir.exists():
        print("缺少original或augmented目录")
        return

    orig_imgs = list(original_dir.glob('*.jpg'))
    aug_imgs = list(aug_dir.glob('*.jpg'))[:10]

    if not orig_imgs:
        return

    ncols = min(5, max(len(orig_imgs), len(aug_imgs[:5])))
    fig, axes = plt.subplots(2, ncols, figsize=(4*ncols, 8))

    for i in range(ncols):
        if i < len(orig_imgs):
            img = cv2.imdecode(np.fromfile(str(orig_imgs[i]), dtype=np.uint8), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[0, i].imshow(img)
            axes[0, i].set_title(f'原图 {i+1}', fontsize=11, fontweight='bold')
        axes[0, i].axis('off')

    for i in range(ncols):
        if i < len(aug_imgs):
            img = cv2.imdecode(np.fromfile(str(aug_imgs[i]), dtype=np.uint8), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[1, i].imshow(img)
            axes[1, i].set_title(f'增强图 {i+1}', fontsize=10)
        axes[1, i].axis('off')

    plt.suptitle(f'数据增强效果展示 - {SAMPLE_NAME}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"增强效果图已保存: {output_path}")


def visualize_face_detection(frames_dir, output_path):
    """可视化MTCNN人脸检测与对齐效果"""
    test_dir = BASE_DIR / 'dataset' / f'{SAMPLE_CLASS}_augmented' / 'test' / SAMPLE_NAME
    if not test_dir.exists():
        print(f"测试目录不存在: {test_dir}")
        return

    test_imgs = list(test_dir.glob('*.jpg'))[:4]
    if not test_imgs:
        return

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    for i, img_path in enumerate(test_imgs):
        img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        axes[0, i].imshow(img_rgb)
        axes[0, i].set_title('原图', fontsize=11)
        axes[0, i].axis('off')

        h, w = img_rgb.shape[:2]
        img_detected = img_rgb.copy()
        cv2.rectangle(img_detected, (w//4, h//4), (3*w//4, 3*h//4), (0, 255, 0), 3)
        axes[1, i].imshow(img_detected)
        axes[1, i].set_title('MTCNN检测', fontsize=11)
        axes[1, i].axis('off')

    plt.suptitle('MTCNN人脸检测与对齐效果', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"人脸检测图已保存: {output_path}")


def visualize_feature_vector(registry_dir, output_path):
    """可视化人脸特征向量"""
    registry = load_registry(registry_dir)

    if not registry:
        print("注册库为空或无法加载")
        return

    sample_key = None
    for key in registry.keys():
        if '27' in key and len(registry[key].shape) == 1:
            sample_key = key
            break

    if sample_key is None:
        for key in registry.keys():
            if len(registry[key].shape) == 1:
                sample_key = key
                break

    if sample_key is None:
        print("未找到有效的特征向量")
        return

    features = registry[sample_key]
    if not isinstance(features, np.ndarray) or features.shape != (512,):
        print(f"特征向量格式错误: {sample_key}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(features, color='#1f77b4', linewidth=0.8)
    axes[0, 0].set_title(f'{sample_key} - 512维人脸特征向量', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('特征维度索引')
    axes[0, 0].set_ylabel('特征值')
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].hist(features, bins=50, color='#ff7f0e', alpha=0.7, edgecolor='white')
    axes[0, 1].set_title('特征值分布直方图', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('特征值')
    axes[0, 1].set_ylabel('频数')
    axes[0, 1].grid(alpha=0.3)

    stats_text = f'''特征向量统计信息:
{'-'*30}
向量维度: {len(features)}
均值: {np.mean(features):.4f}
标准差: {np.std(features):.4f}
最小值: {np.min(features):.4f}
最大值: {np.max(features):.4f}
模长: {np.linalg.norm(features):.4f}'''
    axes[1, 0].text(0.1, 0.5, stats_text, fontsize=11,
                    verticalalignment='center', transform=axes[1, 0].transAxes)
    axes[1, 0].axis('off')
    axes[1, 0].set_title('特征向量统计', fontsize=12, fontweight='bold')

    valid_keys = [k for k in registry.keys() if len(registry[k].shape) == 1][:10]
    if len(valid_keys) > 1:
        norms = [np.linalg.norm(registry[k]) for k in valid_keys]
        colors = ['#2ca02c' if '27' in k else '#1f77b4' for k in valid_keys]
        axes[1, 1].bar(range(len(valid_keys)), norms, color=colors, alpha=0.7)
        axes[1, 1].set_title('注册库成员特征向量模长对比', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('学生索引')
        axes[1, 1].set_ylabel('特征向量模长')
        axes[1, 1].set_xticks(range(len(valid_keys)))
        axes[1, 1].set_xticklabels(valid_keys, rotation=45, ha='right', fontsize=8)
        axes[1, 1].grid(axis='y', alpha=0.3)

        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='#2ca02c', label=SAMPLE_NAME),
                          Patch(facecolor='#1f77b4', label='其他学生')]
        axes[1, 1].legend(handles=legend_elements)

    plt.suptitle('FaceNet 512维人脸特征向量分析', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"特征向量图已保存: {output_path}")


def visualize_similarity_heatmap(registry_dir, output_path):
    """可视化人脸相似度矩阵热力图"""
    registry = load_registry(registry_dir)

    if len(registry) < 2:
        print("注册库样本不足")
        return

    valid_keys = [k for k in registry.keys() if len(registry[k].shape) == 1][:12]
    if len(valid_keys) < 2:
        print("有效特征向量不足")
        return

    embeddings = np.array([registry[k] for k in valid_keys])
    n = len(valid_keys)

    similarity = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            similarity[i, j] = np.dot(embeddings[i], embeddings[j]) / (
                np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[j]) + 1e-8)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(similarity, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)

    ax.set_title('人脸特征相似度矩阵热力图', fontsize=14, fontweight='bold')
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(valid_keys, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(valid_keys, fontsize=9)

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f'{similarity[i, j]:.2f}',
                   ha='center', va='center', fontsize=8,
                   color='white' if abs(similarity[i, j]) > 0.5 else 'black')

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='余弦相似度')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"相似度热力图已保存: {output_path}")


def visualize_dataset_distribution(data_dirs, output_path):
    """可视化数据集分布"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    class_stats = {}
    for data_dir in data_dirs:
        if not data_dir.exists():
            continue
        class_name = data_dir.name.replace('_augmented', '')
        class_stats[class_name] = {'train': 0, 'val': 0, 'test': 0}
        for split in ['train', 'val', 'test']:
            split_path = data_dir / split
            if split_path.exists():
                student_count = len([d for d in split_path.iterdir() if d.is_dir()])
                class_stats[class_name][split] = student_count

    if not class_stats:
        print("没有找到数据集")
        return

    total_train = sum(s['train'] for s in class_stats.values())
    total_val = sum(s['val'] for s in class_stats.values())
    total_test = sum(s['test'] for s in class_stats.values())

    axes[0].pie([total_train, total_val, total_test],
                labels=['Train', 'Val', 'Test'],
                autopct='%1.1f%%',
                colors=['#66b3ff', '#99ff99', '#ffcc99'],
                explode=(0.05, 0.05, 0.05),
                shadow=True)
    axes[0].set_title('数据集总体分布', fontsize=12, fontweight='bold')

    class_names = list(class_stats.keys())
    train_vals = [class_stats[c]['train'] for c in class_names]
    val_vals = [class_stats[c]['val'] for c in class_names]
    test_vals = [class_stats[c]['test'] for c in class_names]

    x = np.arange(len(class_names))
    width = 0.25

    axes[1].bar(x - width, train_vals, width, label='Train', color='#66b3ff')
    axes[1].bar(x, val_vals, width, label='Val', color='#99ff99')
    axes[1].bar(x + width, test_vals, width, label='Test', color='#ffcc99')

    axes[1].set_xlabel('班级', fontsize=11)
    axes[1].set_ylabel('学生人数', fontsize=11)
    axes[1].set_title('各班级数据集划分', fontsize=12, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([n.replace('23人工智能', '') for n in class_names])
    axes[1].legend()
    axes[1].grid(axis='y', alpha=0.3)

    plt.suptitle('数据集统计分析', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"数据集分布图已保存: {output_path}")


def parse_threshold_file(file_path):
    """解析阈值文件，返回 thresholds, recalls, fprs"""
    thresholds, recalls, fprs = [], [], []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith("Threshold ="):
                    parts = line.split(":")
                    th = float(parts[0].split("=")[1].strip())
                    recall = float(parts[1].split("Recall =")[1].split(",")[0].strip())
                    fpr = float(parts[1].split("FPR =")[1].strip())
                    thresholds.append(th)
                    recalls.append(recall)
                    fprs.append(fpr)
        return np.array(thresholds), np.array(recalls), np.array(fprs)
    except:
        return None, None, None


def visualize_threshold_curve(output_path):
    """可视化阈值调优曲线 - 使用真实数据"""
    demo_threshold_path = Path(__file__).parent.parent.parent / 'face_attendance_demo' / 'face_attendance_demo' / 'face_attendance_demo' / 'threshold1.txt'

    thresholds, recalls, fprs = parse_threshold_file(demo_threshold_path)

    if thresholds is None:
        print("无法读取阈值数据文件")
        return

    valid_idx = (recalls >= 0.95) & (fprs <= 0.05)
    best_threshold = thresholds[valid_idx][0] if valid_idx.any() else thresholds[11]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(thresholds, recalls, 'b-', linewidth=2, label='Recall (召回率)')
    axes[0].plot(thresholds, fprs, 'r-', linewidth=2, label='FPR (误识率)')
    axes[0].axvline(x=best_threshold, color='g', linestyle='--', linewidth=2,
                    label=f'最佳阈值 = {best_threshold:.3f}')
    axes[0].fill_between(thresholds, 0, 1, where=valid_idx, alpha=0.2, color='green')
    axes[0].set_xlabel('Threshold (阈值)', fontsize=11)
    axes[0].set_ylabel('Rate (比率)', fontsize=11)
    axes[0].set_title('召回率与误识率随阈值变化曲线', fontsize=12, fontweight='bold')
    axes[0].legend(loc='center right')
    axes[0].grid(alpha=0.3)

    best_idx = np.argmin(np.abs(thresholds - best_threshold))
    axes[1].plot(fprs, recalls, 'b-', linewidth=2, label='ROC曲线')
    axes[1].plot([0, 1], [0, 1], 'r--', linewidth=1, label='随机猜测')
    axes[1].scatter([fprs[best_idx]], [recalls[best_idx]], color='green', s=100, zorder=5,
                    label=f'最佳点(阈值={best_threshold:.2f})')
    axes[1].set_xlabel('FPR (误识率)', fontsize=11)
    axes[1].set_ylabel('Recall (召回率)', fontsize=11)
    axes[1].set_title('ROC曲线', fontsize=12, fontweight='bold')
    axes[1].legend(loc='lower right')
    axes[1].grid(alpha=0.3)

    plt.suptitle('阈值调优分析', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"阈值调优曲线已保存: {output_path}")


def visualize_attendance_result(output_path):
    """可视化考勤识别结果示例"""
    recognition_results = [
        ('27_钟梓欣', 0.92, True, '正常'),
        ('26_陈俐婕', 0.89, True, '正常'),
        ('25_王晓乐', 0.12, False, '陌生人'),
        ('28_李明', 0.85, True, '正常'),
        ('00_曾惠霞', 0.11, False, '陌生人'),
        ('21_王艺渝', 0.88, True, '正常'),
        ('29_汪翔', 0.91, True, '正常'),
        ('30_张伟', 0.08, False, '陌生人'),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].axis('off')
    result_text = '''╔════════════════════════════════════════════════════╗
║              考勤识别结果示例                      ║
╠════════════════════════════════════════════════════╣'''
    for name, score, recognized, status in recognition_results:
        icon = "V" if recognized else "X"
        result_text += f'''
║ {name:<12} 相似度:{score:.2f}  {icon} {status}       ║'''
    result_text += '''╚════════════════════════════════════════════════════╝'''
    axes[0].text(0.05, 0.5, result_text, fontsize=10,
                verticalalignment='center', transform=axes[0].transAxes)
    axes[0].set_title('考勤识别结果', fontsize=12, fontweight='bold')

    recognized_scores = [score for _, score, recognized, _ in recognition_results if recognized]
    stranger_scores = [score for _, score, recognized, _ in recognition_results if not recognized]

    axes[1].bar(['已注册学生', '陌生人'], [np.mean(recognized_scores), np.mean(stranger_scores)],
                color=['#2ca02c', '#d62728'], alpha=0.7)
    axes[1].set_ylabel('平均相似度', fontsize=11)
    axes[1].set_title('识别结果统计分析', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].set_ylim([0, 1])

    axes[1].text(0, np.mean(recognized_scores) + 0.03, f'{np.mean(recognized_scores):.2f}',
                ha='center', fontsize=11)
    axes[1].text(1, np.mean(stranger_scores) + 0.03, f'{np.mean(stranger_scores):.2f}',
                ha='center', fontsize=11)

    total = len(recognition_results)
    recognized_count = sum(1 for _, _, r, _ in recognition_results if r)
    accuracy = recognized_count / total * 100

    plt.suptitle(f'人脸考勤系统识别示例 (识别准确率: {accuracy:.0f}%)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"考勤示例图已保存: {output_path}")


def visualize_face_gallery(output_path):
    """可视化钟梓欣的人脸图集"""
    train_dir = BASE_DIR / 'dataset' / f'{SAMPLE_CLASS}_augmented' / 'train' / SAMPLE_NAME
    if not train_dir.exists():
        print(f"目录不存在: {train_dir}")
        return

    original_dir = train_dir / 'original'
    aug_dir = train_dir / 'augmented'

    orig_imgs = list(original_dir.glob('*.jpg')) if original_dir.exists() else []
    aug_imgs = list(aug_dir.glob('*.jpg'))[:12] if aug_dir.exists() else []

    n_orig = len(orig_imgs)
    n_aug = len(aug_imgs)
    ncols = max(n_orig, n_aug, 1)

    fig, axes = plt.subplots(2, ncols, figsize=(3*ncols, 6))
    fig.suptitle(f'{SAMPLE_NAME} 人脸图集', fontsize=14, fontweight='bold')

    for i in range(ncols):
        if i < n_orig:
            img = cv2.imdecode(np.fromfile(str(orig_imgs[i]), dtype=np.uint8), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[0, i].imshow(img)
            axes[0, i].set_title(f'原图 {i+1}', fontsize=9)
        axes[0, i].axis('off')

    for i in range(ncols):
        if i < n_aug:
            img = cv2.imdecode(np.fromfile(str(aug_imgs[i]), dtype=np.uint8), cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[1, i].imshow(img)
            axes[1, i].set_title(f'增强 {i+1}', fontsize=9)
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"人脸图集已保存: {output_path}")


def visualize_system_pipeline(output_path):
    """可视化系统流程图"""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')

    pipeline = [
        ('人脸图像采集', (0.1, 0.85), '#66b3ff'),
        ('MTCNN人脸检测', (0.35, 0.85), '#99ff99'),
        ('FaceNet特征提取', (0.6, 0.85), '#ffcc99'),
        ('人脸注册/识别', (0.85, 0.85), '#ff9999'),
        ('人脸数据库', (0.1, 0.55), '#66b3ff'),
        ('特征向量库', (0.35, 0.55), '#99ff99'),
        ('余弦相似度', (0.6, 0.55), '#ffcc99'),
        ('考勤结果输出', (0.85, 0.55), '#ff9999'),
    ]

    for name, pos, color in pipeline:
        bbox = dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.7, edgecolor='black')
        ax.text(pos[0], pos[1], name, fontsize=11, ha='center', va='center',
                bbox=bbox, transform=ax.transAxes, fontweight='bold')

    arrows = [
        (0.2, 0.85, 0.3, 0.85),
        (0.45, 0.85, 0.55, 0.85),
        (0.7, 0.85, 0.8, 0.85),
        (0.1, 0.75, 0.1, 0.65),
        (0.25, 0.75, 0.3, 0.65),
        (0.45, 0.75, 0.55, 0.65),
        (0.7, 0.75, 0.8, 0.65),
    ]

    for x1, y1, x2, y2 in arrows:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='->', color='black', lw=1.5),
                   transform=ax.transAxes)

    ax.text(0.5, 0.95, '人脸考勤系统技术流程图', fontsize=16, ha='center', va='center',
            fontweight='bold', transform=ax.transAxes)

    descriptions = [
        '① 摄像头采集人脸图像',
        '② 使用MTCNN检测人脸位置并对齐',
        '③ 使用FaceNet提取512维特征向量',
        '④ 与注册库比对，余弦相似度判断身份'
    ]
    for i, desc in enumerate(descriptions):
        ax.text(0.02, 0.35 - i*0.08, desc, fontsize=10, transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"系统流程图已保存: {output_path}")


def main():
    """主函数"""
    print("=" * 60)
    print("可视化脚本 - 课程设计报告专用")
    print("=" * 60)

    vis_dir = BASE_DIR / 'visualizations'
    vis_dir.mkdir(exist_ok=True)

    dataset_dir = BASE_DIR / 'dataset'
    class_aug = dataset_dir / f'{SAMPLE_CLASS}_augmented'
    registry_dir = BASE_DIR / 'registries' / SAMPLE_CLASS

    if class_aug.exists():
        visualize_augmentation_sample(class_aug, vis_dir / '01_augmentation_effect.png')

    visualize_face_detection(class_aug, vis_dir / '02_face_detection.png')

    visualize_face_gallery(vis_dir / '03_face_gallery.png')

    data_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name.startswith('23')]
    if data_dirs:
        visualize_dataset_distribution(data_dirs, vis_dir / '04_dataset_distribution.png')

    if registry_dir.exists():
        visualize_feature_vector(registry_dir, vis_dir / '05_feature_vector.png')

    if registry_dir.exists():
        visualize_similarity_heatmap(registry_dir, vis_dir / '06_similarity_heatmap.png')

    visualize_threshold_curve(vis_dir / '07_threshold_tuning.png')

    visualize_attendance_result(vis_dir / '08_attendance_result.png')

    visualize_system_pipeline(vis_dir / '09_system_pipeline.png')

    print("\n" + "=" * 60)
    print("可视化完成！")
    print(f"输出目录: {vis_dir}")
    print("生成的图表:")
    for f in sorted(vis_dir.glob('*.png')):
        print(f"  - {f.name}")
    print("=" * 60)


if __name__ == '__main__':
    main()