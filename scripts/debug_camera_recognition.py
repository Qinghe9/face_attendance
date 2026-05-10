#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
调试摄像头人脸识别 - 实时显示识别距离
"""
import os
import sys
import cv2
import pickle
import numpy as np
from pathlib import Path

# 设置UTF-8编码
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

BASE_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BASE_DIR))

from utils.face_recognition import FaceRecognizer, load_registry
from config import REGISTRY_DIR


def main():
    print("=" * 60)
    print("摄像头人脸识别调试")
    print("=" * 60)

    # 加载特征库
    registry_path = os.path.join(REGISTRY_DIR, '23人工智能1班/registry.pkl')
    registry = load_registry(registry_path)
    print(f"\n加载特征库: {len(registry)} 人")

    # 打印前5个注册人员
    print("\n注册人员示例:")
    for i, key in enumerate(list(registry.keys())[:5]):
        print(f"  {key}")

    # 初始化识别器
    recognizer = FaceRecognizer()

    # 打开摄像头
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\n按 'q' 退出")
    print("按 's' 保存当前帧到 debug_frame.jpg")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法读取摄像头")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        rgb_frame_cv = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # 检测人脸
        face_tensor = recognizer.detect_and_align(rgb_frame_cv)#检测到的人脸图像经过对齐和预处理后转换为Tensor

        if face_tensor is not None:
            # 提取特征
            feature = recognizer.extract_feature(face_tensor)#512维特征向量

            # 计算与特征库中所有人的距离
            keys = list(registry.keys())
            embeddings = np.array(list(registry.values()))
            dists = np.linalg.norm(embeddings - feature, axis=1) #计算欧氏距离
            min_idx = np.argmin(dists) #找到距离最小的索引
            min_dist = dists[min_idx] #最小距离
            min_name = keys[min_idx] #最小距离对应的名字

            # 显示结果
            threshold = 0.8
            if min_dist < threshold:
                label = f"{min_name} (距离:{min_dist:.3f})"
                color = (0, 255, 0)  # 绿色
            else:
                label = f"陌生人 (最近:{min_name} {min_dist:.3f})"
                color = (0, 0, 255)  # 红色

            # 在画面上显示
            h, w = frame.shape[:2]
            cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
            cv2.putText(frame, f"阈值: {threshold}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # 显示距离分布
            cv2.putText(frame, f"Top 3:", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            sorted_idx = np.argsort(dists)
            for i in range(min(3, len(dists))):
                idx = sorted_idx[i]
                cv2.putText(frame, f"  {keys[idx]}: {dists[idx]:.3f}", (10, 140 + i*30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            print(f"\n最小距离: {min_name} = {min_dist:.4f} (阈值={threshold})")
        else:
            cv2.putText(frame, "未检测到人脸", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            print("未检测到人脸")

        cv2.imshow("Camera Debug", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            cv2.imwrite("debug_frame.jpg", frame)
            print("保存帧到 debug_frame.jpg")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()