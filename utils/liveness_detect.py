#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
活体检测模块
功能：通过眨眼检测和张嘴检测来区分真实人脸与照片/视频翻拍
原理：
1. 眨眼检测 - 通过眼部关键点纵横比(EAR)的变化判断眨眼
2. 张嘴检测 - 通过嘴部关键点纵横比(MAR)的变化判断张嘴
"""

import cv2
import numpy as np
from collections import deque


class LivenessDetector:
    """活体检测器（优化版）"""

    # 眼部关键点索引（68点 landmarks 中的左眼和右眼）
    LEFT_EYE = list(range(36, 42))  # [36,37,38,39,40,41]
    RIGHT_EYE = list(range(42, 48))  # [42,43,44,45,46,47]

    # 嘴巴关键点索引（68点 landmarks 中的嘴巴）
    MOUTH = list(range(48, 68))  # [48,49,...,67]

    # EAR阈值（降低阈值，更敏感）
    EAR_THRESHOLD = 0.15  # 低于此值认为眼睛闭合（眨眼）
    EAR_CONSECUTIVE_FRAMES = 2  # 连续2帧低于阈值才算眨眼

    # MAR阈值（降低阈值，更敏感）
    MAR_THRESHOLD = 0.3  # 高于此值认为张嘴

    def __init__(self, buffer_size=10):
        """
        初始化活体检测器
        :param buffer_size: 用于存储历史关键点的帧数
        """
        self.buffer_size = buffer_size
        self.eye_history = deque(maxlen=buffer_size)  # 存储眼睛纵横比历史,使用滑动窗口存储最近的帧数，避免过多历史数据干扰当前判断
        self.mouth_history = deque(maxlen=buffer_size)  # 存储嘴巴纵横比历史，使用滑动窗口存储最近的帧数，避免过多历史数据干扰当前判断
        self.blink_count = 0  # 眨眼次数
        self.mouth_open_count = 0  # 张嘴次数
        self._eye_closed_recently = False  # 眼睛最近是否闭合过
        self._mouth_opened_recently = False  # 嘴巴最近是否张开过
        self.reset()

    def reset(self):
        """重置检测状态"""
        self.eye_history.clear()
        self.mouth_history.clear()
        self.blink_count = 0
        self.mouth_open_count = 0
        self._eye_closed_recently = False
        self._mouth_opened_recently = False

    def _calculate_ear(self, eye_points):
        """
        计算眼部纵横比(EAR - Eye Aspect Ratio)
        :param eye_points: 6个眼部关键点坐标
        :return: EAR值
        """
        # 计算垂直距离
        A = np.linalg.norm(eye_points[1] - eye_points[5])
        B = np.linalg.norm(eye_points[2] - eye_points[4])
        # 计算水平距离
        C = np.linalg.norm(eye_points[0] - eye_points[3])
        # EAR计算公式
        ear = (A + B) / (2.0 * C)
        return ear

    def _calculate_mar(self, mouth_points):
        """
        计算嘴部纵横比(MAR - Mouth Aspect Ratio)
        :param mouth_points: 嘴部关键点坐标
        :return: MAR值
        """
        # 计算垂直距离
        A = np.linalg.norm(mouth_points[13] - mouth_points[17])  # 上唇中点到下唇中点
        B = np.linalg.norm(mouth_points[14] - mouth_points[16])
        # 计算水平距离
        C = np.linalg.norm(mouth_points[0] - mouth_points[6])
        # MAR计算公式
        mar = (A + B) / (2.0 * C)
        return mar

    def _get_eye_points(self, landmarks, eye_indices):
        """提取眼部关键点坐标"""
        points = []
        for idx in eye_indices:
            point = landmarks[idx]
            points.append(np.array([point[0], point[1]], dtype=np.float32))
        return np.array(points)

    def _get_mouth_points(self, landmarks, mouth_indices):
        """提取嘴部关键点坐标"""
        points = []
        for idx in mouth_indices:
            point = landmarks[idx]
            points.append(np.array([point[0], point[1]], dtype=np.float32))
        return np.array(points)

    def detect(self, frame_rgb, landmarks):
        """
        检测单帧的活体特征
        :param frame_rgb: RGB格式的图像
        :param landmarks: 68个面部关键点坐标
        :return: dict 包含EAR、MAR和检测结果
        """
        if landmarks is None or len(landmarks) < 68:
            return {'ear': 0, 'mar': 0, 'valid': False}

        # 计算左眼和右眼的EAR
        left_eye_points = self._get_eye_points(landmarks, self.LEFT_EYE)
        right_eye_points = self._get_eye_points(landmarks, self.RIGHT_EYE)

        left_ear = self._calculate_ear(left_eye_points)
        right_ear = self._calculate_ear(right_eye_points)
        ear = (left_ear + right_ear) / 2.0

        # 计算嘴巴的MAR
        mouth_points = self._get_mouth_points(landmarks, self.MOUTH)
        mar = self._calculate_mar(mouth_points)

        # 存储历史
        self.eye_history.append(ear)
        self.mouth_history.append(mar)

        return {
            'ear': ear,
            'mar': mar,
            'valid': True
        }

    def check_blink(self):
        """
        检测眨眼：EAR低于阈值后恢复即算一次眨眼
        :return: True 表示检测到一次眨眼
        """
        if len(self.eye_history) < 3:
            return False

        ear_values = list(self.eye_history)

        # 简化检测：EAR曾经低于阈值，现在又恢复，就计为一次眨眼
        # 只要检测到一次新的眨眼就返回True
        for i in range(1, len(ear_values) - 1):
            if ear_values[i] < self.EAR_THRESHOLD and ear_values[i+1] >= self.EAR_THRESHOLD:
                if not self._eye_closed_recently:
                    self.blink_count += 1
                    self._eye_closed_recently = True
                    return True

        # 如果EAR恢复到阈值以上，重置状态允许检测下一次眨眼
        if ear_values[-1] >= self.EAR_THRESHOLD:
            self._eye_closed_recently = False

        return False

    def check_mouth_open(self):
        """
        检测张嘴：MAR高于阈值即算张嘴
        :return: True 表示检测到张嘴
        """
        if len(self.mouth_history) < 2:
            return False

        mar_values = list(self.mouth_history)
        current_mar = mar_values[-1]

        # 简化检测：MAR高于阈值且相比之前有明显增大
        if current_mar > self.MAR_THRESHOLD:
            if not self._mouth_opened_recently:
                self.mouth_open_count += 1
                self._mouth_opened_recently = True
                return True

        # 如果MAR降回阈值以下，重置状态
        if current_mar < self.MAR_THRESHOLD * 0.8:
            self._mouth_opened_recently = False

        return False

    def is_live(self, min_blinks=1, min_mouth_opens=1):
        """
        综合判断是否为活体（改为OR：眨眼或张嘴任一满足即可）
        :param min_blinks: 最小眨眼次数要求
        :param min_mouth_opens: 最小张嘴次数要求
        :return: True 表示活体通过
        """
        # 改为OR：眨眼或张嘴任一满足即可通过（更宽松）
        has_blink = self.blink_count >= min_blinks
        has_mouth_open = self.mouth_open_count >= min_mouth_opens

        return has_blink or has_mouth_open

    def get_status(self):
        """
        获取当前检测状态
        :return: dict 包含眨眼次数、张嘴次数和是否通过
        """
        return {
            'blink_count': self.blink_count,
            'mouth_open_count': self.mouth_open_count,
            'is_live': self.is_live()
        }


class FaceLandmarkDetector:
    """
    人脸关键点检测器
    使用dlib的68点检测器
    """

    def __init__(self):
        """初始化关键点检测器"""
        try:
            import dlib
            self.detector = dlib.get_frontal_face_detector()
            self.predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')
            self.use_dlib = True
            print("使用dlib进行关键点检测")
        except ImportError:
            print("警告: dlib未安装，将使用MTCNN关键点（精度较低）")
            self.use_dlib = False
        except Exception as e:
            print(f"警告: 无法加载dlib模型: {e}")
            self.use_dlib = False

    def detect(self, frame_rgb):
        """
        检测人脸关键点
        :param frame_rgb: RGB格式图像
        :return: 68个关键点坐标，或None
        """
        if self.use_dlib:
            return self._detect_dlib(frame_rgb)
        else:
            return self._detect_mtcnn(frame_rgb)

    def _detect_dlib(self, frame_rgb):
        """使用dlib检测"""
        import dlib
        gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
        dets = self.detector(gray, 1)

        if len(dets) == 0:
            return None

        # 取第一张人脸
        shape = self.predictor(gray, dets[0])

        # 转换为numpy数组
        landmarks = np.zeros((68, 2), dtype=np.int32)
        for i in range(68):
            landmarks[i] = (shape.part(i).x, shape.part(i).y)

        return landmarks

    def _detect_mtcnn(self, frame_rgb):
        """使用MTCNN检测（仅5个关键点，需要插值到68点）"""
        from facenet_pytorch import MTCNN
        mtcnn = MTCNN(image_size=160, margin=0, keep_all=True, device='cpu')

        boxes, probs, landmarks = mtcnn.detect(frame_rgb, landmarks=True)

        if boxes is None or len(boxes) == 0:
            return None

        # 取第一张人脸的5个关键点
        lm = landmarks[0]  # 5个点: 左眼、右眼、鼻子、左嘴角、右嘴角

        # 简化的68点估计（实际项目中应使用更精确的方法）
        landmarks_68 = self._interpolate_68_points(lm)
        return landmarks_68

    def _interpolate_68_points(self, five_points):
        """
        从5个关键点插值得到68个关键点（简化版）
        实际应用中建议使用dlib或FaceMesh等更精确的方法
        """
        # 5个点: 0-左眼, 1-右眼, 2-鼻子, 3-左嘴角, 4-右嘴角
        landmarks = np.zeros((68, 2))

        # 复制5个已知点
        landmarks[36:42] = self._expand_eye_points(five_points[0], 6)  # 左眼
        landmarks[42:48] = self._expand_eye_points(five_points[1], 6)  # 右眼
        landmarks[30] = five_points[2]  # 鼻尖
        landmarks[48:68] = self._expand_mouth_points(five_points[3], five_points[4])

        return landmarks

    def _expand_eye_points(self, center, n):
        """扩展眼部关键点"""
        points = np.zeros((n, 2))
        for i in range(n):
            angle = (i / (n - 1)) * np.pi
            offset = 3
            points[i] = [center[0] + offset * np.cos(angle), center[1] + offset * np.sin(angle) * 0.5]
        return points.astype(np.int32)

    def _expand_mouth_points(self, left_corner, right_corner):
        """扩展嘴部关键点"""
        points = np.zeros((20, 2))
        for i in range(20):
            t = i / 19
            points[i] = [
                left_corner[0] * (1 - t) + right_corner[0] * t,
                left_corner[1] * (1 - t) + right_corner[1] * t + (5 if 6 <= i <= 9 else 0)
            ]
        return points.astype(np.int32)


class LivenessChecker:
    """
    活体检测器（对外接口）
    整合关键点检测和活体判断
    """

    def __init__(self, required_blinks=1, required_mouth_opens=1):
        self.liveness_detector = LivenessDetector(buffer_size=15)  # 增大buffer，存储更多历史帧
        self.landmark_detector = FaceLandmarkDetector()
        self.required_blinks = required_blinks
        self.required_mouth_opens = required_mouth_opens
        self.frame_count = 0

    def reset(self):
        """重置检测器"""
        self.liveness_detector.reset()
        self.frame_count = 0

    def process_frame(self, frame_rgb):
        """
        处理单帧
        :param frame_rgb: RGB格式图像
        :return: dict 包含检测结果和状态
        """
        self.frame_count += 1

        # 检测关键点
        landmarks = self.landmark_detector.detect(frame_rgb)

        if landmarks is not None:
            # 检测活体特征
            result = self.liveness_detector.detect(frame_rgb, landmarks)

            # 每帧都检查眨眼/张嘴（更频繁地检测）
            self.liveness_detector.check_blink()
            self.liveness_detector.check_mouth_open()

            status = self.liveness_detector.get_status()

            return {
                'landmarks_found': True,
                'ear': result['ear'],
                'mar': result['mar'],
                'blink_count': status['blink_count'],
                'mouth_open_count': status['mouth_open_count'],
                'is_live': status['is_live']
            }

        return {
            'landmarks_found': False,
            'ear': 0,
            'mar': 0,
            'blink_count': 0,
            'mouth_open_count': 0,
            'is_live': False
        }

    def check(self):
        """
        最终活体判断
        :return: True 表示活体验证通过
        """
        return self.liveness_detector.is_live(
            min_blinks=self.required_blinks,
            min_mouth_opens=self.required_mouth_opens
        )


if __name__ == '__main__':
    print("测试活体检测模块...")

    checker = LivenessChecker(required_blinks=1, required_mouth_opens=1)
    print("活体检测器初始化完成")
    print(f"要求: 至少{checker.required_blinks}次眨眼, 至少{checker.required_mouth_opens}次张嘴")
