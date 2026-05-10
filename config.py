# -*- coding: utf-8 -*-
"""全局配置文件"""

import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据库配置
DB_HOST = 'localhost'
DB_PORT = 3306
DB_USER = 'root'
DB_PASSWORD = '123456'  # MySQL密码
DB_NAME = 'face_attendance'

#指定字符集为 utf8mb4以支持中文存储
SQLALCHEMY_DATABASE_URI = f'mysql+pymysql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4'
#关闭 SQLAlchemy 对对象修改的追踪，节省内存并提高性能
SQLALCHEMY_TRACK_MODIFICATIONS = False

# 密钥配置：用于 Flask 会话管理和其他安全相关功能
SECRET_KEY = 'face-attendance-secret-key-2024'

# 人脸识别配置
FACE_SIZE = 160  # MTCNN输出的人脸尺寸
MARGIN = 0       # 人脸裁剪边距
FACE_FEATURE_DIM = 512  # FaceNet特征向量维度

# 阈值
DEFAULT_THRESHOLD = 0.563

# 考勤时间配置
CLASS_START_TIME = "10:25:00"   # 上课时间（正常）
CLASS_LATE_TIME = "10:40:00"    # 迟到截止时间

# 数据目录
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# 预训练模型路径
MTCNN_MODEL_PATH = None # MTCNN使用默认权重，无需指定路径
FACENET_WEIGHTS_PATH = os.path.join(BASE_DIR, '20180402-114759-vggface2.pt')

# 特征库路径
REGISTRY_DIR = os.path.join(BASE_DIR, 'registries')
os.makedirs(REGISTRY_DIR, exist_ok=True)


def get_class_registry_dir(class_name):
    """根据班级名称获取该班级的注册库文件夹路径"""
    safe_class_name = class_name.replace('/', '_').replace('\\', '_')
    return os.path.join(REGISTRY_DIR, safe_class_name)

# 中文字体
FONT_PATH = os.path.join(BASE_DIR, 'simhei.ttf')

# 上传文件目录
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

# 考勤照片目录
ATTENDANCE_PHOTOS_DIR = os.path.join(BASE_DIR, 'attendance_photos')
os.makedirs(ATTENDANCE_PHOTOS_DIR, exist_ok=True)
