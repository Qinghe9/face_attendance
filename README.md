# 人脸识别考勤系统

基于 FaceNet + MTCNN 的人脸识别考勤系统，支持活体检测、实时考勤管理和多用户角色。

更详细的步骤请查看doc文件夹下的文件

## 技术栈

![](figures\1.png)

| 类别 | 技术 |
|------|------|
| 人脸检测 | MTCNN |
| 特征提取 | FaceNet (InceptionResnetV1, 512维向量) |
| 活体检测 | 眨眼检测 + 张嘴检测 (基于 EAR/MAR) |
| Web 框架 | Flask 3.0 + Flask-Login + Flask-CORS |
| 数据库 | SQLite (开发) / MySQL (生产) |
| 前端 | Bootstrap 5 + 原生 JS |
| 深度学习 | PyTorch 2.2 + torchvision |
| 图像处理 | OpenCV 4.10 + Pillow |

## 项目结构

```
face_attendance/
├── app.py                     # Flask 主应用入口
├── config.py                  # 配置文件
├── requirements.txt           # pip 依赖
├── conda_env.yml             # Conda 环境配置
│
├── models/
│   └── database.py           # SQLAlchemy 数据模型
│
├── utils/
│   ├── face_recognition.py   # 人脸检测、对齐、特征提取、比対
│   ├── liveness_detect.py    # 眨眼/张嘴活体检测
│   └── attendance.py         # 考勤状态逻辑
│
├── scripts/
│   ├── preprocess_data.py    # 数据增强（亮度、翻转、旋转等）
│   ├── build_registries.py   # 构建人脸特征库
│   ├── register_faces.py    # 单个学生人脸注册
│   ├── register_class_faces.py # 批量班级人脸注册
│   ├── test_recognition.py   # 单图识别测试
│   ├── test_all_recognition.py # 批量识别测试
│   └── generate_threshold.py # 阈值优化
│
├── templates/                 # HTML 模板
├── data/                     # 原始数据集
├── dataset/                  # 增强后数据集
├── registries/              # 人脸特征库
├── attendance_photos/       # 考勤拍摄照片
└── uploads/                 # 上传文件
```

## 快速启动

### 1. 环境配置

**使用 Conda（推荐）：**
```bash
conda env create -f conda_env.yml
conda activate face_attendance
```

**使用 pip：**
```bash
pip install -r requirements.txt
```

### 2. 下载预训练模型

下载 FaceNet 预训练权重文件：
```
20180402-114759-vggface2.pt
```
放置到项目根目录。

下载地址：https://github.com/timesler/facenet-pytorch

### 3. 配置数据库

> **注意**：SQLAlchemy 只会创建表，不会创建数据库本身。因此使用 MySQL 时必须先手动创建数据库。

**方式一：MySQL（默认，推荐）**

1. 确保 MySQL 服务已启动
2. 登录 MySQL，创建空数据库：
```sql
mysql -u root -p
CREATE DATABASE face_attendance CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
EXIT;
```
3. 确认 `config.py` 中的密码正确：
```python
DB_PASSWORD = '123456'  # 你的MySQL密码
```

**方式二：SQLite（无需安装数据库软件，推荐开发测试使用）**

修改 `config.py`，将数据库 URI 改为：
```python
SQLALCHEMY_DATABASE_URI = 'sqlite:///face_attendance.db'
```
SQLite 无需任何额外配置，自动创建 `face_attendance.db` 文件。

### 4. 初始化数据库并运行

```bash
python init_db.py
python app.py
```

> 或者用一行命令：
> ```bash
> python -c "from models.database import db, init_db, create_test_data; from app import app; init_db(app); create_test_data(app)"
> ```
```

> 如果使用 MySQL 时报错 `Unknown database 'face_attendance'`，请回到步骤 3 确认已执行 `CREATE DATABASE` 命令。

### 5. 测试账号

| 角色 | 用户名 | 密码 |
|------|--------|------|
| 教师 | `Qinghe` | `123456` |
| 学生 | 学号 | `123456` |

## 主要功能

### 教师端
- **学生管理**：添加、删除、更新学生信息
- **课程管理**：创建、删除课程，设置上课时间
- **人脸采集**：通过摄像头采集学生人脸
- **发起考勤**：通过摄像头进行实时考勤（含活体检测）
- **考勤报表**：按日/周/学期查看出勤情况，支持导出 CSV/Excel

### 学生端
- 查看个人出勤记录和统计

## 活体检测机制

系统通过以下两种方式防止照片/视频欺骗：

1. **眨眼检测**：计算 EAR（眼睛纵横比），阈值 0.15，需检测到至少 1 次眨眼
2. **张嘴检测**：计算 MAR（嘴巴纵横比），阈值 0.3，需检测到至少 1 次张嘴

学生必须面对摄像头完成**至少 1 次眨眼**或**张嘴动作**才能通过验证。

## 考勤状态规则

| 状态 | 条件 |
|------|------|
| Normal（正常） | 课程开始前签到 |
| Late（迟到） | 课程开始后 ~15 分钟内签到 |
| Absent（缺勤） | 超过迟到时间未签到 |

## 数据预处理（可选）

如需增强人脸数据，可运行：

​```bash
python scripts/preprocess_data.py
```

增强方式包括：亮度/对比度调整、水平翻转、随机旋转（-15°~15°）、随机缩放（0.8~1.2倍）、高斯模糊、色域偏移。

## 构建人脸特征库（可选）

如需重新构建特征库，可运行：

```bash
python scripts/build_registries.py
```

## 依赖说明

```
torch==2.2.0 (cu121)
torchvision==0.17.0
facenet-pytorch==2.5.3
opencv-python==4.10.0.84
flask==3.0.0
flask-sqlalchemy==3.1.1
flask-login==0.6.3
flask-cors==4.0.0
pymysql==1.1.0
pandas==2.1.4
openpyxl==3.1.2
pillow==10.2.0
numpy==1.26.3
scipy==1.12.0
matplotlib==3.8.2
tqdm==4.66.1
werkzeug==3.0.1
```

## 目录说明

- `data/` — 原始数据集（各班级照片）
- `dataset/` — 数据增强后的数据集
- `registries/` — 人脸特征库
- `attendance_photos/` — 每次考勤拍摄的现场照片
- `visualizations/` — 可视化输出
- `uploads/` — 上传文件临时存储
