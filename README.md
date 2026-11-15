<div align="center">
  <img src="assets/readme-cover.svg" alt="智能人脸考勤系统封面" width="100%" />

  <br />

  基于 **MTCNN + FaceNet** 的课堂考勤 Web 系统：从人脸注册、活体校验到考勤统计与报表导出，提供完整的教学实践流程。

  <br />

  [![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.2-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
  [![Flask](https://img.shields.io/badge/Flask-3.0-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
  [![OpenCV](https://img.shields.io/badge/OpenCV-4.10-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
  [![MySQL](https://img.shields.io/badge/MySQL-8.x-4479A1?logo=mysql&logoColor=white)](https://www.mysql.com/)

  [功能亮点](#-功能亮点) · [快速开始](#-快速开始) · [算法流程](#-算法流程) · [项目结构](#-项目结构)
</div>

> [!IMPORTANT]
> 本项目用于《数字图像处理与机器视觉》课程设计与教学演示。采集、存储和处理生物特征信息前，请取得参与者的明确授权，并遵守所在地隐私与数据安全规定。

## ✨ 功能亮点

| 模块 | 能力 |
| --- | --- |
| 👤 学生管理 | 学生信息增删改查、按班级筛选、摄像头采集与人脸注册 |
| 📚 课程管理 | 创建课程、关联班级、配置上课地点与签到时间 |
| 🎥 实时考勤 | 摄像头画面检测、身份比对、重复签到拦截、考勤会话管理 |
| 🛡️ 活体检测 | 基于 EAR/MAR 的眨眼或张嘴动作校验，降低静态照片攻击风险 |
| 📊 考勤报表 | 按课程、日期和学生查询，支持正常、迟到、缺勤、请假等状态 |
| 📤 数据导出 | 导出 CSV / Excel，便于归档、打印与后续分析 |
| 🎓 双角色入口 | 教师端完成管理与统计，学生端查询个人历史考勤 |

## 🧠 算法流程

```mermaid
flowchart LR
    A[摄像头采集] --> B[MTCNN<br/>人脸检测与对齐]
    B --> C[FaceNet<br/>512 维特征向量]
    C --> D[余弦相似度<br/>身份匹配]
    B --> E[关键点检测]
    E --> F[EAR / MAR<br/>活体动作校验]
    D --> G{身份与活体<br/>是否通过}
    F --> G
    G -->|是| H[写入考勤记录]
    G -->|否| I[继续检测]
    H --> J[统计与报表导出]
```

- **检测与对齐**：MTCNN 定位人脸及关键点，将输入统一为 `160 × 160`。
- **特征表征**：InceptionResnetV1 将人脸编码为 512 维嵌入向量。
- **身份判断**：计算待测向量与班级注册库之间的余弦相似度，并使用班级阈值判断身份。
- **活体校验**：通过眼睛纵横比（EAR）与嘴部纵横比（MAR）检测动作；当前实现满足眨眼或张嘴任一条件即可通过。
- **考勤落库**：系统结合课程时间生成正常、迟到或缺勤状态，并阻止同一会话重复签到。

## 📈 实验可视化

README 仅展示匿名统计和算法曲线，不展示任何真人照片。

<table>
  <tr>
    <td align="center"><img src="visualizations/04_dataset_distribution.png" alt="数据集划分统计" /></td>
    <td align="center"><img src="visualizations/07_threshold_tuning.png" alt="识别阈值调优曲线" /></td>
  </tr>
  <tr>
    <td align="center"><sub>训练集 / 验证集 / 测试集分布</sub></td>
    <td align="center"><sub>召回率、误识率与 ROC 曲线</sub></td>
  </tr>
</table>

> 图表来自项目的实验输出。阈值应结合实际注册库重新标定，不建议直接将示例值用于生产环境。

## 🚀 快速开始

### 1. 获取代码

```bash
git clone https://github.com/Qinghe9/face_attendance.git
cd face_attendance
```

### 2. 创建环境

推荐使用 Conda 创建隔离环境：

```bash
conda env create -f conda_env.yml
conda activate face_attendance
```

也可以使用 Python 3.10 虚拟环境与 pip：

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

> 默认依赖文件使用 CUDA 12.1 的 PyTorch 下载源。没有兼容 NVIDIA GPU 时，请根据 [PyTorch 官方安装向导](https://pytorch.org/get-started/locally/) 换用适合本机的安装命令。

### 3. 准备模型文件

将以下文件放到项目根目录：

```text
20180402-114759-vggface2.pt
shape_predictor_68_face_landmarks.dat   # 可选；启用 dlib 68 点关键点检测
```

FaceNet 权重可从 [facenet-pytorch](https://github.com/timesler/facenet-pytorch) 项目获取。若未安装 dlib 或未提供 68 点模型，程序会回退到 MTCNN 关键点估计。

### 4. 配置 MySQL

先创建数据库：

```sql
CREATE DATABASE face_attendance
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;
```

再修改 `config.py` 中的数据库连接信息：

```python
DB_HOST = "localhost"
DB_PORT = 3306
DB_USER = "root"
DB_PASSWORD = "你的密码"
DB_NAME = "face_attendance"
```

> 请勿将真实数据库密码或生产环境 `SECRET_KEY` 提交到公开仓库。部署时建议改为从环境变量读取。

### 5. 初始化并启动

```bash
python models/init_db.py
python app.py
```

浏览器访问：<http://127.0.0.1:5000>

初始化脚本会创建一个演示教师账号：

| 角色 | 用户名 | 初始密码 |
| --- | --- | --- |
| 教师 | `Qinghe` | `123456` |

学生账号在录入学生信息后使用学号登录。公开部署前请立即修改演示密码。

## 🧪 数据处理与识别实验

### 数据增强

```bash
python scripts/preprocess_data.py
```

脚本包含亮度与对比度调整、水平翻转、随机旋转、缩放、高斯模糊和色彩偏移，并按训练集、验证集、测试集组织输出。

### 注册班级人脸

```bash
python scripts/register_class_faces.py
```

### 调优识别阈值

```bash
python scripts/generate_threshold.py
```

### 测试与可视化

```bash
python scripts/test_recognition.py
python scripts/test_all_recognition.py
python scripts/visualize.py
```

> 原始照片、增强数据、特征库和考勤抓拍都可能包含敏感生物特征信息。公开仓库建议仅保留脱敏的统计图，真实数据应存放在受控位置并加入 `.gitignore`。

## 🧩 技术栈

| 层级 | 技术 |
| --- | --- |
| 人脸检测与对齐 | MTCNN / `facenet-pytorch` |
| 特征提取 | FaceNet · InceptionResnetV1 · 512 维嵌入 |
| 活体检测 | OpenCV · dlib（可选）· EAR / MAR |
| 深度学习 | PyTorch 2.2 · torchvision 0.17 |
| Web 应用 | Flask 3.0 · Flask-Login · Flask-CORS |
| 数据层 | Flask-SQLAlchemy · MySQL · PyMySQL |
| 数据分析 | pandas · NumPy · SciPy · Matplotlib |
| 前端 | Bootstrap 5 · JavaScript · MediaDevices API |

## 🗂️ 项目结构

```text
face_attendance/
├── app.py                       # Flask 应用与 API 路由
├── config.py                    # 数据库、模型、阈值和时间配置
├── conda_env.yml                # Conda 环境定义
├── requirements.txt             # pip 依赖
├── models/
│   ├── database.py              # 教师、学生、课程与考勤模型
│   └── init_db.py               # 数据库初始化脚本
├── utils/
│   ├── face_recognition.py      # 检测、对齐、特征提取与匹配
│   ├── liveness_detect.py       # EAR / MAR 活体检测
│   └── attendance.py            # 状态判断、统计与导出
├── scripts/                     # 预处理、注册、测试、调参与可视化
├── templates/                   # 教师端、学生端和摄像头页面
├── data/                        # 原始数据（敏感，不建议公开）
├── dataset/                     # 增强与划分后的数据（敏感）
├── registries/                  # 班级人脸特征库（敏感）
├── attendance_photos/           # 考勤抓拍（敏感）
├── visualizations/              # 匿名实验图表
└── assets/                      # README 等文档资源
```

## 🗓️ 考勤规则

| 状态 | 判断条件 |
| --- | --- |
| 正常 | 签到时间不晚于课程开始时间 |
| 迟到 | 晚于开始时间，但不晚于迟到截止时间 |
| 缺勤 | 超过迟到截止时间，或本次课未签到 |
| 请假 | 由教师在考勤报表中人工调整 |

课程开始时间和迟到截止时间可在课程信息中配置；系统默认值位于 `config.py`。

## ⚠️ 已知边界

- 当前活体检测属于轻量级动作校验，适合课程演示，不能替代专业防伪方案。
- 识别效果受光照、姿态、遮挡、摄像头质量和注册样本覆盖度影响。
- 示例配置包含便于本地演示的默认账号与密钥，部署前必须替换。
- 本项目未附带生产级权限审计、传输加密、密钥管理和数据生命周期管理。

## 🤝 参与贡献

欢迎提交 Issue 或 Pull Request。建议在提交前：

1. 不上传真人照片、原始人脸数据、特征向量或真实考勤记录；
2. 对新增脚本给出运行命令、输入输出与依赖说明；
3. 确保新功能不会破坏教师端、学生端和摄像头考勤主流程。

## 🙏 致谢

- [facenet-pytorch](https://github.com/timesler/facenet-pytorch)：MTCNN 与 InceptionResnetV1 的 PyTorch 实现和预训练权重。
- [FaceNet](https://arxiv.org/abs/1503.03832)：统一的人脸识别与聚类嵌入方法。
- [MTCNN](https://doi.org/10.1109/LSP.2016.2603342)：多任务级联卷积网络的人脸检测与对齐方法。

---

<div align="center">
  如果这个课程项目对你有帮助，欢迎点亮 ⭐
</div>
