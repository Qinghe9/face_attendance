#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Flask应用入口
人脸识别考勤系统
"""

import os
import json
import cv2
import numpy as np
import base64
from datetime import datetime, date
from io import BytesIO
from functools import wraps

from flask import Flask, render_template, request, jsonify, redirect, url_for, session, send_file, send_from_directory
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from flask_cors import CORS
from PIL import Image
import torch

# 导入配置
from config import (
    SECRET_KEY, SQLALCHEMY_DATABASE_URI, ATTENDANCE_PHOTOS_DIR,
    CLASS_START_TIME, CLASS_LATE_TIME, REGISTRY_DIR, get_class_registry_dir
)

# 导入数据库模型
from models.database import (
    db, Teacher, Student, Course, Attendance, AttendanceSession,
    init_db, create_test_data
)

import pickle
from io import BytesIO

# 导入工具模块
from utils.face_recognition import (
    FaceRecognizer, load_registry, get_recognizer,
    build_student_no, parse_registry_key, get_registry_path, get_threshold_path
)
from utils.liveness_detect import LivenessChecker
from utils.attendance import AttendanceManager, AttendanceRecord, get_attendance_status

# 创建Flask应用
app = Flask(__name__)
app.config['SECRET_KEY'] = SECRET_KEY
app.config['SQLALCHEMY_DATABASE_URI'] = SQLALCHEMY_DATABASE_URI
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ATTENDANCE_PHOTOS'] = ATTENDANCE_PHOTOS_DIR

# 确保目录存在
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['ATTENDANCE_PHOTOS'], exist_ok=True)

# 初始化扩展
CORS(app)
db.init_app(app)

# 初始化Flask-Login
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

# 全局变量
global_recognizer = None
global_liveness_checker = None
global_mtcnn = None  # 用于检测多个人脸
global_attendance_managers = {}  # {course_id: AttendanceManager}
global_liveness_managers = {}  # {course_id: LivenessChecker}  每个课程独立的活体检测状态


def init_attendance_manager(course_id, course):
    """初始化或恢复当天的考勤管理器"""
    manager = AttendanceManager(
        course_start_time=course.start_time,
        course_late_time=course.late_time
    )
    today = date.today()
    existing_records = Attendance.query.filter(
        Attendance.course_id == course_id,
        db.func.date(Attendance.sign_time) == today
    ).all()
    for record in existing_records:
        student = Student.query.get(record.student_id)
        if student:
            att_record = AttendanceRecord(
                student_no=student.student_no,
                student_name=student.name,
                course_id=course_id,
                course_name=course.name,
                sign_time=record.sign_time,
                status=record.status,
                photo_path=record.photo_path or ''
            )
            manager.current_records[student.student_no] = att_record
            manager.signed_students.add(student.student_no)
    global_attendance_managers[course_id] = manager
    return manager


@login_manager.user_loader
def load_user(user_id):
    """加载用户"""
    # 从教师表加载
    teacher = Teacher.query.get(int(user_id))
    if teacher:
        return teacher
    # 从学生表加载
    student = Student.query.get(int(user_id))
    return student


# ==================== 路由：认证 ====================

@app.route('/')
def index():
    """首页"""
    if current_user.is_authenticated:
        if isinstance(current_user, Teacher):
            return redirect(url_for('teacher_dashboard'))
        else:
            return redirect(url_for('student_query'))
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    """登录"""
    if request.method == 'POST':
        username = request.form.get('username', '')
        password = request.form.get('password', '')

        # 教师登录
        teacher = Teacher.query.filter_by(username=username).first()
        if teacher and teacher.check_password(password):
            login_user(teacher)
            return redirect(url_for('teacher_dashboard'))

        # 学生登录
        student = Student.query.filter_by(username=username).first()
        if student and student.check_password(password):
            login_user(student)
            return redirect(url_for('student_query'))

        return render_template('login.html', error='用户名或密码错误')

    return render_template('login.html')


@app.route('/logout')
@login_required
def logout():
    """登出"""
    logout_user()
    return redirect(url_for('login'))


# ==================== 路由：教师端 ====================

@app.route('/teacher/dashboard')
@login_required
def teacher_dashboard():
    """教师控制台"""
    if not isinstance(current_user, Teacher):
        return redirect(url_for('login'))

    all_courses = Course.query.filter_by(teacher_id=current_user.id).all()

    # 过滤出今天有课的课程
    weekday_map = {'周一': 0, '周二': 1, '周三': 2, '周四': 3, '周五': 4, '周六': 5, '周日': 6}
    today_weekday = date.today().weekday()
    today_courses = []
    for course in all_courses:
        if course.schedule:
            # schedule格式: "周一 10:25-12:00"
            day = course.schedule.split(' ')[0]
            if weekday_map.get(day) == today_weekday:
                today_courses.append(course)

    # 学生总数
    total_count = Student.query.count()
    registered_count = Student.query.filter(
        Student.face_feature_path.isnot(None),
        Student.face_feature_path != ''
    ).count()
    print(f"[DEBUG] Student.table count={total_count}, with_face_feature={registered_count}")
    registered_students = total_count

    # 今日考勤统计
    today = date.today()
    today_attendance_count = Attendance.query.join(Course).filter(
        Course.teacher_id == current_user.id,
        db.func.date(Attendance.sign_time) == today
    ).count()

    # 每个课程的出勤率（只显示今天的课程）
    course_stats = []
    for course in today_courses:
        course_students = Student.query.filter_by(class_name=course.class_name).count()
        course_signed = Attendance.query.filter(
            Attendance.course_id == course.id,
            db.func.date(Attendance.sign_time) == today
        ).count()
        rate = round(course_signed / course_students * 100) if course_students > 0 else 0
        course_stats.append({
            'course_id': course.id,
            'course_name': course.name,
            'class_name': course.class_name,
            'total_students': course_students,
            'signed': course_signed,
            'rate': rate
        })

    return render_template('teacher/dashboard.html',
                           teacher=current_user,
                           courses=today_courses,
                           registered_students=registered_students,
                           today_attendance=today_attendance_count,
                           course_stats=course_stats)


@app.route('/teacher/students')
@login_required
def teacher_students():
    """学生管理"""
    if not isinstance(current_user, Teacher):
        return redirect(url_for('login'))

    class_name = request.args.get('class_name', '')
    if class_name:
        # 数值排序
        students = Student.query.filter_by(class_name=class_name).order_by(
            db.cast(Student.student_no, db.Integer)).all()
    else:
        # 获取教师所有课程关联的班级学生，去重后按学号排序
        students = []
        seen_class_names = set()
        courses = Course.query.filter_by(teacher_id=current_user.id).all()
        for course in courses:
            if course.class_name not in seen_class_names:
                seen_class_names.add(course.class_name)
                class_students = Student.query.filter_by(class_name=course.class_name).all()
                for s in class_students:
                    if s not in students:
                        students.append(s)
        students.sort(key=lambda s: int(s.student_no))

    # 获取所有班级
    all_classes = db.session.query(Student.class_name).distinct().all()
    all_classes = [c[0] for c in all_classes]

    return render_template('teacher/student_management.html',
                           students=students,
                           all_classes=all_classes,
                           current_class=class_name)


@app.route('/teacher/students/add', methods=['POST'])
@login_required
def teacher_students_add():
    """添加学生"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    data = request.get_json()
    student_no = data.get('student_no')
    name = data.get('name')
    class_name = data.get('class_name')
    password = data.get('password', '123456')

    # 检查学号是否已存在
    if Student.query.filter_by(student_no=student_no).first():
        return jsonify({'success': False, 'message': '学号已存在'})

    student = Student(
        username=student_no,
        student_no=student_no,
        name=name,
        class_name=class_name
    )
    student.set_password(password)
    db.session.add(student)
    db.session.commit()

    return jsonify({'success': True, 'message': '添加成功'})


@app.route('/teacher/students/delete/<int:student_id>', methods=['POST'])
@login_required
def teacher_students_delete(student_id):
    """删除学生"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    student = db.session.get(Student, student_id)
    if student:
        # 先删除关联的考勤记录
        Attendance.query.filter_by(student_id=student_id).delete()
        db.session.delete(student)
        db.session.commit()
        return jsonify({'success': True, 'message': '删除成功'})
    return jsonify({'success': False, 'message': '学生不存在'})


@app.route('/api/classes', methods=['GET'])
@login_required
def api_get_classes():
    """获取所有班级列表（从数据库和注册库文件夹）"""
    # 从数据库获取班级
    db_classes = db.session.query(Student.class_name).distinct().all()
    db_classes = [c[0] for c in db_classes]

    # 从注册库文件夹获取班级
    folder_classes = []
    if os.path.exists(REGISTRY_DIR):
        for item in os.listdir(REGISTRY_DIR):
            item_path = os.path.join(REGISTRY_DIR, item)
            if os.path.isdir(item_path):
                folder_classes.append(item)

    # 合并并去重
    all_classes = list(set(db_classes + folder_classes))
    all_classes.sort()

    return jsonify({'success': True, 'classes': all_classes})


@app.route('/api/classes', methods=['POST'])
@login_required
def api_create_class():
    """创建新班级（创建注册库文件夹）"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    data = request.get_json()
    class_name = data.get('class_name', '').strip()

    if not class_name:
        return jsonify({'success': False, 'message': '班级名称不能为空'})

    # 创建班级文件夹
    class_dir = get_class_registry_dir(class_name)
    os.makedirs(class_dir, exist_ok=True)

    return jsonify({'success': True, 'message': f'班级 {class_name} 创建成功', 'class_name': class_name})


@app.route('/api/register/student_with_face', methods=['POST'])
@login_required
def api_register_student_with_face():
    """创建学生 + 注册人脸"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    data = request.get_json()
    student_no = data.get('student_no', '').strip()
    name = data.get('name', '').strip()
    class_name = data.get('class_name', '').strip()
    password = data.get('password', '123456')
    image_base64 = data.get('image')

    # 验证必填字段
    if not student_no or not name or not class_name:
        return jsonify({'success': False, 'message': '学号、姓名、班级不能为空'})

    if not image_base64:
        return jsonify({'success': False, 'message': '请提供人脸图片'})

    # 检查学号是否已存在
    if Student.query.filter_by(student_no=student_no).first():
        return jsonify({'success': False, 'message': '学号已存在'})

    # 解码图片
    try:
        img_data = base64.b64decode(image_base64.split(',')[1] if ',' in image_base64 else image_base64)
        img = Image.open(BytesIO(img_data))
        img_rgb = np.array(img.convert('RGB'))
    except Exception as e:
        return jsonify({'success': False, 'message': f'图片解析失败: {str(e)}'})

    # 检测人脸并提取特征
    recognizer = get_recognizer()
    face_tensor = recognizer.detect_and_align(img_rgb)

    if face_tensor is None:
        return jsonify({'success': False, 'message': '未检测到人脸，请确保光线充足且正对摄像头'})

    feature = recognizer.extract_feature(face_tensor)
    if feature is None:
        return jsonify({'success': False, 'message': '特征提取失败'})

    # 确保班级文件夹存在
    class_dir = get_class_registry_dir(class_name)
    os.makedirs(class_dir, exist_ok=True)

    # 创建学生记录
    student = Student(
        username=student_no,
        student_no=student_no,
        name=name,
        class_name=class_name
    )
    student.set_password(password)
    db.session.add(student)
    db.session.flush()  # 获取 student.id

    # 保存人脸特征
    import pickle
    feature_path = os.path.join(class_dir, f'face_{student_no}.pkl')
    with open(feature_path, 'wb') as f:
        pickle.dump(feature, f)

    student.face_feature_path = feature_path
    student.is_registered = True
    db.session.commit()

    # 同时更新该班级的 registry.pkl
    from utils.face_recognition import load_registry, save_registry
    registry_path = os.path.join(class_dir, 'registry.pkl')
    registry = load_registry(registry_path) if os.path.exists(registry_path) else {}
    registry[f"{student_no}_{name}"] = feature
    with open(registry_path, 'wb') as f:
        pickle.dump(registry, f)

    return jsonify({
        'success': True,
        'message': f'{name} 添加并注册成功！',
        'student': {
            'id': student.id,
            'student_no': student_no,
            'name': name,
            'class_name': class_name
        }
    })


@app.route('/teacher/students/update/<int:student_id>', methods=['POST'])
@login_required
def teacher_students_update(student_id):
    """更新学生信息"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    student = Student.query.get(student_id)
    if not student:
        return jsonify({'success': False, 'message': '学生不存在'})

    data = request.get_json()
    student.name = data.get('name', student.name)
    student.class_name = data.get('class_name', student.class_name)
    if data.get('password'):
        student.set_password(data['password'])

    db.session.commit()
    return jsonify({'success': True, 'message': '更新成功'})


@app.route('/teacher/courses')
@login_required
def teacher_courses():
    """课程管理"""
    if not isinstance(current_user, Teacher):
        return redirect(url_for('login'))

    courses = Course.query.filter_by(teacher_id=current_user.id).all()
    return render_template('teacher/course_management.html', courses=courses)


@app.route('/teacher/courses/add', methods=['POST'])
@login_required
def teacher_courses_add():
    """添加课程"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    data = request.get_json()
    course = Course(
        name=data.get('name'),
        teacher_id=current_user.id,
        class_name=data.get('class_name'),
        schedule=data.get('schedule'),
        location=data.get('location'),
        start_time=data.get('start_time', CLASS_START_TIME),
        late_time=data.get('late_time', CLASS_LATE_TIME)
    )
    db.session.add(course)
    db.session.commit()

    return jsonify({'success': True, 'message': '添加成功', 'course_id': course.id})


@app.route('/teacher/courses/delete/<int:course_id>', methods=['POST'])
@login_required
def teacher_courses_delete(course_id):
    """删除课程"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    course = Course.query.get(course_id)
    if course and course.teacher_id == current_user.id:
        # 删除关联的考勤记录
        Attendance.query.filter_by(course_id=course_id).delete()
        AttendanceSession.query.filter_by(course_id=course_id).delete()
        db.session.delete(course)
        db.session.commit()
        return jsonify({'success': True, 'message': '删除成功'})
    return jsonify({'success': False, 'message': '权限不足或课程不存在'})


@app.route('/teacher/courses/<int:course_id>/students')
@login_required
def teacher_course_students(course_id):
    """获取课程学生名单"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    course = Course.query.get(course_id)
    if not course or course.teacher_id != current_user.id:
        return jsonify({'success': False, 'message': '权限不足'})

    # 获取班级所有学生
    all_students = Student.query.filter_by(class_name=course.class_name).all()
    enrolled_ids = [s.id for s in all_students]

    return jsonify({
        'success': True,
        'enrolled_students': enrolled_ids,
        'all_students': [{'id': s.id, 'student_no': s.student_no, 'name': s.name} for s in all_students]
    })


@app.route('/teacher/courses/<int:course_id>/enroll', methods=['POST'])
@login_required
def teacher_enroll_student(course_id):
    """添加学生到课程"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    course = Course.query.get(course_id)
    if not course or course.teacher_id != current_user.id:
        return jsonify({'success': False, 'message': '权限不足'})

    # 学生按班级自动属于课程，无需操作
    return jsonify({'success': True, 'message': '学生已在班级中，无需单独添加'})


@app.route('/teacher/attendance')
@login_required
def teacher_attendance():
    """考勤报表"""
    if not isinstance(current_user, Teacher):
        return redirect(url_for('login'))

    course_id = request.args.get('course_id')
    course_id = int(course_id) if course_id else None
    attendance_date = request.args.get('date', '')  # 单日期筛选
    start_date = request.args.get('start_date', '')  # 学期开始日期
    end_date = request.args.get('end_date', '')      # 学期结束日期
    semester_type = request.args.get('semester', '')  # 学期类型：第一学期/第二学期

    query = Attendance.query.join(Course).filter(Course.teacher_id == current_user.id)

    # 选中的课程对象
    selected_course_obj = None
    if course_id:
        selected_course_obj = Course.query.get(course_id)

    # 处理课程筛选：如果选了课程，聚合同名同班的课程记录（学期视图时需要）
    if course_id and selected_course_obj:
        same_name_class_courses = Course.query.filter(
            Course.teacher_id == current_user.id,
            Course.name == selected_course_obj.name,
            Course.class_name == selected_course_obj.class_name
        ).all()
        same_course_ids = [c.id for c in same_name_class_courses]
        query = query.filter(Attendance.course_id.in_(same_course_ids))
        print(f"[DEBUG] 课程 {selected_course_obj.name}({selected_course_obj.class_name}) 聚合到 course_ids={same_course_ids}")

    # 日期筛选：优先使用日期范围（学期），否则使用单日
    has_date_range = bool(start_date and start_date.strip())
    has_single_date = bool(attendance_date and attendance_date.strip())

    if has_single_date and not has_date_range:
        date_obj = datetime.strptime(attendance_date, '%Y-%m-%d').date()
        query = query.filter(db.func.date(Attendance.sign_time) == date_obj)
    elif has_date_range:
        start_obj = datetime.strptime(start_date, '%Y-%m-%d')
        end_obj = datetime.strptime(end_date, '%Y-%m-%d')
        end_obj = end_obj.replace(hour=23, minute=59, second=59)
        query = query.filter(Attendance.sign_time >= start_obj, Attendance.sign_time <= end_obj)
    # 如果都没有日期参数，不加日期过滤（显示全部）

    records = query.order_by(Attendance.sign_time.desc()).limit(1000).all()
    print(f"[DEBUG] 最终查询到 {len(records)} 条考勤记录")

    # 去重：按 (name, class_name) 合并相同课程
    all_courses = Course.query.filter_by(teacher_id=current_user.id).all()
    seen = {}
    for c in all_courses:
        key = (c.name, c.class_name)
        if key not in seen:
            seen[key] = c
    courses = list(seen.values())

    # 计算考勤统计
    stats = {
        'total': len(records),
        'normal': len([r for r in records if r.status == '正常']),
        'late': len([r for r in records if r.status == '迟到']),
        'leave': len([r for r in records if r.status == '请假']),
        'absent': 0,
        'rate': 0.0
    }

    # 获取缺勤学生名单
    absent_students = []
    if course_id and selected_course_obj:
        class_students = Student.query.filter_by(class_name=selected_course_obj.class_name).all()
        total_students = len(class_students)
    else:
        class_students = []
        total_students = 0

    is_semester_view = has_date_range

    if course_id and is_semester_view and selected_course_obj:
        # 重新获取所有同名同班课程（统计课时时需要）
        same_name_class_courses = Course.query.filter(
            Course.teacher_id == current_user.id,
            Course.name == selected_course_obj.name,
            Course.class_name == selected_course_obj.class_name
        ).all()
        same_course_ids = [c.id for c in same_name_class_courses]
        print(f"[DEBUG] 聚合后 course_ids={same_course_ids}")

        # 学期视图：以 AttendanceSession 表的记录数作为总课时数
        session_count = AttendanceSession.query.filter(AttendanceSession.course_id.in_(same_course_ids)).count()
        print(f"[DEBUG] AttendanceSession count={session_count}")
        if session_count == 0:
            # 无 AttendanceSession 数据时，按（日期，整点小时）分组
            session_times = set()
            for r in records:
                if r.sign_time:
                    dt = r.sign_time
                    session_times.add((dt.year, dt.month, dt.day, dt.hour))
            print(f"[DEBUG] session_times groups={session_times}")
            session_count = len(session_times) if session_times else 1
        total_sessions = session_count
        print(f"[DEBUG] total_sessions={total_sessions}")

        # 学期视图的统计（累计每个学生的出勤人次）
        student_attended = {}
        for r in records:
            if r.status in ['正常', '迟到'] and r.student_id:
                student_attended[r.student_id] = student_attended.get(r.student_id, 0) + 1

        total_signed = sum(student_attended.values())
        total_required = total_students * total_sessions
        stats['rate'] = round(total_signed / total_required * 100, 1) if total_required > 0 else 0
        stats['absent'] = max(0, total_required - total_signed)

        for student in class_students:
            attended = student_attended.get(student.id, 0)
            if attended == 0:
                absent_students.append({
                    'student_no': student.student_no,
                    'name': student.name
                })
    else:
            # 单日视图：保持原有逻辑
            signed_student_ids = set()
            for r in records:
                if r.status in ['正常', '迟到'] and r.student_id:
                    signed_student_ids.add(r.student_id)
            absent_count = total_students - len(signed_student_ids)
            stats['absent'] = max(0, absent_count)
            stats['rate'] = round(len(signed_student_ids) / total_students * 100, 1) if total_students > 0 else 0
            for student in class_students:
                if student.id not in signed_student_ids:
                    absent_students.append({
                        'student_no': student.student_no,
                        'name': student.name
                    })

    return render_template('teacher/attendance_report.html',
                           records=records,
                           courses=courses,
                           current_course=course_id,
                           current_date=attendance_date,
                           start_date=start_date,
                           end_date=end_date,
                           stats=stats,
                           absent_students=absent_students)


@app.route('/api/attendance/sessions')
@login_required
def api_attendance_sessions():
    """API：获取课程在日期范围内的课时列表"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    course_id = request.args.get('course_id', type=int)
    start_date = request.args.get('start_date', '')
    end_date = request.args.get('end_date', '')

    if not course_id or not start_date or not end_date:
        return jsonify({'success': False, 'message': '缺少参数'})

    course = Course.query.get(course_id)
    if not course or course.teacher_id != current_user.id:
        return jsonify({'success': False, 'message': '课程不存在或无权限'})

    # 获取同名同班的课程IDs
    same_courses = Course.query.filter(
        Course.teacher_id == current_user.id,
        Course.name == course.name,
        Course.class_name == course.class_name
    ).all()
    course_ids = [c.id for c in same_courses]

    # 日期范围
    start_obj = datetime.strptime(start_date, '%Y-%m-%d')
    end_obj = datetime.strptime(end_date, '%Y-%m-%d').replace(hour=23, minute=59, second=59)

    # 查询考勤记录
    records = Attendance.query.filter(
        Attendance.course_id.in_(course_ids),
        Attendance.sign_time >= start_obj,
        Attendance.sign_time <= end_obj
    ).all()

    # 按(日期,整点小时)分组，每组是一个课时
    sessions = {}
    for r in records:
        if r.sign_time:
            dt = r.sign_time
            key = (dt.year, dt.month, dt.day, dt.hour)
            if key not in sessions:
                sessions[key] = {
                    'session_key': key,
                    'session_date': dt.strftime('%Y-%m-%d'),
                    'session_hour': dt.hour,
                    'session_label': dt.strftime('%Y-%m-%d %H:00'),
                    'records': [],
                    'student_ids': set()
                }
            sessions[key]['records'].append(r)
            if r.student_id:
                sessions[key]['student_ids'].add(r.student_id)

    # 获取班级所有学生
    class_students = Student.query.filter_by(class_name=course.class_name).all()
    total_students = len(class_students)

    # 排序输出
    session_list = []
    for key in sorted(sessions.keys()):
        s = sessions[key]
        signed = len(s['student_ids'])
        absent_count = total_students - signed
        rate = round(signed / total_students * 100, 1) if total_students > 0 else 0
        session_list.append({
            'session_key': f"{s['session_date']}_{s['session_hour']}",
            'session_label': s['session_label'],
            'total': len(s['records']),
            'signed': signed,
            'absent': absent_count,
            'rate': rate
        })

    return jsonify({
        'success': True,
        'sessions': session_list,
        'total_students': total_students,
        'course_name': course.name,
        'class_name': course.class_name
    })


@app.route('/api/attendance/session_detail')
@login_required
def api_attendance_session_detail():
    """API：获取某个课时的考勤详情（签到名单+缺勤名单）"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    course_id = request.args.get('course_id', type=int)
    session_key = request.args.get('session_key', '')  # 格式: YYYY-MM-DD_HH

    if not course_id or not session_key:
        return jsonify({'success': False, 'message': '缺少参数'})

    course = Course.query.get(course_id)
    if not course or course.teacher_id != current_user.id:
        return jsonify({'success': False, 'message': '课程不存在或无权限'})

    # 获取同名同班的课程IDs
    same_courses = Course.query.filter(
        Course.teacher_id == current_user.id,
        Course.name == course.name,
        Course.class_name == course.class_name
    ).all()
    course_ids = [c.id for c in same_courses]

    # 解析session_key
    try:
        date_str, hour_str = session_key.rsplit('_', 1)
        session_date = datetime.strptime(date_str, '%Y-%m-%d').date()
        session_hour = int(hour_str)
    except:
        return jsonify({'success': False, 'message': '无效的session_key'})

    # 查询该小时内的所有考勤记录
    start_dt = datetime(session_date.year, session_date.month, session_date.day, session_hour, 0, 0)
    end_dt = start_dt.replace(minute=59, second=59)

    records = Attendance.query.filter(
        Attendance.course_id.in_(course_ids),
        Attendance.sign_time >= start_dt,
        Attendance.sign_time <= end_dt
    ).all()

    # 获取班级所有学生
    class_students = Student.query.filter_by(class_name=course.class_name).all()

    signed_students = []
    for r in records:
        if r.status in ['正常', '迟到']:
            student = Student.query.get(r.student_id)
            if student:
                signed_students.append({
                    'student_no': student.student_no,
                    'name': student.name,
                    'status': r.status,
                    'sign_time': r.sign_time.strftime('%Y-%m-%d %H:%M:%S') if r.sign_time else ''
                })

    signed_ids = set(r.student_id for r in records if r.status in ['正常', '迟到'])
    absent_students = []
    for s in class_students:
        if s.id not in signed_ids:
            absent_students.append({
                'student_no': s.student_no,
                'name': s.name
            })

    return jsonify({
        'success': True,
        'session_label': f"{session_date.strftime('%Y-%m-%d')} {session_hour}:00",
        'signed': signed_students,
        'absent': absent_students,
        'total_students': len(class_students)
    })


@app.route('/teacher/attendance/export')
@login_required
def teacher_attendance_export():
    """导出考勤报表（CSV格式）"""
    if not isinstance(current_user, Teacher):
        return redirect(url_for('login'))

    course_id = request.args.get('course_id')
    try:
        course_id = int(course_id) if course_id and course_id.strip() else None
    except (ValueError, TypeError):
        course_id = None
    attendance_date = request.args.get('date', '')
    start_date = request.args.get('start_date', '')
    end_date = request.args.get('end_date', '')

    query = Attendance.query.join(Course).filter(Course.teacher_id == current_user.id)
    course_obj = None

    if course_id:
        course_obj = Course.query.get(course_id)
        if course_obj:
            # 聚合同名同班课程
            same_courses = Course.query.filter(
                Course.teacher_id == current_user.id,
                Course.name == course_obj.name,
                Course.class_name == course_obj.class_name
            ).all()
            course_ids = [c.id for c in same_courses]
            query = query.filter(Attendance.course_id.in_(course_ids))

    # 日期筛选
    has_date_range = bool(start_date and start_date.strip())
    has_single_date = bool(attendance_date and attendance_date.strip())

    if has_single_date and not has_date_range:
        date_obj = datetime.strptime(attendance_date, '%Y-%m-%d').date()
        query = query.filter(db.func.date(Attendance.sign_time) == date_obj)
    elif has_date_range:
        start_obj = datetime.strptime(start_date, '%Y-%m-%d')
        end_obj = datetime.strptime(end_date, '%Y-%m-%d').replace(hour=23, minute=59, second=59)
        query = query.filter(Attendance.sign_time >= start_obj, Attendance.sign_time <= end_obj)

    records = query.all()

    # 使用 AttendanceRecord 构建记录（单日模式）
    from utils.attendance import AttendanceManager, AttendanceRecord
    manager = AttendanceManager()

    for record in records:
        student = Student.query.get(record.student_id)
        course = Course.query.get(record.course_id)
        if student and course:
            att_record = AttendanceRecord(
                student_no=student.student_no,
                student_name=student.name,
                course_id=course.id,
                course_name=course.name,
                sign_time=record.sign_time,
                status=record.status,
                photo_path=record.photo_path or ''
            )
            manager.current_records[student.student_no] = att_record

    # 计算出勤率
    attendance_rate = None
    if course_id and course_obj:
        total_students = Student.query.filter_by(class_name=course_obj.class_name).count()
        signed_count = len([r for r in records if r.status in ['正常', '迟到']])
        if total_students > 0:
            attendance_rate = round(signed_count / total_students * 100, 1)

    # 学期视图：按课时分组导出
    sessions_data = None
    if has_date_range and course_id and course_obj:
        same_courses = Course.query.filter(
            Course.teacher_id == current_user.id,
            Course.name == course_obj.name,
            Course.class_name == course_obj.class_name
        ).all()
        course_ids = [c.id for c in same_courses]

        start_obj = datetime.strptime(start_date, '%Y-%m-%d')
        end_obj = datetime.strptime(end_date, '%Y-%m-%d').replace(hour=23, minute=59, second=59)
        records_in_range = Attendance.query.filter(
            Attendance.course_id.in_(course_ids),
            Attendance.sign_time >= start_obj,
            Attendance.sign_time <= end_obj
        ).all()

        # 按(日期,整点小时)分组
        sessions = {}
        for r in records_in_range:
            if r.sign_time:
                dt = r.sign_time
                key = (dt.year, dt.month, dt.day, dt.hour)
                if key not in sessions:
                    sessions[key] = {'session_label': dt.strftime('%Y-%m-%d %H:00'), 'records': [], 'student_ids': set()}
                sessions[key]['records'].append(r)
                if r.student_id:
                    sessions[key]['student_ids'].add(r.student_id)

        class_students = Student.query.filter_by(class_name=course_obj.class_name).all()

        sessions_data = []
        for key in sorted(sessions.keys()):
            s = sessions[key]
            signed_ids = set()
            signed_list = []
            for r in s['records']:
                if r.status in ['正常', '迟到']:
                    student = Student.query.get(r.student_id)
                    if student:
                        signed_ids.add(r.student_id)
                        signed_list.append({
                            'student_no': student.student_no,
                            'name': student.name,
                            'status': r.status,
                            'sign_time': r.sign_time.strftime('%Y-%m-%d %H:%M:%S') if r.sign_time else ''
                        })
            absent_list = []
            for stu in class_students:
                if stu.id not in signed_ids:
                    absent_list.append({'student_no': stu.student_no, 'name': stu.name})
            sessions_data.append({
                'session_label': s['session_label'],
                'course_name': course_obj.name,
                'signed': signed_list,
                'absent': absent_list
            })

    filename = f'attendance_{course_id}_{attendance_date or start_date}.csv'
    filepath = manager.export_to_csv(filename, attendance_rate=attendance_rate, sessions_data=sessions_data)

    return send_file(filepath, as_attachment=True, download_name=filename)


@app.route('/api/attendance/update/<int:attendance_id>', methods=['POST'])
@login_required
def api_attendance_update(attendance_id):
    """API：修改考勤记录（补签、请假审批等）"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    attendance = Attendance.query.get(attendance_id)
    if not attendance:
        return jsonify({'success': False, 'message': '考勤记录不存在'})

    # 验证教师权限
    course = Course.query.get(attendance.course_id)
    if not course or course.teacher_id != current_user.id:
        return jsonify({'success': False, 'message': '无权修改此记录'})

    data = request.get_json()
    new_status = data.get('status')
    new_sign_time = data.get('sign_time')

    if new_status:
        attendance.status = new_status

    if new_sign_time:
        from datetime import datetime
        try:
            attendance.sign_time = datetime.strptime(new_sign_time, '%Y-%m-%d %H:%M:%S')
        except:
            try:
                attendance.sign_time = datetime.strptime(new_sign_time, '%Y-%m-%d')
            except:
                pass

    db.session.commit()
    return jsonify({'success': True, 'message': '修改成功'})


@app.route('/api/attendance/add', methods=['POST'])
@login_required
def api_attendance_add():
    """API：添加考勤记录（补签）"""
    if not isinstance(current_user, Teacher):
        return jsonify({'success': False, 'message': '权限不足'})

    data = request.get_json()
    student_no = data.get('student_no')
    course_id = data.get('course_id')
    status = data.get('status', '正常')
    sign_time_str = data.get('sign_time')

    if not student_no or not course_id:
        return jsonify({'success': False, 'message': '参数不完整'})

    # 查找学生
    student = Student.query.filter_by(student_no=student_no).first()
    if not student:
        return jsonify({'success': False, 'message': '学生不存在'})

    # 验证课程权限
    course = Course.query.get(course_id)
    if not course or course.teacher_id != current_user.id:
        return jsonify({'success': False, 'message': '无权操作此课程'})

    # 解析签到时间
    sign_time = datetime.now()
    if sign_time_str:
        try:
            sign_time = datetime.strptime(sign_time_str, '%Y-%m-%d %H:%M:%S')
        except:
            try:
                sign_time = datetime.strptime(sign_time_str, '%Y-%m-%d')
            except:
                pass

    # 检查是否已有记录
    existing = Attendance.query.filter(
        Attendance.student_id == student.id,
        Attendance.course_id == course_id,
        db.func.date(Attendance.sign_time) == sign_time.date()
    ).first()

    if existing:
        return jsonify({'success': False, 'message': '该学生今日已有考勤记录'})

    # 创建考勤记录
    attendance = Attendance(
        student_id=student.id,
        course_id=course_id,
        sign_time=sign_time,
        status=status
    )
    db.session.add(attendance)
    db.session.commit()

    return jsonify({'success': True, 'message': '补签成功'})


# ==================== 路由：学生端 ====================

@app.route('/student/query')
@login_required
def student_query():
    """学生考勤查询"""
    if not isinstance(current_user, Student):
        return redirect(url_for('login'))

    # 获取该学生的考勤记录
    records = Attendance.query.filter_by(student_id=current_user.id).order_by(Attendance.sign_time.desc()).limit(50).all()

    # 计算统计
    total = len(records)
    normal = sum(1 for r in records if r.status == '正常')
    late = sum(1 for r in records if r.status == '迟到')
    absent = sum(1 for r in records if r.status == '缺勤')

    return render_template('student/attendance_query.html',
                           records=records,
                           total=total,
                           normal=normal,
                           late=late,
                           absent=absent)


# ==================== 路由：人脸注册 ====================

@app.route('/camera/register/<class_name>')
@login_required
def camera_register(class_name):
    """人脸注册页面"""
    if not isinstance(current_user, Teacher):
        return redirect(url_for('login'))
    return render_template('camera_register.html', class_name=class_name)


@app.route('/api/register/face', methods=['POST'])
@login_required
def api_register_face():
    """API：注册人脸"""
    data = request.get_json()
    student_id = data.get('student_id')
    image_base64 = data.get('image')

    if not student_id or not image_base64:
        return jsonify({'success': False, 'message': '参数不完整'})

    # 解码图片
    try:
        img_data = base64.b64decode(image_base64.split(',')[1] if ',' in image_base64 else image_base64)
        img = Image.open(BytesIO(img_data))
        img_rgb = np.array(img.convert('RGB'))
    except Exception as e:
        return jsonify({'success': False, 'message': f'图片解析失败: {str(e)}'})

    # 检测人脸并提取特征
    recognizer = get_recognizer()
    face_tensor = recognizer.detect_and_align(img_rgb)

    if face_tensor is None:
        return jsonify({'success': False, 'message': '未检测到人脸'})

    feature = recognizer.extract_feature(face_tensor)
    if feature is None:
        return jsonify({'success': False, 'message': '特征提取失败'})

    # 保存特征
    student = Student.query.get(student_id)
    if not student:
        return jsonify({'success': False, 'message': '学生不存在'})

    # 保存到文件（按班级文件夹存放）
    import pickle
    class_dir = get_class_registry_dir(student.class_name)
    os.makedirs(class_dir, exist_ok=True)
    feature_path = os.path.join(class_dir, f'face_{student.student_no}.pkl')
    with open(feature_path, 'wb') as f:
        pickle.dump(feature, f)

    student.face_feature_path = feature_path
    student.is_registered = True
    db.session.commit()

    return jsonify({'success': True, 'message': '人脸注册成功'})


# ==================== 路由：实时考勤 ====================

@app.route('/camera/attendance/<int:course_id>')
@login_required
def camera_attendance(course_id):
    """实时考勤页面"""
    if not isinstance(current_user, Teacher):
        return redirect(url_for('login'))

    course = Course.query.get(course_id)
    if not course or course.teacher_id != current_user.id:
        return redirect(url_for('teacher_courses'))

    # 初始化考勤管理器
    if course_id not in global_attendance_managers:
        manager = AttendanceManager(
            course_start_time=course.start_time,
            course_late_time=course.late_time
        )
        # 从数据库加载当天的考勤记录，避免刷新页面后签到名单消失
        today = date.today()
        existing_records = Attendance.query.filter(
            Attendance.course_id == course_id,
            db.func.date(Attendance.sign_time) == today
        ).all()
        for record in existing_records:
            student = Student.query.get(record.student_id)
            if student:
                att_record = AttendanceRecord(
                    student_no=student.student_no,
                    student_name=student.name,
                    course_id=course_id,
                    course_name=course.name,
                    sign_time=record.sign_time,
                    status=record.status,
                    photo_path=record.photo_path or ''
                )
                manager.current_records[student.student_no] = att_record
                manager.signed_students.add(student.student_no)
        global_attendance_managers[course_id] = manager

    return render_template('camera_attendance.html', course=course)


@app.route('/api/attendance/start', methods=['POST'])
@login_required
def api_attendance_start():
    """API：开始考勤"""
    data = request.get_json()
    course_id = data.get('course_id')

    if not course_id:
        return jsonify({'success': False, 'message': '课程ID不能为空'})

    course = Course.query.get(course_id)
    if not course:
        return jsonify({'success': False, 'message': '课程不存在'})

    # 如果该课程还没有考勤管理器，才初始化并从数据库加载已有点名记录
    if course_id not in global_attendance_managers:
        init_attendance_manager(course_id, course)

    # 重置活体检测状态
    if course_id in global_liveness_managers:
        global_liveness_managers[course_id].reset()

    # 创建考勤会话记录
    session = AttendanceSession(
        course_id=course_id,
        session_date=date.today(),
        start_time=datetime.now(),
        is_active=True,
        total_students=Student.query.filter_by(class_name=course.class_name).count()
    )
    db.session.add(session)
    db.session.commit()

    return jsonify({'success': True, 'message': '考勤已开始', 'session_id': session.id})


@app.route('/api/attendance/end', methods=['POST'])
@login_required
def api_attendance_end():
    """API：结束考勤"""
    data = request.get_json()
    course_id = data.get('course_id')

    if not course_id:
        return jsonify({'success': False, 'message': '课程ID不能为空'})

    course = Course.query.get(course_id)
    if not course:
        return jsonify({'success': False, 'message': '课程不存在'})

    # 查找该课程当前有效的考勤会话
    session = AttendanceSession.query.filter_by(
        course_id=course_id,
        is_active=True
    ).order_by(AttendanceSession.start_time.desc()).first()

    if session:
        session.is_active = False
        session.end_time = datetime.now()
        # 更新实到人数
        manager = global_attendance_managers.get(course_id)
        if manager:
            session.signed_students = len(manager.signed_students)
        db.session.commit()
        return jsonify({'success': True, 'message': '考勤已结束'})
    else:
        return jsonify({'success': False, 'message': '没有正在进行的考勤'})


@app.route('/api/attendance/recognize', methods=['POST'])
@login_required
def api_attendance_recognize():
    """API：人脸识别考勤"""
    data = request.get_json()
    course_id = data.get('course_id')
    image_base64 = data.get('image')
    images_base64 = data.get('images', [])  # 多帧图片用于活体检测

    if not course_id or not image_base64:
        return jsonify({'success': False, 'message': '参数不完整'})

    # 活体检测
    liveness_passed = False
    if images_base64:
        # 初始化或获取该课程的活体检测器
        if course_id not in global_liveness_managers:
            global_liveness_managers[course_id] = LivenessChecker(required_blinks=1, required_mouth_opens=1)

        liveness_checker = global_liveness_managers[course_id]

        # 处理多帧图片（不重置，累积状态）
        for img_b64 in images_base64[:5]:  # 最多处理5帧
            try:
                img_data = base64.b64decode(img_b64.split(',')[1] if ',' in img_b64 else img_b64)
                img = Image.open(BytesIO(img_data))
                img_rgb = np.array(img.convert('RGB'))
                liveness_checker.process_frame(img_rgb)
            except Exception as e:
                print(f"[DEBUG] 活体检测帧处理失败: {e}")
                continue

        # 检查活体状态（累积检测结果）
        status = liveness_checker.liveness_detector.get_status()
        is_live = status['is_live']
        print(f"[DEBUG] 活体检测状态: blink={status['blink_count']}, mouth={status['mouth_open_count']}, is_live={is_live}")

        # 如果活体检测通过（眨眼或张嘴任一满足），清除状态
        if is_live:
            liveness_passed = True
            # 重置活体检测器，允许下一位学生重新检测
            liveness_checker.reset()
        else:
            # 活体未通过，阻止签到
            return jsonify({
                'success': False,
                'message': '活体检测未通过，请眨眼或张嘴后重试',
                'recognized': False,
                'liveness_passed': False,
                'blink_count': status['blink_count'],
                'mouth_open_count': status['mouth_open_count']
            })

    # 解码图片
    try:
        img_data = base64.b64decode(image_base64.split(',')[1] if ',' in image_base64 else image_base64)
        img = Image.open(BytesIO(img_data))
        img_rgb = np.array(img.convert('RGB'))
        frame_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    except Exception as e:
        return jsonify({'success': False, 'message': f'图片解析失败: {str(e)}'})

    course = Course.query.get(course_id)
    if not course:
        return jsonify({'success': False, 'message': '课程不存在'})

    # 遍历该班级文件夹，加载所有 face_xxx.pkl 文件构建注册库
    class_dir = get_class_registry_dir(course.class_name)
    if not os.path.exists(class_dir):
        return jsonify({'success': False, 'message': f'该班级({course.class_name})未注册人脸库'})

    registry = {}
    face_files = [f for f in os.listdir(class_dir) if f.startswith('face_') and f.endswith('.pkl')]
    for face_file in face_files:
        try:
            face_path = os.path.join(class_dir, face_file)
            with open(face_path, 'rb') as f:
                feature = pickle.load(f)
            key = face_file.replace('face_', '').replace('.pkl', '')
            registry[f"{key}"] = feature
        except Exception as e:
            print(f"[DEBUG] 加载特征文件失败 {face_file}: {e}")
            continue

    print(f"[DEBUG] 加载特征库: {class_dir}, 人数: {len(registry)}")

    if not registry:
        return jsonify({'success': False, 'message': '该班级人脸库为空'})

    # 读取阈值
    threshold_path = get_threshold_path(course.class_name)
    threshold = 0.8
    if os.path.exists(threshold_path):
        with open(threshold_path, 'r') as f:
            threshold = float(f.read().strip())

    # 人脸检测（使用MTCNN获取人脸框）
    global global_mtcnn
    if global_mtcnn is None:
        from facenet_pytorch import MTCNN
        global_mtcnn = MTCNN(image_size=160, margin=0, keep_all=True, device='cpu')
    boxes, probs, landmarks = global_mtcnn.detect(img_rgb, landmarks=True)
    print(f"[DEBUG] 图片尺寸: {img_rgb.shape}, 检测到人脸数: {0 if boxes is None else len(boxes)}")

    if boxes is None or len(boxes) == 0:
        return jsonify({'success': False, 'message': '未检测到人脸', 'recognized': False, 'faces': []})

    recognizer = get_recognizer()

    # 处理每个人脸
    results = []
    for i, (box, landmark) in enumerate(zip(boxes, landmarks)):
        x1, y1, x2, y2 = map(int, box)
        print(f"[DEBUG] 第{i+1}个人脸框: ({x1},{y1})-({x2},{y2})")

        # 裁剪人脸区域
        face_img = img_rgb[max(0, y1):y2, max(0, x1):x2]
        face_frame = frame_bgr[max(0, y1-20):y2+20, max(0, x1-20):x2+20]

        # 提取特征
        face_pil = Image.fromarray(face_img)
        face_tensor = recognizer.detect_and_align(np.array(face_pil.convert('RGB')))
        if face_tensor is None:
            print(f"[DEBUG] 第{i+1}个人脸对齐失败")
            continue

        feature = recognizer.extract_feature(face_tensor)
        if feature is None:
            print(f"[DEBUG] 第{i+1}个人脸特征提取失败")
            continue

        # 计算与注册库的距离
        keys = list(registry.keys())
        embeddings = np.array(list(registry.values()))
        dists = np.linalg.norm(embeddings - feature, axis=1)
        min_idx = np.argmin(dists)
        min_dist = dists[min_idx]

        face_info = {
            'box': [int(x1), int(y1), int(x2), int(y2)],
            'recognized': False,
            'name': 'unknown',
            'student_no': '',
            'distance': float(min_dist)
        }

        if min_dist <= threshold:
            matched_name = keys[min_idx]
            student_no, student_name = parse_registry_key(matched_name, course.class_name)
            if not student_name:
                student_name = student_no

            # 查找学生
            student = Student.query.filter_by(student_no=student_no, class_name=course.class_name).first()
            if not student and student_no and student_no.isdigit() and not student_no.startswith('230'):
                alt_student_no = build_student_no(course.class_name, student_no)
                student = Student.query.filter_by(student_no=alt_student_no, class_name=course.class_name).first()
                if student:
                    student_no = alt_student_no

            if not student:
                student = Student.query.filter_by(name=student_name, class_name=course.class_name).first()
                if student:
                    student_no = student.student_no

            if student:
                face_info['recognized'] = True
                face_info['name'] = student.name  # 始终使用数据库中的真实姓名
                face_info['student_no'] = student_no

                # 检查是否已签到
                manager = global_attendance_managers.get(course_id)
                if manager is None:
                    manager = init_attendance_manager(course_id, course)

                if student_no not in manager.signed_students:
                    sign_time = datetime.now()
                    success, msg = manager.sign(
                        student_no=student_no,
                        student_name=student.name,  # 使用数据库中的真实姓名
                        course_id=course_id,
                        course_name=course.name,
                        sign_time=sign_time,
                        face_frame=face_frame
                    )

                    # 保存到数据库
                    attendance_record = Attendance(
                        student_id=student.id,
                        course_id=course_id,
                        sign_time=sign_time,
                        status=manager.current_records[student_no].status,
                        photo_path=manager.current_records[student_no].photo_path
                    )
                    db.session.add(attendance_record)
                    db.session.commit()

                    face_info['status'] = manager.current_records[student_no].status
                    face_info['sign_time'] = sign_time.strftime('%Y-%m-%d %H:%M:%S')
                    face_info['is_new'] = True
                    print(f"[DEBUG] 签到成功: {student_name} ({student_no})")
                else:
                    face_info['is_new'] = False
                    face_info['status'] = manager.current_records[student_no].status
                    print(f"[DEBUG] 已签到过: {student_name} ({student_no})")

        results.append(face_info)

    print(f"[DEBUG] 处理完成，识别到 {len(results)} 个人脸")
    return jsonify({
        'success': True,
        'recognized': any(r['recognized'] for r in results),
        'faces': results,
        'liveness_passed': liveness_passed
    })


@app.route('/api/attendance/status/<int:course_id>', methods=['GET'])
@login_required
def api_attendance_status(course_id):
    """API：获取考勤状态"""
    course = Course.query.get(course_id)
    if not course:
        return jsonify({'success': False, 'message': '课程不存在'})

    # 用课程的 class_name 查询 Student 表中该班级的学生总数
    class_total = Student.query.filter_by(class_name=course.class_name).count()

    manager = global_attendance_managers.get(course_id)
    if not manager:
        # 考勤未开始，返回初始状态
        return jsonify({
            'success': True,
            'stats': {
                'total': 0,
                'normal': 0,
                'late': 0,
                'absent': 0,
                'leave': 0,
                'total_enrolled': class_total,
                'unsigned': class_total
            }
        })

    stats = manager.get_statistics()
    stats['total_enrolled'] = class_total
    stats['unsigned'] = max(0, class_total - stats['total'])  # 确保不为负数

    # 返回已签到学生列表，用于刷新页面后重建名单
    signed_list = []
    for student_no, record in manager.current_records.items():
        signed_list.append({
            'student_no': student_no,
            'student_name': record.student_name,
            'status': record.status,
            'sign_time': record.sign_time.strftime('%Y-%m-%d %H:%M:%S') if record.sign_time else ''
        })

    return jsonify({'success': True, 'stats': stats, 'signed_list': signed_list})


# ==================== 路由：考勤照片 ====================

@app.route('/attendance_photos/<path:filename>')
def serve_attendance_photo(filename):
    """serve考勤照片"""
    import logging
    logging.warning(f"[Photo] 请求照片: filename={filename}, ATTENDANCE_PHOTOS_DIR={ATTENDANCE_PHOTOS_DIR}")
    # 提取文件名（兼容绝对路径）
    filename = os.path.basename(filename)
    full_path = os.path.join(ATTENDANCE_PHOTOS_DIR, filename)
    logging.warning(f"[Photo] 完整路径: {full_path}, 存在: {os.path.exists(full_path)}")
    if not os.path.exists(full_path):
        return f"文件不存在: {full_path}", 404
    # 直接读取文件返回，避免 send_from_directory 在 Windows 上的路径问题
    with open(full_path, 'rb') as f:
        photo_data = f.read()
    return photo_data, 200, {'Content-Type': 'image/jpeg'}


# ==================== 路由：活体检测 ====================

@app.route('/api/liveness/check', methods=['POST'])
@login_required
def api_liveness_check():
    """API：活体检测"""
    data = request.get_json()
    images_base64 = data.get('images', [])  # 多帧图片

    if len(images_base64) < 3:
        return jsonify({'success': False, 'message': '需要至少3帧图片'})

    global_liveness_checker = LivenessChecker(required_blinks=1, required_mouth_opens=1)

    for img_b64 in images_base64[:5]:  # 最多处理5帧
        try:
            img_data = base64.b64decode(img_b64.split(',')[1] if ',' in img_b64 else img_b64)
            img = Image.open(BytesIO(img_data))
            img_rgb = np.array(img.convert('RGB'))

            result = global_liveness_checker.process_frame(img_rgb)
        except Exception as e:
            continue

    is_live = global_liveness_checker.check()
    status = global_liveness_checker.liveness_detector.get_status()

    return jsonify({
        'success': True,
        'is_live': is_live,
        'blink_count': status['blink_count'],
        'mouth_open_count': status['mouth_open_count']
    })


# ==================== 初始化 ====================

def init_app():
    """初始化应用"""
    # 初始化数据库
    init_db(app)

    # 创建测试数据
    create_test_data(app)

    print("=" * 60)
    print("人脸考勤系统启动成功！")
    print("=" * 60)
    print(f"数据库: {SQLALCHEMY_DATABASE_URI}")
    print(f"考勤照片目录: {ATTENDANCE_PHOTOS_DIR}")
    print(f"特征库目录: {REGISTRY_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    init_app()
    app.run(host='0.0.0.0', port=5000, debug=True)
