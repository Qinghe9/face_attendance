#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据库模型
使用Flask-SQLAlchemy定义数据库表结构
"""

from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
import os

db = SQLAlchemy()


class User(UserMixin, db.Model):
    """用户基类"""
    __abstract__ = True

    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(64), unique=True, nullable=False, index=True)  # 用户名，与学号相同
    password_hash = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, password):
        """设置密码（哈希存储）"""
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        """验证密码"""
        return check_password_hash(self.password_hash, password)


class Teacher(User):
    """教师表"""
    __tablename__ = 'teachers'

    id = db.Column(db.Integer, primary_key=True)
    teacher_no = db.Column(db.String(20), unique=True, nullable=False, index=True)  # 工号
    name = db.Column(db.String(64), nullable=False)  # 姓名
    email = db.Column(db.String(120))
    phone = db.Column(db.String(20))

    # 关系
    courses = db.relationship('Course', backref='teacher', lazy='dynamic')

    def __repr__(self):
        return f'<Teacher {self.teacher_no}: {self.name}>'


class Student(User):
    """学生表"""
    __tablename__ = 'students'

    id = db.Column(db.Integer, primary_key=True)
    student_no = db.Column(db.String(20), unique=True, nullable=False, index=True)  # 学号格式：1班为2301+序号（如230127），2班为2302+序号（如230227）
    name = db.Column(db.String(64), nullable=False)  # 姓名
    class_name = db.Column(db.String(64), nullable=False, index=True)  # 班级
    email = db.Column(db.String(120))
    phone = db.Column(db.String(20))
    face_feature_path = db.Column(db.String(255))  # 人脸特征文件路径
    is_registered = db.Column(db.Boolean, default=False)  # 是否已注册人脸

    # 关系
    attendances = db.relationship('Attendance', backref='student', lazy='dynamic')

    def __repr__(self):
        return f'<Student {self.student_no}: {self.name}>'


class Course(db.Model):
    """课程表"""
    __tablename__ = 'courses'

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(128), nullable=False)  # 课程名称
    teacher_id = db.Column(db.Integer, db.ForeignKey('teachers.id'), nullable=False)
    class_name = db.Column(db.String(64), nullable=False, index=True)  # 关联班级
    schedule = db.Column(db.String(64))  # 上课时间，如 "周一 10:25-12:00"
    location = db.Column(db.String(128))  # 上课地点
    start_time = db.Column(db.String(10), default="10:25:00")  # 正常签到截止时间
    late_time = db.Column(db.String(10), default="10:40:00")  # 迟到截止时间
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    # 关系
    attendances = db.relationship('Attendance', backref='course', lazy='dynamic')

    def __repr__(self):
        return f'<Course {self.name} ({self.class_name})>'


class Attendance(db.Model):
    """考勤记录表"""
    __tablename__ = 'attendances'

    id = db.Column(db.Integer, primary_key=True)
    student_id = db.Column(db.Integer, db.ForeignKey('students.id'), nullable=False, index=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False, index=True)
    sign_time = db.Column(db.DateTime, nullable=False)  # 签到时间
    status = db.Column(db.String(20), nullable=False, default='正常')  # 考勤状态
    photo_path = db.Column(db.String(255))  # 签到照片路径
    remarks = db.Column(db.Text)  # 备注（如请假理由）
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    # 联合唯一约束（每个学生每天每门课只有一条考勤记录）
    __table_args__ = (
        db.UniqueConstraint('student_id', 'course_id', 'sign_time', name='uq_student_course_time'),
    )

    def __repr__(self):
        return f'<Attendance student={self.student_id} course={self.course_id} status={self.status}>'

    def to_dict(self):
        """转换为字典"""
        student = Student.query.get(self.student_id)
        course = Course.query.get(self.course_id)
        return {
            'id': self.id,
            'student_no': student.student_no if student else '',
            'student_name': student.name if student else '',
            'course_name': course.name if course else '',
            'sign_time': self.sign_time.strftime("%Y-%m-%d %H:%M:%S") if self.sign_time else '',
            'status': self.status,
            'photo_path': self.photo_path,
            'remarks': self.remarks
        }


class AttendanceSession(db.Model):
    """考勤会话表（用于管理实时考勤）"""
    __tablename__ = 'attendance_sessions'

    id = db.Column(db.Integer, primary_key=True)
    course_id = db.Column(db.Integer, db.ForeignKey('courses.id'), nullable=False, index=True)
    session_date = db.Column(db.Date, nullable=False)  # 考勤日期
    start_time = db.Column(db.DateTime, default=datetime.utcnow)  # 开始时间
    end_time = db.Column(db.DateTime)  # 结束时间
    is_active = db.Column(db.Boolean, default=True)  # 是否在进行中
    total_students = db.Column(db.Integer, default=0)  # 应到人数
    signed_students = db.Column(db.Integer, default=0)  # 实到人数
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<AttendanceSession course={self.course_id} date={self.session_date}>'


def init_db(app):
    """
    初始化数据库
    :param app: Flask应用实例
    """
    with app.app_context():
        # 创建所有表
        db.create_all()
        print("数据库表创建完成！")


def create_test_data(app):
    """
    创建测试数据
    :param app: Flask应用实例
    """
    with app.app_context():
        # 检查是否已有数据
        if Teacher.query.first() is not None:
            print("测试数据已存在，跳过创建")
            return

        # 创建教师
        teacher = Teacher(
            username='Qinghe',
            teacher_no='T001',
            name='Qinghe',
            email='3065256767@qq.com'
        )
        teacher.set_password('123456')
        db.session.add(teacher)

        # 创建测试课程
        # students_data = [
        #     ('230101', '张三', '23人工智能1班'),
        #     ('230102', '李四', '23人工智能1班'),
        #     ('230103', '王五', '23人工智能1班'),
        #     ('230201', '赵六', '23人工智能2班'),
        #     ('230202', '钱七', '23人工智能2班'),
        # ]
        #
        # for no, name, class_name in students_data:
        #     student = Student(
        #         username=no,
        #         student_no=no,
        #         name=name,
        #         class_name=class_name
        #     )
        #     student.set_password('123456')
        #     db.session.add(student)

        db.session.commit()
        print("测试数据创建完成！")


if __name__ == '__main__':
    # 测试数据库模型
    from flask import Flask
    from config import SQLALCHEMY_DATABASE_URI, SECRET_KEY

    app = Flask(__name__)
    app.config['SQLALCHEMY_DATABASE_URI'] = SQLALCHEMY_DATABASE_URI
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    app.config['SECRET_KEY'] = SECRET_KEY

    db.init_app(app)

    with app.app_context():
        # 创建所有表
        db.create_all()
        print("数据库初始化完成！")
