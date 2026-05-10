#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
考勤逻辑模块
功能：
1. 考勤状态判断（正常/迟到/缺勤）
2. 考勤记录管理
3. 考勤报表生成
"""

import os
import csv
import cv2
import numpy as np
from datetime import datetime, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd

from config import CLASS_START_TIME, CLASS_LATE_TIME, ATTENDANCE_PHOTOS_DIR


class AttendanceStatus:
    """考勤状态枚举"""
    NORMAL = "正常"      # 正常签到
    LATE = "迟到"        # 迟到
    ABSENT = "缺勤"      # 缺勤
    LEAVE = "请假"       # 请假
    UNKNOWN = "未知"


def parse_time(time_str: str) -> time:
    """解析时间字符串为time对象"""
    if isinstance(time_str, time):
        return time_str
    # 兼容 HH:MM 和 HH:MM:SS 格式
    if len(time_str) == 5:  # HH:MM
        return datetime.strptime(time_str, "%H:%M").time()
    return datetime.strptime(time_str, "%H:%M:%S").time()


def get_attendance_status(sign_time: datetime, start_time: str = CLASS_START_TIME,
                          late_time: str = CLASS_LATE_TIME) -> str:
    """
    根据签到时间判断考勤状态
    :param sign_time: 签到时间（datetime对象）
    :param start_time: 上课开始时间
    :param late_time: 迟到截止时间
    :return: 考勤状态字符串
    """
    start = parse_time(start_time)
    late = parse_time(late_time)

    sign_time_only = sign_time.time()

    if sign_time_only <= start:
        return AttendanceStatus.NORMAL
    elif sign_time_only <= late:
        return AttendanceStatus.LATE
    else:
        return AttendanceStatus.ABSENT


def save_attendance_photo(frame: np.ndarray, student_no: str, course_id: int,
                          sign_time: datetime, output_dir: str = ATTENDANCE_PHOTOS_DIR) -> str:
    """
    保存考勤照片（人脸框优先，人脸检测失败则保存整张画面）
    :param frame: 人脸框图像（OpenCV BGR格式）
    :param student_no: 学号
    :param course_id: 课程ID
    :param sign_time: 签到时间
    :param output_dir: 输出目录
    :return: 保存的照片文件名（如果保存失败返回空字符串）
    """
    if frame is None or frame.size == 0:
        print(f"[DEBUG] face_frame无效，尝试保存整张画面")
        return ""

    os.makedirs(output_dir, exist_ok=True)

    timestamp = sign_time.strftime("%Y%m%d_%H%M%S")
    filename = f"{course_id}_{student_no}_{timestamp}.jpg"

    old_cwd = os.getcwd()
    try:
        os.chdir(output_dir)
        success = cv2.imwrite(filename, cv2.resize(frame, (320, 240)))
        os.chdir(old_cwd)
    except Exception as e:
        os.chdir(old_cwd)
        print(f"[DEBUG] 照片保存失败: {e}")
        return ""

    if success:
        print(f"[DEBUG] 考勤照片已保存: {filename}")
    else:
        print(f"[DEBUG] cv2.imwrite 返回失败: {filename}")
        return ""

    return filename


class AttendanceRecord:
    """考勤记录类"""

    def __init__(self, student_no: str, student_name: str, course_id: int,
                 course_name: str, sign_time: Optional[datetime] = None,
                 status: str = AttendanceStatus.UNKNOWN, photo_path: str = ""):
        self.student_no = student_no
        self.student_name = student_name
        self.course_id = course_id
        self.course_name = course_name
        self.sign_time = sign_time
        self.status = status
        self.photo_path = photo_path

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            '学号': self.student_no,
            '姓名': self.student_name,
            '课程': self.course_name,
            '签到时间': self.sign_time.strftime("%Y-%m-%d %H:%M:%S") if self.sign_time else "",
            '考勤状态': self.status,
            '照片路径': self.photo_path
        }

    def __repr__(self):
        return f"AttendanceRecord({self.student_no}, {self.student_name}, {self.status})"


class AttendanceManager:
    """考勤管理器"""

    def __init__(self, course_start_time: str = CLASS_START_TIME,
                 course_late_time: str = CLASS_LATE_TIME):
        self.course_start_time = course_start_time
        self.course_late_time = course_late_time
        # 当前考勤会话的记录
        self.current_records: Dict[str, AttendanceRecord] = {}
        self.signed_students: set = set()

    def sign(self, student_no: str, student_name: str, course_id: int,
             course_name: str, sign_time: datetime, photo_path: str = "",
             face_frame: np.ndarray = None) -> Tuple[bool, str]:
        """
        学生签到
        :param student_no: 学号
        :param student_name: 姓名
        :param course_id: 课程ID
        :param course_name: 课程名称
        :param sign_time: 签到时间
        :param photo_path: 照片路径
        :param face_frame: 人脸框图像
        :return: (是否成功, 消息)
        """
        # 检查是否已签到
        if student_no in self.signed_students:
            return False, f"{student_name} 已经签到过了"

        # 判断考勤状态
        status = get_attendance_status(sign_time, self.course_start_time, self.course_late_time)

        # 保存照片
        if face_frame is not None:
            photo_path = save_attendance_photo(face_frame, student_no, course_id, sign_time)

        # 创建考勤记录
        record = AttendanceRecord(
            student_no=student_no,
            student_name=student_name,
            course_id=course_id,
            course_name=course_name,
            sign_time=sign_time,
            status=status,
            photo_path=photo_path
        )

        self.current_records[student_no] = record
        self.signed_students.add(student_no)

        return True, f"{student_name} 签到成功！状态：{status}"

    def get_record(self, student_no: str) -> Optional[AttendanceRecord]:
        """获取某个学生的考勤记录"""
        return self.current_records.get(student_no)

    def get_all_records(self) -> List[AttendanceRecord]:
        """获取所有考勤记录"""
        return list(self.current_records.values())

    def get_unsigned_students(self, all_student_nos: List[str]) -> List[str]:
        """获取未签到学生的学号列表"""
        return [no for no in all_student_nos if no not in self.signed_students]

    def get_statistics(self) -> Dict:
        """获取考勤统计信息"""
        if not self.current_records:
            return {'total': 0, 'normal': 0, 'late': 0, 'absent': 0, 'leave': 0}

        records = list(self.current_records.values())
        stats = {
            'total': len(records),
            'normal': sum(1 for r in records if r.status == AttendanceStatus.NORMAL),
            'late': sum(1 for r in records if r.status == AttendanceStatus.LATE),
            'absent': sum(1 for r in records if r.status == AttendanceStatus.ABSENT),
            'leave': sum(1 for r in records if r.status == AttendanceStatus.LEAVE),
        }
        stats['attendance_rate'] = (stats['normal'] + stats['late']) / stats['total'] * 100 if stats['total'] > 0 else 0

        return stats

    def export_to_excel(self, filepath: str, all_student_nos: List[str] = None,
                         all_student_names: List[str] = None) -> str:
        """
        导出考勤记录到Excel
        :param filepath: 保存路径
        :param all_student_nos: 所有学生学号列表
        :param all_student_names: 所有学生姓名列表
        :return: 保存路径
        """
        records = []

        # 添加已签到记录
        for record in self.current_records.values():
            records.append(record.to_dict())

        # 补充未签到学生为缺勤
        if all_student_nos:
            for i, student_no in enumerate(all_student_nos):
                if student_no not in self.signed_students:
                    student_name = all_student_names[i] if all_student_names else student_no
                    records.append({
                        '学号': student_no,
                        '姓名': student_name,
                        '课程': self.current_records[list(self.current_records.keys())[0]].course_name if self.current_records else "",
                        '签到时间': "",
                        '考勤状态': AttendanceStatus.ABSENT,
                        '照片路径': ""
                    })

        # 创建DataFrame并保存
        df = pd.DataFrame(records)
        if not filepath.endswith('.xlsx'):
            filepath += '.xlsx'
        df.to_excel(filepath, index=False, engine='openpyxl')

        return filepath

    def export_to_csv(self, filepath: str, all_student_nos: List[str] = None,
                       all_student_names: List[str] = None,
                       attendance_rate: float = None,
                       sessions_data: List[dict] = None) -> str:
        """
        导出考勤记录到CSV
        :param sessions_data: 课时数据列表，每项含 session_label, signed(已签到列表), absent(缺勤列表)
                            如果提供，导出按课时分组的格式
        """
        # 使用绝对路径避免 os.chdir 影响
        filepath = os.path.abspath(filepath)
        if not filepath.endswith('.csv'):
            filepath += '.csv'

        with open(filepath, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.writer(f)

            if sessions_data:
                # 学期/课时分组格式：每次课一行一个学生
                writer.writerow(['课时时间', '学号', '姓名', '课程', '签到时间', '考勤状态'])
                for session in sessions_data:
                    session_label = session.get('session_label', '')
                    course_name = session.get('course_name', '')
                    for s in session.get('signed', []):
                        writer.writerow([
                            session_label,
                            s.get('student_no', ''),
                            s.get('name', ''),
                            course_name,
                            s.get('sign_time', ''),
                            s.get('status', '正常')
                        ])
                    for s in session.get('absent', []):
                        writer.writerow([
                            session_label,
                            s.get('student_no', ''),
                            s.get('name', ''),
                            course_name,
                            '',
                            '缺勤'
                        ])
            else:
                rows = []
                course_name = ""
                for record in self.current_records.values():
                    course_name = record.course_name
                    rows.append([
                        record.student_no,
                        record.student_name,
                        record.course_name,
                        record.sign_time.strftime("%Y-%m-%d %H:%M:%S") if record.sign_time else "",
                        record.status,
                        record.photo_path
                    ])

                if all_student_nos:
                    for i, student_no in enumerate(all_student_nos):
                        if student_no not in self.signed_students:
                            student_name = all_student_names[i] if all_student_names else student_no
                            rows.append([
                                student_no,
                                student_name,
                                course_name,
                                "",
                                "缺勤",
                                ""
                            ])

                writer.writerow(['学号', '姓名', '课程', '签到时间', '考勤状态', '照片路径'])
                for row in rows:
                    writer.writerow(row)
                if attendance_rate is not None:
                    writer.writerow(['', '', '出勤率', f'{attendance_rate}%', '', ''])

        return filepath

    def reset(self):
        """重置考勤会话"""
        self.current_records.clear()
        self.signed_students.clear()


class AttendanceReporter:
    """考勤报表生成器"""

    @staticmethod
    def generate_daily_report(date: str, course_id: int = None) -> Dict:
        """
        生成日报表
        :param date: 日期字符串 (YYYY-MM-DD)
        :param course_id: 课程ID（可选）
        :return: 报表数据
        """
        # TODO: 从数据库查询当日考勤记录
        return {
            'date': date,
            'total_students': 0,
            'present': 0,
            'absent': 0,
            'late': 0,
            'attendance_rate': 0
        }

    @staticmethod
    def generate_course_report(course_id: int, start_date: str = None,
                               end_date: str = None) -> Dict:
        """
        生成课程考勤报表
        :param course_id: 课程ID
        :param start_date: 开始日期
        :param end_date: 结束日期
        :return: 报表数据
        """
        # 从数据库查询课程考勤记录
        return {
            'course_id': course_id,
            'total_students': 0,
            'attendance_records': []
        }

    @staticmethod
    def generate_student_report(student_no: str, start_date: str = None,
                                end_date: str = None) -> Dict:
        """
        生成学生考勤报表
        :param student_no: 学号
        :param start_date: 开始日期
        :param end_date: 结束日期
        :return: 报表数据
        """
        # 从数据库查询学生考勤记录
        return {
            'student_no': student_no,
            'total_classes': 0,
            'present': 0,
            'absent': 0,
            'late': 0,
            'attendance_rate': 0,
            'records': []
        }


if __name__ == '__main__':
    # print("测试考勤逻辑模块...")

    # # 测试考勤状态判断
    # test_times = [
    #     datetime(2024, 1, 15, 10, 20, 0),  # 正常
    #     datetime(2024, 1, 15, 10, 35, 0),  # 迟到
    #     datetime(2024, 1, 15, 11, 0, 0),   # 缺勤
    # ]

    # for t in test_times:
    #     status = get_attendance_status(t)
    #     print(f"签到时间 {t.strftime('%H:%M:%S')} -> {status}")

    # # 测试考勤管理器
    # manager = AttendanceManager()

    # # 模拟签到
    # manager.sign(
    #     student_no="1001",
    #     student_name="张三",
    #     course_id=1,
    #     course_name="人工智能导论",
    #     sign_time=datetime(2024, 1, 15, 10, 20, 0)
    # )

    # manager.sign(
    #     student_no="1002",
    #     student_name="李四",
    #     course_id=1,
    #     course_name="人工智能导论",
    #     sign_time=datetime(2024, 1, 15, 10, 35, 0)
    # )

    # 打印统计
    stats = manager.get_statistics()
    print(f"\n考勤统计: {stats}")
