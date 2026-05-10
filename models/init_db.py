#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
数据库初始化脚本
运行此脚本即可完成数据库创建和测试数据初始化
"""

import sys
import os

# 将项目根目录添加到 Python 路径，确保无论从哪个目录运行都能找到 app 模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app
from models.database import db, init_db, create_test_data


def main():
    print("=" * 50)
    print("初始化数据库...")
    print("=" * 50)

    with app.app_context():
        # 创建所有表
        db.create_all()
        print("[OK] 数据库表创建完成")

        # 创建测试数据
        create_test_data(app)
        print("[OK] 测试数据创建完成")

    print("=" * 50)
    print("数据库初始化完成！可以运行 python app.py 启动项目")
    print("=" * 50)


if __name__ == '__main__':
    main()
