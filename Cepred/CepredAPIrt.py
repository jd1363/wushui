#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CepredAPIrt.py - 实时预测Ce值的程序
该程序仿照CeAPI.py的实时预测功能实现，每小时整点运行一次预测
"""

import os
import sys
import json
import time
import datetime
from typing import Dict, Optional, Tuple
from sqlmodel import Session, select, delete, text
import pandas as pd
import torch

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from trainCe import CePINN, load_checkpoint, compute_physics
from CepredAPI import (
    engine, HistoryData, CepredData, create_cepred_table,
    get_latest_amh_data, get_latest_manual_data, 
    calculate_average_real_data, apply_selective_correction,
    format_float, process_real_time_data, process_amh_data,
    save_prediction_to_db, get_history_data_by_create_time,
    process_for_target_time,predict_ce_with_pinn
)



# if __name__ == '__main__':
#     # 创建cepred表
#     create_cepred_table()
#     print("CepredAPIrt服务已启动，每小时整点运行一次...")
#
#     # 主循环
#     while True:
#         # 获取当前时间
#         now = datetime.datetime.now()
#         current_hour = now.replace(minute=0, second=0, microsecond=0)  # 当前整点时间
#         next_hour = current_hour + datetime.timedelta(hours=1)  # 下一个整点小时
#         target_time = next_hour
#         # 计算等待时间（到下一个整点小时运行）
#         wait_seconds = (next_hour - now).total_seconds()
#
#         if wait_seconds > 0:
#             print(f"等待 {wait_seconds:.0f} 秒直到下一小时 ({next_hour.strftime('%Y-%m-%d %H:%M')})...")
#             time.sleep(wait_seconds)
#
#         try:
#             print(f"\n===== 开始运行 =====")
#             print(f"目标时间: {target_time.strftime('%Y-%m-%d %H:%M')}")
#
#             # 执行数据预处理
#             feature_data, ce_value = process_for_target_time(target_time)
#
#             # 调用PINN模型进行预测
#             nn_pred, physics_pred, hybrid_pred, _, _, _ = predict_ce_with_pinn(feature_data, target_time)
#
#             # 保存预测结果到数据库
#             save_prediction_to_db(feature_data, nn_pred, physics_pred, hybrid_pred, ce_value, None, None, target_time)
#
#             # 打印最终结果
#             print("\n===== 最终特征数据 =====")
#             for field, value in feature_data.items():
#                 print(f"{field}: {format_float(value)}")
#             print(f"CE值: {format_float(ce_value)}")
#             print(f"神经网络预测: {format_float(nn_pred)}")
#             print(f"物理约束预测: {format_float(physics_pred)}")
#             print(f"混合预测: {format_float(hybrid_pred)}")
#             print('=' * 50)
#
#         except Exception as e:
#             print(f"处理过程中发生严重错误: {str(e)}")
#             print("等待1分钟后重试...")
#             time.sleep(60)  # 等待1分钟后重试
#
#         # 每小时运行间隔
#         print(f"本次运行完成，等待下一小时...")
#         print(f"{'=' * 50}\n")


if __name__ == '__main__':
    # 创建cepred表
    create_cepred_table()
    print("CepredAPIrt单次运行模式已启动...")

    try:

        target_time = datetime.datetime(2025, 12, 12, 6, 0)

        print(f"\n===== 开始运行 =====")
        print(f"目标时间: {target_time.strftime('%Y-%m-%d %H:%M')}")

        # 执行数据预处理
        feature_data, ce_value = process_for_target_time(target_time)

        # 调用PINN模型进行预测
        nn_pred, physics_pred, hybrid_pred, _, _, _ = predict_ce_with_pinn(feature_data, target_time)

        # 保存预测结果到数据库
        save_prediction_to_db(feature_data, nn_pred, physics_pred, hybrid_pred, ce_value, None, None, target_time)

        # 打印最终结果
        print("\n===== 最终特征数据 =====")
        for field, value in feature_data.items():
            print(f"{field}: {format_float(value)}")
        print(f"CE值: {format_float(ce_value)}")
        print(f"神经网络预测: {format_float(nn_pred)}")
        print(f"物理约束预测: {format_float(physics_pred)}")
        print(f"混合预测: {format_float(hybrid_pred)}")
        print('=' * 50)

        print(f"\n本次运行完成！")
        print(f"{'=' * 50}")

    except Exception as e:
        print(f"处理过程中发生严重错误: {str(e)}")
        sys.exit(1)  # 发生错误时退出程序，返回错误码1