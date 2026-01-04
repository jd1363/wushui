from __future__ import annotations
from sqlalchemy.sql.expression import and_  # 从 SQLAlchemy 导入
from sqlmodel import Session, select, Field, SQLModel, create_engine, delete
from typing import Optional, List, Dict, Tuple, Any
import datetime
from datetime import timedelta
import numpy as np
import time
import pandas as pd
import os
import json
from sqlalchemy import text, inspect
import torch
import torch.nn as nn

# 导入CePINN类和相关函数
try:
    from .trainCe import CePINN, load_checkpoint, compute_physics
except ImportError:
    from trainCe import CePINN, load_checkpoint, compute_physics

# 读取配置文件
with open('C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', 'r') as f:
    config = json.load(f)

# DATABASE_URL = "mysql+pymysql://root:k8gYzk8P4Fly6H3j@127.0.0.1:3306/bimonitor" # 本地连接（在服务器上用这个）
# DATABASE_URL = "mysql+pymysql://hldz:M58L4Bu8OpDhvJCEz@rm-2ze6uzs23236p0amwgo.mysql.rds.aliyuncs.com:3306/bimonitor" # 远程连接
DATABASE_URL = "mysql+pymysql://root:123456@127.0.0.1:3306/bimonitor"
# 创建数据库引擎
engine = create_engine(
    DATABASE_URL,
    pool_size=5,  # 连接池大小
    max_overflow=10,  # 超出池大小的临时连接数
    pool_recycle=3600  # 连接超时时间（秒），避免连接失效
)

class HistoryData(SQLModel, table=True):
    __tablename__ = "ce_predictions"  # 自定义表名
    id: Optional[int] = Field(default=None, primary_key=True)
    ly1: str
    ly2: str
    l8211: str
    l8212: str
    co1: str
    co2: str
    l8321: str
    l8322: str
    ce: str
    amh: str
    third_b_cod: str
    third_a_cod: str
    mix_cod: str
    end_water_cod: str
    create_time_stamp: int
    create_time: datetime.datetime

def get_history_data_by_create_time(start_time: datetime.datetime, end_time: datetime.datetime) -> List[HistoryData]:
    """通过时间查询历史数据"""
    try:
        conditions = [
            HistoryData.create_time >= start_time,
            HistoryData.create_time <= end_time,
        ]
        with Session(engine) as session:
            statement = select(HistoryData).where(and_(*conditions))
            results = session.exec(statement).all()
            return results
    except Exception as e:
        raise

def get_latest_amh_data(target_time: datetime.datetime, hours: int = 48) -> Optional[float]:
    """获取最新AMH数据（前48小时内,获取6个amh值）"""
    try:
        start_time = target_time - datetime.timedelta(hours=hours)
        end_time = target_time

        with Session(engine) as session:
            statement = (
                select(HistoryData.amh, HistoryData.create_time)
                .where(
                    and_(
                        HistoryData.create_time >= start_time,
                        HistoryData.create_time <= end_time,
                        HistoryData.amh.isnot(None)
                    )
                )
                .order_by(HistoryData.create_time.desc())
                .limit(6)  # 获取最多6个AMH值
            )
            results = session.exec(statement).all()
            
            # 检查每个AMH值是否有效（不为空，且在2.5-150范围内，因为实际值需要乘以10）
            def is_valid_amh(value):
                try:
                    amh_value = float(value) * 10  # 乘以10得到实际值
                    return amh_value is not None and 2.5 <= amh_value <= 150.0
                except (TypeError, ValueError):
                    return False
            
            # 按时间顺序从最新到最旧检查AMH值
            for result in results:
                amh_value = result.amh
                if is_valid_amh(amh_value):
                    return float(amh_value) * 10  # 乘以10得到实际值
            
            # 如果没有找到有效的AMH值，返回None
            return None
    except Exception as e:
        raise

def get_latest_manual_data(target_time: datetime.datetime, hours: int = 48) -> Optional[Dict[str, float]]:
    """获取最新手抄数据（前48小时内）"""
    try:
        start_time = target_time - datetime.timedelta(hours=hours)
        end_time = target_time

        with Session(engine) as session:
            statement = (
                select(
                    HistoryData.third_b_cod,
                    HistoryData.third_a_cod,
                    HistoryData.end_water_cod
                )
                .where(
                    and_(
                        HistoryData.create_time >= start_time,
                        HistoryData.create_time <= end_time,
                        HistoryData.third_b_cod.isnot(None),
                        HistoryData.third_a_cod.isnot(None),
                        HistoryData.end_water_cod.isnot(None)
                    )
                )
                .order_by(HistoryData.create_time.desc())
                .limit(1)
            )
            result = session.exec(statement).first()

            if result:
                return {
                    'third_b_cod': float(result.third_b_cod),
                    'third_a_cod': float(result.third_a_cod),
                    'end_water_cod': float(result.end_water_cod)
                }
            return None
    except Exception as e:
        raise

def calculate_average_real_data(real_data: List[HistoryData]) -> Dict[str, float]:
    """计算实时数据的平均值（忽略空值和无效值）"""
    fields = ['ly1', 'ly2', 'l8211', 'l8212', 'l8321', 'l8322', 'co1', 'co2', 'ce']
    numeric_data = {field: [] for field in fields}

    # 收集所有有效数值
    for data in real_data:
        for field in fields:
            value = getattr(data, field)
            if value is not None and value != "" and value != "0":  # 忽略空值和0值
                try:
                    num_value = float(value)
                    # 忽略负值
                    if num_value > 0:
                        numeric_data[field].append(num_value)
                except (TypeError, ValueError):
                    continue

    # 计算平均值
    averages = {}
    for field, values in numeric_data.items():
        if values:
            averages[field] = np.mean(values)
        else:
            averages[field] = None

    # 传感器修832正功能：如果只有l8321或l8322其中一个数据，将其值除以2作为两个池子的值
    if averages.get('l8321') is not None and averages.get('l8322') is None:
        # 只有l8321数据，将其值除以2作为两个池子的值
        averages['l8321'] = averages['l8321'] / 2
        averages['l8322'] = averages['l8321']
    elif averages.get('l8322') is not None and averages.get('l8321') is None:
        # 只有l8322数据，将其值除以2作为两个池子的值
        averages['l8322'] = averages['l8322'] / 2
        averages['l8321'] = averages['l8322']

    return averages

def apply_selective_correction(avg_real_data: Dict[str, float], manual_data: Dict[str, float]) -> Dict[str, float]:
    """
    数据修正：
    1. 如果实时数据平均值为None、NaN或0，直接用手抄数据修正
    2. 如果实时数据平均值不为None，但超出±50%范围，用手抄数据修正
    """
    corrected_data = avg_real_data.copy()

    tolerance = 0.3

    # 没有手抄数据时返回原始数据
    if not manual_data:
        return corrected_data

    # 辅助函数：检查值是否无效（None、NaN或0）
    def is_invalid(x):
        return x is None or np.isnan(x) or x == 0

    # Co1修正
    if 'co1' in avg_real_data and 'third_a_cod' in manual_data:
        real_value = avg_real_data['co1']
        manual_value = manual_data['third_a_cod']

        if is_invalid(real_value) or (manual_value is not None and real_value is not None):
            # 规则1：实时数据为无效值时直接修正
            if is_invalid(real_value):
                corrected_data['co1'] = manual_value
            else:
                
                lower_bound = manual_value * (1 - tolerance)
                upper_bound = manual_value * (1 + tolerance)

                if not (lower_bound <= real_value <= upper_bound):
                    corrected_data['co1'] = manual_value

    # Co2修正
    if 'co2' in avg_real_data and 'third_b_cod' in manual_data:
        real_value = avg_real_data['co2']
        manual_value = manual_data['third_b_cod']

        if is_invalid(real_value) or (manual_value is not None and real_value is not None):
            if is_invalid(real_value):
                corrected_data['co2'] = manual_value
            else:
                lower_bound = manual_value * (1 - tolerance)
                upper_bound = manual_value * (1 + tolerance)

                if not (lower_bound <= real_value <= upper_bound):
                    corrected_data['co2'] = manual_value

    # Ce修正
    if 'ce' in avg_real_data and 'end_water_cod' in manual_data:
        real_value = avg_real_data['ce']
        manual_value = manual_data['end_water_cod']

        if is_invalid(real_value) or (manual_value is not None and real_value is not None):
            if is_invalid(real_value):
                corrected_data['ce'] = manual_value
            else:
                # 新增Ce修正规则：当Ce值大于250时使用±30%容差范围
                if real_value > 250:
                    # 使用±30%容差范围
                    ce_tolerance = 0.3  # ±30%范围
                    lower_bound = manual_value * (1 - ce_tolerance)
                    upper_bound = manual_value * (1 + ce_tolerance)

                    if not (lower_bound <= real_value <= upper_bound):
                        corrected_data['ce'] = manual_value

    return corrected_data

def format_float(value: float) -> str:
    """格式化浮点数为2位小数，处理None值"""
    return f"{value:.2f}" if value is not None else "None"

def get_all_history_data(start_time: datetime, end_time: datetime) -> List[HistoryData]:
    """获取指定时间范围内的所有历史数据"""
    try:
        with Session(engine) as session:
            statement = select(HistoryData).where(
                and_(
                    HistoryData.create_time >= start_time,
                    HistoryData.create_time <= end_time
                )
            ).order_by(HistoryData.create_time.asc())
            results = session.exec(statement).all()
            return results
    except Exception as e:
        print(f"获取历史数据时出错: {str(e)}")
        return []

def process_real_time_data(df: pd.DataFrame, all_data: List[HistoryData]) -> None:
    """处理实时数据，计算每小时平均值"""
    real_time_fields = ['ly1', 'ly2', 'l8211', 'l8212', 'co1', 'co2', 'l8321', 'l8322', 'ce']

    # 创建临时DataFrame存放原始数据
    temp_df = pd.DataFrame([
        {
            'timestamp': data.create_time.replace(minute=0, second=0, microsecond=0),
            **{
                field: float(value)
                for field in real_time_fields
                if (value := getattr(data, field)) is not None
            }
        }
        for data in all_data
        if data.create_time is not None
    ])

    # 按小时分组计算平均值（忽略0和负值）
    for field in real_time_fields:
        # 先过滤无效值
        if field in temp_df.columns:
            field_data = temp_df[['timestamp', field]].copy()
            field_data = field_data[(field_data[field] > 0) & (field_data[field].notnull())]

            # 计算每小时平均值
            if not field_data.empty:
                hourly_avg = field_data.groupby('timestamp').mean()
                # 合并到主DataFrame
                df[f'{field}_avg'] = hourly_avg[field]
            else:
                df[f'{field}_avg'] = None
        else:
            df[f'{field}_avg'] = None

def process_amh_data(df: pd.DataFrame, all_data: List[HistoryData]) -> None:
    """
    处理AMH数据:
    1. 提取所有有效AMH数据点（>0）
    2. 按小时分组取最后一个值
    3. 合并到主DataFrame
    4. 添加异常值修正逻辑：如果最新amh小于2.5或大于150，则用上一个有效amh值（若仍无效则继续回溯）
    5. 向前填充缺失值
    """
    # 提取所有AMH数据点
    amh_data = []
    for data in all_data:
        if data.create_time and data.amh:
            try:
                amh_value = float(data.amh) * 10  # 乘以10得到实际值
                if amh_value > 0:  # 只保留有效值
                    amh_data.append({
                        'timestamp': data.create_time,
                        'amh': amh_value
                    })
            except (TypeError, ValueError):
                continue  # 跳过无法转换为浮点数的数据

    if not amh_data:
        print("警告: 没有找到有效的AMH数据")
        df['amh'] = None
        return

    # 创建AMH DataFrame
    amh_df = pd.DataFrame(amh_data)
    amh_df['hourly'] = amh_df['timestamp'].dt.floor('h')

    # 按小时分组取最后一个值
    last_amh_per_hour = amh_df.groupby('hourly').last()

    # 合并到主DataFrame
    df['amh'] = last_amh_per_hour['amh']
    
    # 添加异常值修正逻辑
    def is_valid_amh(value):
        """检查AMH值是否在有效范围内（2.5-150）"""
        if pd.isna(value) or value is None:
            return False
        return 2.5 <= value <= 150.0
    
    # 对每个AMH值进行检查和修正
    amh_series = df['amh']
    corrected_amh = amh_series.copy()
    
    # 从后往前遍历，修正异常值
    for i in range(len(corrected_amh) - 1, -1, -1):
        current_value = corrected_amh.iloc[i]
        
        # 如果当前值无效或不在范围内
        if current_value is not None and not pd.isna(current_value) and not is_valid_amh(current_value):
            # 向前查找最近的有效值
            replacement_value = None
            for j in range(i - 1, -1, -1):
                prev_value = corrected_amh.iloc[j]
                if prev_value is not None and not pd.isna(prev_value) and is_valid_amh(prev_value):
                    replacement_value = prev_value
                    break
            
            # 如果找到了有效的替换值，则进行替换
            if replacement_value is not None:
                corrected_amh.iloc[i] = replacement_value
            # 如果没找到，则保留原值（后续会通过ffill处理）
    
    # 更新DataFrame中的AMH值
    df['amh'] = corrected_amh
    
    # 向前填充缺失值
    df['amh'] = df['amh'].ffill()

def process_manual_data(all_data: List[HistoryData]) -> Dict[datetime.date, Dict[str, float]]:
    """处理手抄数据，按天分组"""
    manual_data = {}

    for data in all_data:
        if not data.create_time:
            continue

        date_key = data.create_time.date()

        # 只添加每天的第一个有效手抄数据
        if date_key not in manual_data:
            try:
                manual = {
                    'third_b_cod': float(data.third_b_cod) if data.third_b_cod else None,
                    'third_a_cod': float(data.third_a_cod) if data.third_a_cod else None,
                    'end_water_cod': float(data.end_water_cod) if data.end_water_cod else None
                }

                # 检查是否有有效数据
                if any(val is not None for val in manual.values()):
                    manual_data[date_key] = manual
            except (TypeError, ValueError):
                continue

    print(f"获取到 {len(manual_data)} 天的手抄数据")
    return manual_data

def process_for_target_time(target_time: datetime.datetime) -> Tuple[Dict[str, float], float]:
    """封装处理过程，返回特征数据和CE值"""
    # 2. 获取前一完整小时的数据 (例如14：00，获取13:00:00-13:59:59)
    real_start_time = target_time.replace(minute=0, second=0, microsecond=0) - datetime.timedelta(hours=1)
    real_end_time = real_start_time + datetime.timedelta(hours=1) - datetime.timedelta(seconds=1)

    print(f"\n{'=' * 50}")
    print(f"目标时间: {target_time.strftime('%Y-%m-%d %H:%M')}")
    print(f"查询时间范围: {real_start_time} 至 {real_end_time}")

    # 3. 获取实时数据
    real_data = get_history_data_by_create_time(real_start_time, real_end_time)
    print(f"获取实时数据记录数: {len(real_data)}")

    # 4. 计算平均值
    avg_real_data = calculate_average_real_data(real_data)
    print("\n实时数据平均值:")
    for field, value in avg_real_data.items():
        print(f"{field}: {format_float(value)}")

    # 5. 获取AMH数据
    amh_value = get_latest_amh_data(target_time, hours=48)
    print(f"\n获取的AMH值: {format_float(amh_value)}")

    # 6. 获取手抄数据
    manual_data = get_latest_manual_data(target_time, hours=48)
    if manual_data:
        print("\n获取的手抄数据:")
        print(f"third_b_cod: {format_float(manual_data.get('third_b_cod'))}")
        print(f"third_a_cod: {format_float(manual_data.get('third_a_cod'))}")
        print(f"end_water_cod: {format_float(manual_data.get('end_water_cod'))}")
    else:
        print("\n未找到有效的手抄数据")

    # 7. 应用修正
    corrected_data = apply_selective_correction(avg_real_data, manual_data)
    
    # === Co1和Co2特殊修正：值乘以0.5 ===
    # 注意：这是一个临时修正，如果不需要请删除或注释以下4行代码
    #if 'co1' in corrected_data and corrected_data['co1'] is not None:
    #    corrected_data['co1'] = corrected_data['co1'] * 0.5
    #if 'co2' in corrected_data and corrected_data['co2'] is not None:
    #    corrected_data['co2'] = corrected_data['co2'] * 0.5
    # === Co1和Co2特殊修正结束 ===

    # 8. 准备特征数据
    feature_data = {
        'l8321': corrected_data.get('l8321'),
        'l8322': corrected_data.get('l8322'),
        'l8211': corrected_data.get('l8211'),
        'l8212': corrected_data.get('l8212'),
        'ly1': corrected_data.get('ly1'),
        'ly2': corrected_data.get('ly2'),
        'amh': amh_value,
        'co1': corrected_data.get('co1'),
        'co2': corrected_data.get('co2')
    }

    # 9. 获取CE值
    ce_value = corrected_data.get('ce')

    return feature_data, ce_value

# 添加创建cepred表的函数
def create_cepred_table():
    """创建cepred表"""
    try:
        # 检查表是否已存在
        inspector = inspect(engine)
        if 'cepred' in inspector.get_table_names():
            # 检查target_time字段是否存在
            columns = [col['name'] for col in inspector.get_columns('cepred')]
            if 'target_time' not in columns:
                # 添加target_time字段
                with engine.connect() as conn:
                    conn.execute(text("ALTER TABLE cepred ADD COLUMN target_time DATETIME NULL"))
                    conn.commit()

        else:
            # 创建表
            SQLModel.metadata.create_all(engine)
            print("cepred表创建成功")
    except Exception as e:
        print(f"创建或更新cepred表时出错: {str(e)}")


# 添加计算MAPE的函数
def calculate_mape(actual: float, predicted: float) -> float:
    """计算MAPE (Mean Absolute Percentage Error)"""
    if actual == 0:
        return None  # 避免除以零
    return abs((actual - predicted) / actual) * 100


# 添加读取cepred表数据的函数
def get_all_cepred_data(limit: int = 2400) -> pd.DataFrame:
    """
    读取cepred表中的数据（默认限制1000行）

    返回:
        pd.DataFrame: 包含所有数据库记录的DataFrame
    """
    try:
        with Session(engine) as session:
            # 查询所有字段
            statement = select(
                CepredData.id,
                CepredData.ly1,
                CepredData.ly2,
                CepredData.l8211,
                CepredData.l8212,
                CepredData.co1,
                CepredData.co2,
                CepredData.l8321,
                CepredData.l8322,
                CepredData.amh,
                CepredData.nn_pred,
                CepredData.physics_pred,
                CepredData.hybrid_pred,
                CepredData.actual_ce,
                CepredData.nn_accuracy,
                CepredData.physics_accuracy,
                CepredData.hybrid_accuracy,
                CepredData.create_time,
                CepredData.target_time
            ).order_by(
                CepredData.target_time.asc()  # 按目标时间升序排列，显示最早数据到最新数据
            ).limit(limit)

            results = session.exec(statement)

            # 将结果转换为字典列表，调整列的顺序，将target_time移到ly1之前
            data_list = [
                {
                    # "id": r.id,
                    "target_time": r.target_time,
                    "ly1": r.ly1,
                    "ly2": r.ly2,
                    "l8211": r.l8211,
                    "l8212": r.l8212,
                    "co1": r.co1,
                    "co2": r.co2,
                    "l8321": r.l8321,
                    "l8322": r.l8322,
                    "amh": r.amh,
                    "nn_pred": r.nn_pred,
                    "physics_pred": r.physics_pred,
                    "hybrid_pred": r.hybrid_pred,
                    "actual_ce": r.actual_ce,
                    "nn_acc(%)": r.nn_accuracy,
                    "physics_acc(%)": r.physics_accuracy,
                    "hybrid_acc(%)": r.hybrid_accuracy,
                }
                for r in results
            ]

            # 创建DataFrame
            df = pd.DataFrame(data_list)
            return df

    except Exception as e:
        print(f"数据库读取错误: {str(e)}")
        return pd.DataFrame()


# 添加打印cepred表数据的函数
def print_cepred_data(df: pd.DataFrame) -> None:
    """打印cepred表数据"""
    if not df.empty:
        # 打印数据概览
        print(f"成功读取 {len(df)} 条记录")

        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_colwidth', None)
        pd.set_option('display.expand_frame_repr', False)  # 禁止折叠显示
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)

        # 显示数据
        print("\n最新数据:")
        print(df.tail(2400))
        
        # 计算三种预测Ce的精度平均值
        print("\n=== 三种预测Ce的精度平均值 ===")
        
        # 将精度列转换为数值类型，忽略无法转换的值
        nn_accuracy = pd.to_numeric(df['nn_acc(%)'], errors='coerce')
        physics_accuracy = pd.to_numeric(df['physics_acc(%)'], errors='coerce')
        hybrid_accuracy = pd.to_numeric(df['hybrid_acc(%)'], errors='coerce')
        
        # 计算非空值的平均值
        nn_mean = nn_accuracy.mean()
        physics_mean = physics_accuracy.mean()
        hybrid_mean = hybrid_accuracy.mean()
        
        print(f"神经网络预测精度平均值: {nn_mean:.2f}%")
        print(f"物理约束预测精度平均值: {physics_mean:.2f}%")
        print(f"混合预测精度平均值: {hybrid_mean:.2f}%")
        
        # 计算有效数据数量
        nn_count = nn_accuracy.count()
        physics_count = physics_accuracy.count()
        hybrid_count = hybrid_accuracy.count()
        
        print(f"\n有效数据数量:")
        print(f"神经网络预测: {nn_count}/{len(df)}")
        print(f"物理约束预测： {physics_count}/{len(df)}")
        print(f"混合预测: {hybrid_count}/{len(df)}")
        
    else:
        print("未读取到任何数据")


# 添加cepred表的定义
class CepredData(SQLModel, table=True):
    __tablename__ = "cepred"  # 表名
    id: Optional[int] = Field(default=None, primary_key=True)
    # 原始数据
    ly1: str
    ly2: str
    l8211: str
    l8212: str
    co1: str
    co2: str
    l8321: str
    l8322: str
    amh: str
    # 预测结果
    nn_pred: str  # 神经网络预测
    physics_pred: str  # 物理约束预测
    hybrid_pred: Optional[str]  # 混合预测
    # 实际Ce值（有10小时延时）
    actual_ce: Optional[str]
    # 精度
    nn_accuracy: Optional[str]  # 神经网络预测精度
    physics_accuracy: Optional[str]  # 物理约束预测精度
    hybrid_accuracy: Optional[str]  # 混合预测精度
    # 时间戳
    create_time: datetime.datetime
    # 目标时间
    target_time: Optional[datetime.datetime] = Field(default=None, index=True)


# 添加保存预测结果到cepred表的函数
def save_prediction_to_db(feature_data: Dict[str, float], nn_pred: float, physics_pred: float, hybrid_pred: float,
                          actual_ce: Optional[float], nn_accuracy: Optional[float], physics_accuracy: Optional[float],
                          target_time: datetime.datetime):
    """保存预测结果到cepred表，处理实际CE值的10小时延时"""
    try:
        # 检查神经网络预测值和物理约束预测值是否为None
        if nn_pred is None or physics_pred is None:
            print(f"神经网络预测值或物理约束预测值为None，跳过保存数据: nn_pred={nn_pred}, physics_pred={physics_pred}")
            return
        
        # 1. 写入当前时间点的记录（实际CE值和精度留空）
        current_record = CepredData(
            ly1=format_float(feature_data.get('ly1')),
            ly2=format_float(feature_data.get('ly2')),
            l8211=format_float(feature_data.get('l8211')),
            l8212=format_float(feature_data.get('l8212')),
            co1=format_float(feature_data.get('co1')),
            co2=format_float(feature_data.get('co2')),
            l8321=format_float(feature_data.get('l8321')),
            l8322=format_float(feature_data.get('l8322')),
            amh=format_float(feature_data.get('amh')),
            nn_pred=format_float(nn_pred),
            physics_pred=format_float(physics_pred),
            hybrid_pred=format_float(hybrid_pred) if hybrid_pred is not None else None,
            actual_ce=None,  # 暂时留空，稍后处理12小时延时
            nn_accuracy=None,  # 精度暂时留空，稍后处理12小时延时
            physics_accuracy=None,  # 精度暂时留空，稍后处理12小时延时
            hybrid_accuracy=None,  # 混合预测精度暂时留空
            create_time=datetime.datetime.now(),
            target_time=target_time
        )

        # 2. 计算12小时前的时间点（对应当前实际CE值）
        ce_actual_time = target_time - datetime.timedelta(hours=12)

        # 3. 检查12小时前的记录是否存在
        with Session(engine) as session:
            # 先保存当前记录
            session.add(current_record)

            # 查找10小时前的记录
            statement = select(CepredData).where(
                CepredData.target_time == ce_actual_time
            )
            existing_record = session.exec(statement).first()

            # 如果存在则更新实际CE值和计算实际精度
            if existing_record:
                existing_record.actual_ce = format_float(actual_ce) if actual_ce is not None else None

                # 只有当存在实际Ce值时才计算精度
                if actual_ce is not None:
                    # 计算神经网络预测精度
                    if existing_record.nn_pred is not None:
                        try:
                            pred_ce = float(existing_record.nn_pred)
                            diff = abs(pred_ce - actual_ce)
                            accuracy = (1 - diff / actual_ce) * 100
                            existing_record.nn_accuracy = format_float(accuracy)
                            print(f"计算神经网络实际精度: 预测Ce={pred_ce}, 实际Ce={actual_ce}, 精度={accuracy:.2f}%")
                        except (ValueError, ZeroDivisionError) as e:
                            print(f"计算神经网络实际精度时出错: {str(e)}")
                            existing_record.nn_accuracy = None
                    else:
                        existing_record.nn_accuracy = None
                    
                    # 计算物理约束预测精度
                    if existing_record.physics_pred is not None:
                        try:
                            pred_ce = float(existing_record.physics_pred)
                            diff = abs(pred_ce - actual_ce)
                            accuracy = (1 - diff / actual_ce) * 100
                            existing_record.physics_accuracy = format_float(accuracy)
                            print(f"计算物理约束实际精度: 预测Ce={pred_ce}, 实际Ce={actual_ce}, 精度={accuracy:.2f}%")
                        except (ValueError, ZeroDivisionError) as e:
                            print(f"计算物理约束实际精度时出错: {str(e)}")
                            existing_record.physics_accuracy = None
                    else:
                        existing_record.physics_accuracy = None
                    
                    # 计算混合预测精度
                    if existing_record.hybrid_pred is not None:
                        try:
                            pred_ce = float(existing_record.hybrid_pred)
                            diff = abs(pred_ce - actual_ce)
                            accuracy = (1 - diff / actual_ce) * 100
                            existing_record.hybrid_accuracy = format_float(accuracy)
                            print(f"计算混合预测实际精度: 预测Ce={pred_ce}, 实际Ce={actual_ce}, 精度={accuracy:.2f}%")
                        except (ValueError, ZeroDivisionError) as e:
                            print(f"计算混合预测实际精度时出错: {str(e)}")
                            existing_record.hybrid_accuracy = None
                    else:
                        existing_record.hybrid_accuracy = None
                else:
                    # 没有实际Ce值时不计算精度，保持为None
                    existing_record.nn_accuracy = None
                    existing_record.physics_accuracy = None
                    existing_record.hybrid_accuracy = None
                    print(f"无实际Ce值，跳过精度计算")
            # 如果不存在则创建新记录
            else:
                if actual_ce is not None:
                    ce_record = CepredData(
                        ly1="0",
                        ly2="0",
                        l8211="0",
                        l8212="0",
                        co1="0",
                        co2="0",
                        l8321="0",
                        l8322="0",
                        amh="0",
                        nn_pred="0",
                        physics_pred="0",
                        hybrid_pred=None,  # 新记录混合预测值暂时为None
                        actual_ce=format_float(actual_ce),
                        nn_accuracy=None,  # 新记录不计算精度
                        physics_accuracy=None,  # 新记录不计算精度
                        hybrid_accuracy=None,  # 新记录不计算精度
                        create_time=datetime.datetime.now(),
                        target_time=ce_actual_time
                    )
                    session.add(ce_record)
                    print(f"创建新记录 {ce_actual_time} 并写入实际CE值: {format_float(actual_ce)}")

            session.commit()
            print(f"预测结果已保存到cepred表，时间: {target_time}")

    except Exception as e:
        print(f"保存预测结果时出错: {str(e)}")


# 添加调用PINN模型进行预测的函数
def predict_ce_with_pinn(feature_data: Dict[str, float], target_time: datetime.datetime) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float], Optional[float], Optional[float]]:
    """使用PINN模型进行Ce预测"""
    try:
        # 设备配置
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 模型配置
        config_path = 'C:\\Users\\admin\\Desktop\\Cepred\\configCe.json'
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # 初始化模型
        model = CePINN(
            input_size=9,
            hidden_layers=[64, 32],
            output_size=1,
            activation="Tanh",
            calib_initial=config['calibration_parameters'],
            fixed_params=config['fixed_parameters']
        ).to(device)
        
        # 加载检查点
        checkpoint_dir = config['training_parameters']['checkpoint_dir']
        best_checkpoint_path = os.path.join(checkpoint_dir, 'best_checkpoint.pth')
        old_checkpoint_path = os.path.join(checkpoint_dir, 'old_best_checkpoint.pth')
        
        # 检测并选择检查点文件
        if os.path.exists(best_checkpoint_path):
            checkpoint_path = best_checkpoint_path
        elif os.path.exists(old_checkpoint_path):
            checkpoint_path = old_checkpoint_path
        else:
            raise FileNotFoundError(f"未找到任何检查点文件: {checkpoint_dir}")
        
        checkpoint = load_checkpoint(checkpoint_path, device)
        if checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            model.qm.data = checkpoint['qm'].to(device)
            model.Kl.data = checkpoint['Kl'].to(device)
            model.bl.data = checkpoint['bl'].to(device)
            print(f"\n模型加载成功: {checkpoint_path}")
        else:
            raise FileNotFoundError(f"无法加载检查点文件: {checkpoint_path}")
        
        # 准备输入数据
        input_features = [
            feature_data.get('co1', 0),
            feature_data.get('co2', 0),
            feature_data.get('amh', 0),
            feature_data.get('l8321', 0),
            feature_data.get('l8322', 0),
            feature_data.get('l8211', 0),
            feature_data.get('l8212', 0),
            feature_data.get('ly1', 0),
            feature_data.get('ly2', 0)
        ]
        
        # 转换为张量
        inputs = torch.tensor([input_features], dtype=torch.float32).to(device)
        
        # 神经网络预测
        model.eval()
        with torch.no_grad():
            nn_pred = model(inputs).item()
        
        # 物理约束预测
        with torch.no_grad():
            physics_pred = compute_physics(inputs, model).item()
        
        # 计算混合预测 
        hybrid_pred = None
        if nn_pred is not None and physics_pred is not None:
            # 从配置文件读取混合预测权重
            # data_weight = config['training_parameters'].get('data_weight', 0.7)
            # physics_weight = config['training_parameters'].get('physics_weight', 0.3)
            data_weight = 1
            physics_weight = 0
            hybrid_pred = data_weight * nn_pred + physics_weight * physics_pred
        
        print(f"神经网络预测结果: {nn_pred:.4f}")
        print(f"物理约束预测结果: {physics_pred:.4f}")
        print(f"混合预测结果: {hybrid_pred:.4f}" if hybrid_pred is not None else "混合预测结果: None")
        
        return nn_pred, physics_pred, hybrid_pred, None, None, None  # 返回三个预测值，后面三个暂时为None
    
    except Exception as e:
        print(f"使用PINN模型进行预测时出错: {str(e)}")
        return None, None, None, None, None, None

def clear_prediction_table() -> None:
    """清空cepred表并重置自增主键"""
    try:
        with Session(engine) as session:
            # 1. 删除所有记录
            statement = delete(CepredData)
            result = session.exec(statement)
            num_deleted = result.rowcount
            session.commit()
            print(f"已清空cepred表 删除 {num_deleted} 条记录")

            # 2. 重置自增计数器
            reset_statement = text("ALTER TABLE cepred AUTO_INCREMENT = 1")
            session.execute(reset_statement)
            session.commit()
            print("已重置自增主键计数器")
    except Exception as e:
        print(f"清空表失败: {str(e)}")


if __name__ == '__main__':
    # 创建cepred表
    create_cepred_table()
    
    # 清空cepred表
    clear_prediction_table()
    
    # 设定初始时间和循环参数
    specified_time_str = "10-15 00:00"  # 可以根据需要修改此时间
    current_year = datetime.datetime.now().year
    full_time_str = f"{current_year}-{specified_time_str}"
    base_time = datetime.datetime.strptime(full_time_str, "%Y-%m-%d %H:%M")

    # 连续调试
    loop_count = 24 * 31  # 循环次数
    interval_seconds = 0  # 每次循环间隔秒数

    print(f"开始调试循环，共 {loop_count} 次，每次间隔 {interval_seconds} 秒")

    for i in range(loop_count):
        # 计算当前目标时间 (每次增加i小时)
        target_time = base_time + datetime.timedelta(hours=i)
        print(f"\n>>>>>> 第 {i + 1}/{loop_count} 次循环 <<<<<<")

        try:
            # 执行数据预处理
            feature_data, ce_value = process_for_target_time(target_time)
            
            # 调用PINN模型进行预测
            nn_pred, physics_pred, hybrid_pred, _, _, _ = predict_ce_with_pinn(feature_data, target_time)
            
            # 不在当前时间点计算精度，因为实际Ce值有10小时延时
            # 精度计算会在save_prediction_to_db函数中处理，当10小时前的记录被更新时计算
            nn_accuracy = None
            physics_accuracy = None
            
            # 保存预测结果到数据库
            save_prediction_to_db(feature_data, nn_pred, physics_pred, hybrid_pred, ce_value, nn_accuracy, physics_accuracy, target_time)
            
            # 打印最终结果
            print("\n===== 最终特征数据 =====")
            for field, value in feature_data.items():
                print(f"{field}: {format_float(value)}")
            print(f"CE值: {format_float(ce_value)}")
            print(f"神经网络预测: {format_float(nn_pred)}")
            print(f"物理约束预测: {format_float(physics_pred)}")
            print(f"混合预测: {format_float(hybrid_pred)}")
                       
            print('=' * 50)

        except Exception as e:
            print(f"处理过程中发生错误: {str(e)}")

        # 如果不是最后一次循环，则等待
        if i < loop_count - 1:
            print(f"等待 {interval_seconds} 秒后进行下一次循环...")
            time.sleep(interval_seconds)

    print("调试循环结束")
    
    # 预测完成后，读取并打印cepred表中的数据
    print("\n开始读取并打印cepred表中的数据...")
    db_data = get_all_cepred_data()
    print_cepred_data(db_data)