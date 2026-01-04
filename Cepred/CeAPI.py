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
from predAtrain import InverseProblemSolver
from sqlalchemy import text
import subprocess

# 导入数据同步模块
from data_sync import sync_training_data

# 导入updatedata模块来更新配置文件
try:
    from .updatedata import update_config_from_database,update_database_from_config
except ImportError:
    from updatedata import update_config_from_database,update_database_from_config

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

# 生成历史数据
def generate_historical_excel(target_time: datetime, output_dir: str = None, config_path: str = 'C:\\Users\\admin\\Desktop\\Cepred\\configCe.json') -> str:
    """
    生成历史数据的Excel文件
    参数:
        target_time (datetime): 目标时间
        output_dir (str): 输出目录路径
        config_path (str): 配置文件路径
    返回:
        str: 生成历史数据文件的路径
    """
    # 动态读取配置文件
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # 1. 确定时间范围
    history_days = config.get('data_processing_parameters', {}).get('history_days', 90)
    start_time = target_time - timedelta(days=history_days)
    end_time = target_time

    print(f"开始生成历史数据Excel文件，时间范围: {start_time} 至 {end_time}")

    # 2. 获取所有分钟级历史数据
    all_data = get_all_history_data(start_time, end_time)
    print(f"获取到总记录数: {len(all_data)}")

    # 3. 创建时间索引（每小时一个点）
    time_index = pd.date_range(start=start_time.replace(minute=0, second=0, microsecond=0),
                               end=end_time.replace(minute=0, second=0, microsecond=0),
                               freq='h')

    # 4. 创建空DataFrame
    df = pd.DataFrame(index=time_index)
    df.index.name = 'timestamp'

    # 5. 处理实时数据（小时级平均）
    process_real_time_data(df, all_data)

    # 6. 处理AMH数据（向前填充）
    process_amh_data(df, all_data)

    # 7. 处理手抄数据（按天分组）
    manual_data = process_manual_data(all_data)

    # 8. 应用修正并保存结果
    apply_corrections_and_save(df, manual_data, output_dir)

    return df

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

    # 按小时分组处理数据
    hourly_data = {}
    for data in all_data:
        if data.create_time is not None:
            hour_key = data.create_time.replace(minute=0, second=0, microsecond=0)
            if hour_key not in hourly_data:
                hourly_data[hour_key] = []
            hourly_data[hour_key].append(data)

    # 对每小时的数据计算平均值并应用832传感器修正
    for hour_key, hour_data_list in hourly_data.items():
        # 使用calculate_average_real_data函数计算平均值并应用修正
        avg_data = calculate_average_real_data(hour_data_list)
        
        # 将结果添加到DataFrame中
        for field in real_time_fields:
            col_name = f'{field}_avg'
            if col_name not in df.columns:
                df[col_name] = None
            df.at[hour_key, col_name] = avg_data.get(field)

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

def apply_corrections_and_save(df: pd.DataFrame,
                               manual_data: Dict[datetime.date, Dict[str, float]],
                               output_dir: str) -> None:
    """应用修正逻辑并保存为Excel，按照指定格式输出，并处理Ce的12小时延时"""
    # 准备修正列
    df['co1_corrected'] = df['co1_avg']
    df['co2_corrected'] = df['co2_avg']
    df['ce_corrected'] = df['ce_avg']  # 注意：这里是修正后的值，但我们会进一步处理延时

    # 添加手抄数据列（仅用于修正，不显示在最终输出中）
    df['third_b_cod'] = None
    df['third_a_cod'] = None
    df['end_water_cod'] = None

    # 应用修正逻辑
    for date_key, manual in manual_data.items():
        # 填充当天所有小时的手抄数据
        daily_mask = (df.index.date == date_key)

        if 'third_b_cod' in manual:
            df.loc[daily_mask, 'third_b_cod'] = manual['third_b_cod']
        if 'third_a_cod' in manual:
            df.loc[daily_mask, 'third_a_cod'] = manual['third_a_cod']
        if 'end_water_cod' in manual:
            df.loc[daily_mask, 'end_water_cod'] = manual['end_water_cod']

        # 应用修正
        for hour_idx in df[daily_mask].index:
            avg_data = {
                'co1': df.at[hour_idx, 'co1_avg'],
                'co2': df.at[hour_idx, 'co2_avg'],
                'ce': df.at[hour_idx, 'ce_avg']
            }

            # 处理可能的NaN值
            for key in avg_data:
                if pd.isna(avg_data[key]):
                    avg_data[key] = None

            corrected = apply_selective_correction(avg_data, manual)

            # 更新修正后的值
            if 'co1' in corrected:
                df.at[hour_idx, 'co1_corrected'] = corrected['co1']
            if 'co2' in corrected:
                df.at[hour_idx, 'co2_corrected'] = corrected['co2']
            if 'ce' in corrected:
                df.at[hour_idx, 'ce_corrected'] = corrected['ce']

    # 处理Ce的12小时延时
    # 创建Ce列，值设置为当前时间点的修正后值
    df['ce'] = df['ce_corrected'].copy()

    # 将Ce值整体向前移动12小时（延后处理）
    df['ce_shifted'] = df['ce'].shift(-12)

    # 将延后处理后的Ce值替换回原来的ce_corrected列
    df['ce_corrected'] = df['ce_shifted']

    # 删除不再需要的临时列
    df.drop(['ce', 'ce_shifted'], axis=1, inplace=True)

    # 将索引转换为列
    df = df.reset_index()
    df = df.rename(columns={'index': 'timestamp'})

    # 按照图片中的顺序定义输出列
    final_columns = {
        'timestamp': 'datatime',
        'l8321_avg': 'L8321',
        'l8322_avg': 'L8322',
        'l8211_avg': 'L8211',
        'l8212_avg': 'L8212',
        'ly1_avg': 'Ly1',
        'ly2_avg': 'Ly2',
        'amh': 'amh',
        'co1_corrected': 'Co1',
        'co2_corrected': 'Co2',
        'ce_corrected': 'Ce'  # 这里是延后12小时处理后的值
    }

    # 创建只包含所需列的新DataFrame
    df_to_export = df[list(final_columns.keys())].copy()

    # 重命名列,按照原始的数据排序
    df_to_export = df_to_export.rename(columns=final_columns)

    # 数据清理
    # 定义要检查的列（根据图片中的所有10个数据列）
    data_columns = ['L8321', 'L8322', 'L8211', 'L8212', 'Ly1', 'Ly2', 'amh', 'Co1', 'Co2', 'Ce']

    # 创建掩码：标记所有无效行（任何一列包含0、空值、负值或NaN）
    # 无效值包括：NaN（pandas中的NaN）、None（Python的None）、0、负数或空字符串
    invalid_mask = pd.Series(False, index=df_to_export.index)

    for col in data_columns:
        if col in df_to_export.columns:
            # 检查0和负值
            zero_or_negative = (df_to_export[col] <= 0) & (pd.notna(df_to_export[col]))

            # 检查NaN/None
            is_nan = df_to_export[col].isna()

            # 检查空值（如空字符串）
            is_empty = (df_to_export[col] == "") | (df_to_export[col].isnull())

            # 组合所有无效条件
            col_invalid = zero_or_negative | is_nan | is_empty

            # 添加到总掩码
            invalid_mask = invalid_mask | col_invalid

    # 删除包含任何无效值的行
    df_cleaned = df_to_export[~invalid_mask].copy()

    print(f"原始数据行数: {len(df_to_export)}，清理后保留行数: {len(df_cleaned)}")

    # 设置默认输出目录
    if output_dir is None:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        base_dir = os.path.dirname(current_dir)  # 回到src目录
        output_dir = os.path.join(base_dir, 'Cepred', 'Cedata')

    # 确保目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 保存Excel（使用清理后的数据）
    output_path = os.path.join(output_dir, "trainCedata.xlsx")

    # 用空字符串替换剩余的NaN值（处理时间戳列可能的空值）
    df_cleaned.fillna("", inplace=True)

    # 保存清理后的数据到Excel
    df_cleaned.to_excel(output_path, sheet_name='Sheet1', index=False)
    print(f"已清理并保存历史数据到: {output_path}")

    return output_path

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
            
            # 检查每个AMH值是否有效（不为空，且在2.5-150范围内）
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

    # 832传感器修正功能：如果只有l8321或l8322其中一个数据，将其值除以2作为两个池子的值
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

    tolerance = 0.3 # ±50%范围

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
            # 规则2：超过手抄数据的±50%就修正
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

class CeAmhPred(SQLModel, table=True):
    __tablename__ = "Ce_amh_pred"
    id: Optional[int] = Field(default=None, primary_key=True)
    target_time: datetime.datetime = Field(index=True)  # 预测目标时间
    l8321: Optional[float] = None
    l8322: Optional[float] = None
    l8211: Optional[float] = None
    l8212: Optional[float] = None
    ly1: Optional[float] = None
    ly2: Optional[float] = None
    amh: Optional[float] = None
    co1: Optional[float] = None
    co2: Optional[float] = None
    pred_l8321: Optional[float] = None  # 预测的8321加药量
    pred_l8322: Optional[float] = None
    pred_l8211: Optional[float] = None
    pred_l8212: Optional[float] = None
    pred_ce: Optional[float] = None      # 预测的CE值
    target_ce: Optional[float] = None    # 目标CE设定值
    accuracy_set: Optional[float] = None     # 预测精度（预测Ce vs 设定Ce）
    actual_ce: Optional[float] = None    # 实际CE值（有10小时延时）
    accuracy_actual: Optional[float] = None  # 实际精度（预测Ce vs 实际Ce）
    create_time: datetime.datetime = Field(default_factory=datetime.datetime.now)  # 记录创建时间

def save_to_prediction_table(
        target_time: datetime.datetime,
        feature_data: Dict[str, float],
        ce_actual: float,
        prediction_results: Dict[str, float]
) -> None:
    """将预处理数据和预测结果写入数据库，处理实际CE值的10小时延时"""
    try:
        # 1. 写入当前时间点的记录（实际CE值留空）
        current_record = CeAmhPred(
            target_time=target_time,
            l8321=float(format_float(feature_data.get("l8321"))) if feature_data.get("l8321") is not None else None,
            l8322=float(format_float(feature_data.get("l8322"))) if feature_data.get("l8322") is not None else None,
            l8211=float(format_float(feature_data.get("l8211"))) if feature_data.get("l8211") is not None else None,
            l8212=float(format_float(feature_data.get("l8212"))) if feature_data.get("l8212") is not None else None,
            ly1=float(format_float(feature_data.get("ly1"))) if feature_data.get("ly1") is not None else None,
            ly2=float(format_float(feature_data.get("ly2"))) if feature_data.get("ly2") is not None else None,
            amh=float(format_float(feature_data.get("amh"))) if feature_data.get("amh") is not None else None,
            co1=float(format_float(feature_data.get("co1"))) if feature_data.get("co1") is not None else None,
            co2=float(format_float(feature_data.get("co2"))) if feature_data.get("co2") is not None else None,
            pred_l8321=float(format_float(prediction_results.get("L8321"))) if prediction_results.get("L8321") is not None else None,
            pred_l8322=float(format_float(prediction_results.get("L8322"))) if prediction_results.get("L8322") is not None else None,
            pred_l8211=float(format_float(prediction_results.get("L8211"))) if prediction_results.get("L8211") is not None else None,
            pred_l8212=float(format_float(prediction_results.get("L8212"))) if prediction_results.get("L8212") is not None else None,
            pred_ce=float(format_float(prediction_results.get("mixed_Ce"))) if prediction_results.get("mixed_Ce") is not None else None,
            target_ce=float(format_float(prediction_results.get("target_ce"))) if prediction_results.get("target_ce") is not None else None,
            accuracy_set=float(format_float(prediction_results.get("accuracy"))) if prediction_results.get("accuracy") is not None else None  # 保存预测精度
        )

        # 2. 计算12小时前的时间点（对应当前实际CE值）
        ce_actual_time = target_time - datetime.timedelta(hours=12)

        # 3. 检查10小时前的记录是否存在
        with Session(engine) as session:
            # 先保存当前记录
            session.add(current_record)

            # 查找10小时前的记录
            statement = select(CeAmhPred).where(
                CeAmhPred.target_time == ce_actual_time
            )
            existing_record = session.exec(statement).first()

            # 如果存在则更新实际CE值和计算实际精度
            if existing_record:
                existing_record.actual_ce = float(format_float(ce_actual)) if ce_actual is not None else None

                # 如果存在预测Ce值，则计算实际精度
                if existing_record.pred_ce is not None and ce_actual is not None:
                    # 计算实际精度：(1 - |预测Ce - 实际Ce|/实际Ce) * 100%
                    diff = abs(existing_record.pred_ce - ce_actual)
                    accuracy = (1 - diff / ce_actual) * 100
                    existing_record.accuracy_actual = float(format_float(accuracy))
                    print(f"计算实际精度: 预测Ce={existing_record.pred_ce}, 实际Ce={ce_actual}, 精度={accuracy:.2f}%")
                else:
                    print(f"无法计算实际精度: 预测Ce={existing_record.pred_ce}, 实际Ce={ce_actual}")

            # 如果不存在则创建新记录
            else:
                ce_record = CeAmhPred(
                    target_time=ce_actual_time,
                    actual_ce=float(format_float(ce_actual)) if ce_actual is not None else None
                )
                session.add(ce_record)
                print(f"创建新记录 {ce_actual_time} 并写入实际CE值: {format_float(ce_actual) if ce_actual is not None else 'None'}")

            session.commit()

        print("数据已成功写入Ce_amh_pred表")

    except Exception as e:
        print(f"写入数据库失败: {str(e)}")
        # 可选：添加重试或日志记录逻辑

def clear_prediction_table() -> None:
    """清空Ce_amh_pred表并重置自增主键"""
    try:
        with Session(engine) as session:
            # 1. 删除所有记录
            statement = delete(CeAmhPred)
            result = session.exec(statement)
            num_deleted = result.rowcount
            session.commit()
            print(f"已清空Ce_amh_pred表 删除 {num_deleted} 条记录")

            # 2. 重置自增计数器
            reset_statement = text("ALTER TABLE Ce_amh_pred AUTO_INCREMENT = 1")
            session.execute(reset_statement)
            session.commit()
            print("已重置自增主键计数器")
    except Exception as e:
        print(f"清空表失败: {str(e)}")

def create_prediction_table():
    try:
        # 创建表（如果不存在）
        SQLModel.metadata.create_all(engine)
        print("表创建成功或已存在")
    except Exception as e:
        print(f"创建表失败: {str(e)}")

def start_training_process():
    """独立的训练进程启动方法（避免跨模块访问问题）"""
    # 获取当前脚本所在目录
    currentCe_dir = os.path.dirname(os.path.abspath(__file__))
    script_path = os.path.join(currentCe_dir, "trainCe.py")  # 根据实际路径调整
    cmd = ["python", script_path]

    # 跨平台处理
    if os.name == 'nt':  # Windows系统
        training_process = subprocess.Popen(
            cmd,
            creationflags=subprocess.CREATE_NEW_CONSOLE
        )
    else:  # Linux/Mac系统
        training_process = subprocess.Popen(cmd)

    print(f"训练进程已启动（PID: {training_process.pid}）")
    return training_process

def monitor_training_process(training_process):
    """监控训练进程状态并在训练完成后更新配置文件"""
    # 如果没有进行训练，则不启用监控
    if training_process is None:
        return None
        
    while True:
        return_code = training_process.poll()
        if return_code is not None:  # 训练已完成
            print("训练进程已完成")
            
            # 记录训练结束时间
            training_end_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # 重新读取配置文件，确保获取最新的配置
            with open('C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', 'r') as f:
                config = json.load(f)
            
            config['training_end_time'] = training_end_time
            
            # 更新模型版本号
            model_version = config.get('model_version')
            model_version = round(model_version + 0.1, 1)  # 限制为1位小数
            config['model_version'] = model_version
            
            # 将版本号和结束时间写入配置
            with open('C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', 'w') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            print(f"训练结束时间已记录: {training_end_time}")
            print(f"模型版本已更新至: {model_version}")
            print("配置文件已更新")
            
            # 训练完成后执行数据同步
            print("开始执行训练数据同步...")
            try:
                sync_success = sync_training_data()
                if sync_success:
                    print("训练数据同步成功完成")
                else:
                    print("训练数据同步失败")
            except Exception as e:
                print(f"执行数据同步时发生错误: {e}")
            
            return None  # 返回None表示训练已完成
        else:
            print("训练进程运行中...")
        time.sleep(500)  # 每5分钟检查一次训练状态

# # 调用数据处理、预测、自训练功能
# if __name__ == '__main__':
#     # 创建保存数据的表
#     create_prediction_table()

#     # 调试模式：是否使用时间偏移
#     DEBUG_MODE = False  # True(调试) or False（实际运行）
#     TIME_OFFSET_DAYS = 10  # 调试时使用的时间偏移

#     # 精度检测参数
#     eval_interval = 240  # 至少n次预测后进行精度评估
#     training_active = False  # 训练状态标志
#     training_process = None  # 训练进程
#     hour_count = 0  # 运行小时计数器

#     print("API服务已启动，每小时整点运行一次...")

#     # 主循环
#     while True:
#         # 获取当前时间
#         now = datetime.datetime.now() # 启动程序的时间，比如15：21启动，程序会等到16：00处理计算15：00-15：59的数据，输出的数据行时间为16：00，意思为针对16点给出的预测数据
#         current_hour = now.replace(minute=0, second=0, microsecond=0) # 启动程序的整点时间
#         next_hour = current_hour + datetime.timedelta(hours=1) # 程序实际上运行的时间,下一个整点小时
#         target_time = next_hour
        
#         # 如果是调试模式，使用时间偏移
#         if DEBUG_MODE:
#             target_time = next_hour - datetime.timedelta(days=TIME_OFFSET_DAYS)
#             print(f"调试模式：使用偏移时间 {target_time } (实际时间: {next_hour })")
#         else:
#             print(f"运行模式：预测时间 {target_time }")
            
#         # 计算等待时间（到下一个整点小时运行）
#         wait_seconds = (next_hour - now).total_seconds()

#         if wait_seconds > 0:
#             print(f"等待 {wait_seconds:.0f} 秒直到下一小时 ({next_hour.strftime('%Y-%m-%d %H:%M')})...")
#             time.sleep(wait_seconds)

#         try:
#             # 更新配置文件
#             update_config_from_database()
#             update_database_from_config()
#             # 创建新的solver实例，确保读取最新配置
#             solver = InverseProblemSolver(
#                 config_path='configCe.json',
#                 history_data_path='Cedata\\trainCedata.xlsx'
#             )

#             # 从solver获取目标精度
#             accuracy_threshold = solver.target_accuracy
#             print(f"\n===== 开始第 {hour_count + 1} 次运行 =====")
#             print(f"目标时间: {target_time.strftime('%Y-%m-%d %H:%M')}")

#             print(f"当前目标精度: {accuracy_threshold}%")

#             # 调用封装好的处理函数
#             feature_data, ce_value = process_for_target_time(target_time)

#             # 打印最终结果
#             print("\n===== 最终特征数据 =====")
#             for field, value in feature_data.items():
#                 print(f"{field}: {format_float(value)}")
#             print(f"CE值: {format_float(ce_value)}")
#             print('=' * 50)

#             # 准备预测输入数据
#             prediction_input = {
#                 'Co1': float(feature_data['co1']),
#                 'Co2': float(feature_data['co2']),
#                 'amh': float(feature_data['amh']),
#                 'Ly1': float(feature_data['ly1']),
#                 'Ly2': float(feature_data['ly2'])
#             }

#             # 调用预测函数
#             prediction_results = solver.predict_from_dict(prediction_input)

#             # 写入数据库
#             save_to_prediction_table(
#                 target_time=target_time,
#                 feature_data=feature_data,
#                 ce_actual=ce_value,
#                 prediction_results=prediction_results
#             )

#             # 精度评估
#             if not training_active:  # 只在没有训练任务时进行精度评估
#                 print("===== 精度评估 =====")

#                 # 从数据库获取最近12+eval_interval条记录，过滤出有效的实际精度值
#                 valid_accuracies = []
#                 with Session(engine) as session:
#                     # 获取最近的12+eval_interval条记录（按时间倒序）
#                     statement = select(CeAmhPred.accuracy_actual).order_by(CeAmhPred.target_time.desc()).limit(eval_interval + 12)
#                     results = session.exec(statement).all()

#                     # 过滤掉空值，保留eval_interval个有效值
#                     valid_accuracies = [acc for acc in results if acc is not None][:eval_interval]
#                     times = len(valid_accuracies)

#                 # 计算平均精度
#                 if valid_accuracies and times >= eval_interval:
#                     avg_accuracy = sum(valid_accuracies) / len(valid_accuracies)
#                     print(f"最近{len(valid_accuracies)}条有效记录的实际精度平均值: {avg_accuracy:.2f}%")

#                     # 检查平均精度是否低于阈值
#                     if avg_accuracy < accuracy_threshold:
#                         print(f"\n!!! 平均精度不足 ({avg_accuracy:.2f}% < {accuracy_threshold}%)，启动训练进程 !!!")

#                         # 1. 生成新的历史数据作为训练集
#                         print("生成新的历史数据作为训练集...")
#                         try:
#                             historical_data_path = generate_historical_excel(
#                                 target_time=target_time,
#                                 config_path='C:\\Users\\admin\\Desktop\\Cepred\\configCe.json'
#                             )
#                             # print(f"已生成新的历史数据: {historical_data_path}")
#                         except Exception as e:
#                             print(f"生成历史数据失败: {e}")

#                         # 2. 重命名检查点（避免覆盖原模型）
#                         solver.rename_checkpoints()

#                         # 3. 启动后台训练进程
#                         # 记录训练开始时间
#                         training_start_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        
#                         # 重新读取配置文件，确保获取最新的配置
#                         with open('C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', 'r') as f:
#                             config = json.load(f)
                        
#                         config['training_start_time'] = training_start_time
#                         with open('C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', 'w') as f:
#                             json.dump(config, f, indent=2, ensure_ascii=False)
#                         print(f"训练开始时间已记录: {training_start_time}")
                        
#                         training_process = start_training_process()
#                         training_active = True  # 设置训练状态标志
                        
#                         # 启动训练状态监控
#                         training_process = monitor_training_process(training_process)
#                         training_active = False  # 训练完成后重置训练状态标志
#                     else:
#                         print(f"平均精度达标 ({avg_accuracy:.2f}% >= {accuracy_threshold}%)，无需训练")
#                 else:
#                     print(f"有效精度记录不足 （现有{len(valid_accuracies)}条），无法评估")

#             hour_count += 1  # 增加小时计数器

#         except Exception as e:
#             print(f"处理过程中发生严重错误: {str(e)}")
#             print("等待1分钟后重试...")
#             time.sleep(300)  # 等待5分钟后重试

#         # 每小时运行间隔
#         print(f"本次运行完成，等待下一小时...")
#         print(f"{'=' * 50}\n")


# 调用数据处理、预测、自训练功能
if __name__ == '__main__':
    # 创建保存数据的表
    create_prediction_table()

    # 调试模式：是否使用时间偏移
    DEBUG_MODE = False  # True(调试) or False（实际运行）
    TIME_OFFSET_DAYS = 10  # 调试时使用的时间偏移

    # 精度检测参数
    eval_interval = 240  # 至少n次预测后进行精度评估
    training_active = False  # 训练状态标志
    training_process = None  # 训练进程
    hour_count = 0  # 运行小时计数器

    print("CeAPI单次运行模式已启动...")

    # 使用指定时间作为目标时间，例如设置为2025-12-12 8:08
    # 则process_for_target_time会自动获取前一个完整小时(7:00:00-7:59:59)的数据
    target_time = datetime.datetime(2025, 12, 11, 8, 8)  # 格式：年, 月, 日, 时, 分
    print(f"使用指定时间：{target_time}")

    try:
        # 更新配置文件
        update_config_from_database()
        update_database_from_config()
        # 创建新的solver实例，确保读取最新配置
        solver = InverseProblemSolver(
            config_path='configCe.json',
            history_data_path='Cedata\\trainCedata.xlsx'
        )

        # 从solver获取目标精度
        accuracy_threshold = solver.target_accuracy
        print(f"\n===== 开始第 {hour_count + 1} 次运行 =====")
        print(f"目标时间: {target_time.strftime('%Y-%m-%d %H:%M')}")

        print(f"当前目标精度: {accuracy_threshold}%")

        # 调用封装好的处理函数
        feature_data, ce_value = process_for_target_time(target_time)

        # 打印最终结果
        print("\n===== 最终特征数据 =====")
        for field, value in feature_data.items():
            print(f"{field}: {format_float(value)}")
        print(f"CE值: {format_float(ce_value)}")
        print('=' * 50)

        # 准备预测输入数据
        prediction_input = {
            'Co1': float(feature_data['co1']),
            'Co2': float(feature_data['co2']),
            'amh': float(feature_data['amh']),
            'Ly1': float(feature_data['ly1']),
            'Ly2': float(feature_data['ly2'])
        }

        # 调用预测函数
        prediction_results = solver.predict_from_dict(prediction_input)

        # 写入数据库
        save_to_prediction_table(
            target_time=target_time,
            feature_data=feature_data,
            ce_actual=ce_value,
            prediction_results=prediction_results
        )

        # 精度评估
        if not training_active:  # 只在没有训练任务时进行精度评估
            print("===== 精度评估 =====")

            # 从数据库获取最近12+eval_interval条记录，过滤出有效的实际精度值
            valid_accuracies = []
            with Session(engine) as session:
                # 获取最近的12+eval_interval条记录（按时间倒序）
                statement = select(CeAmhPred.accuracy_actual).order_by(CeAmhPred.target_time.desc()).limit(eval_interval + 12)
                results = session.exec(statement).all()

                # 过滤掉空值，保留eval_interval个有效值
                valid_accuracies = [acc for acc in results if acc is not None][:eval_interval]
                times = len(valid_accuracies)

            # 计算平均精度
            if valid_accuracies and times >= eval_interval:
                avg_accuracy = sum(valid_accuracies) / len(valid_accuracies)
                print(f"最近{len(valid_accuracies)}条有效记录的实际精度平均值: {avg_accuracy:.2f}%")

                # 检查平均精度是否低于阈值
                if avg_accuracy < accuracy_threshold:
                    print(f"\n!!! 平均精度不足 ({avg_accuracy:.2f}% < {accuracy_threshold}%)，启动训练进程 !!!")

                    # 1. 生成新的历史数据作为训练集
                    print("生成新的历史数据作为训练集...")
                    try:
                        historical_data_path = generate_historical_excel(
                            target_time=target_time,
                            config_path='C:\\Users\\admin\\Desktop\\Cepred\\configCe.json'
                        )
                        # print(f"已生成新的历史数据: {historical_data_path}")
                    except Exception as e:
                        print(f"生成历史数据失败: {e}")

                    # 2. 重命名检查点（避免覆盖原模型）
                    solver.rename_checkpoints()

                    # 3. 启动后台训练进程
                    # 记录训练开始时间
                    training_start_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    
                    # 重新读取配置文件，确保获取最新的配置
                    with open('C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', 'r') as f:
                        config = json.load(f)
                    
                    config['training_start_time'] = training_start_time
                    with open('C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', 'w') as f:
                        json.dump(config, f, indent=2, ensure_ascii=False)
                    print(f"训练开始时间已记录: {training_start_time}")
                    
                    training_process = start_training_process()
                    training_active = True  # 设置训练状态标志
                    
                    # 启动训练状态监控
                    training_process = monitor_training_process(training_process)
                    training_active = False  # 训练完成后重置训练状态标志
                else:
                    print(f"平均精度达标 ({avg_accuracy:.2f}% >= {accuracy_threshold}%)，无需训练")
            else:
                print(f"有效精度记录不足 （现有{len(valid_accuracies)}条），无法评估")

        hour_count += 1  # 增加小时计数器

    except Exception as e:
        print(f"处理过程中发生严重错误: {str(e)}")
        print("程序将退出...")

    # 运行完成
    print(f"本次运行完成！")
    print(f"{'=' * 50}")