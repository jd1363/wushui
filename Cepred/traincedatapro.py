#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立的历史数据处理脚本
用于生成训练所需的历史数据Excel文件
"""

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

# 读取配置文件
with open('C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', 'r') as f:
    config = json.load(f)

DATABASE_URL = "mysql+pymysql://root:k8gYzk8P4Fly6H3j@127.0.0.1:3306/bimonitor" # 本地连接（在服务器上用这个）
# DATABASE_URL = "mysql+pymysql://hldz:M58L4Bu8OpDhvJCEz@rm-2ze6uzs23236p0amwgo.mysql.rds.aliyuncs.com:3306/bimonitor" # 远程连接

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
    """处理AMH数据，向前填充，并添加范围检查和回溯逻辑"""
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
                     corrected_data['co2'] = manual_valu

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

    # 打印处理后的结果
    #print(f"apply_selective_correction处理后的结果:")
    #print(f"  corrected_data: {corrected_data}")
    
    return corrected_data

def apply_corrections_and_save(df: pd.DataFrame,
                               manual_data: Dict[datetime.date, Dict[str, float]],
                               output_dir: str) -> str:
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
            
            # 打印修正后的数据内容
            #print(f"修正后的数据内容: {corrected}")

            # 更新修正后的值
            if 'co1' in corrected:
                df.at[hour_idx, 'co1_corrected'] = corrected['co1']
            if 'co2' in corrected:
                df.at[hour_idx, 'co2_corrected'] = corrected['co2']
            if 'ce' in corrected:
                df.at[hour_idx, 'ce_corrected'] = corrected['ce']

    # ##################################################################
    # 新增修正功能：将Co1和Co2都乘以0.5（如果不需要这个修正，可以随时注释）
    #df['co1_corrected'] = df['co1_corrected'] * 0.5
    #df['co2_corrected'] = df['co2_corrected'] * 0.5
    # ##################################################################

    # 处理Ce的12小时延时
    # 创建Ce列，值设置为当前时间点的修正后值（我们稍后会进行延时处理）
    df['ce'] = df['ce_corrected'].copy()

    # 将Ce值整体向前移动10小时（延后处理）
    # shift(-10)表示将Ce值向前移动10行（即延后10小时）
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


def generate_historical_excel(target_time: datetime, output_dir: str = None) -> str:
    """
    生成历史数据的Excel文件
    参数:
        target_time (datetime): 目标时间(结束时间)
        output_dir (str): 输出目录路径
    返回:
        str: 生成的Excel文件路径
    """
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
    output_path = apply_corrections_and_save(df, manual_data, output_dir)

    return output_path


if __name__ == "__main__":
    """主函数，用于按设定时间生成历史数据文件"""
    # 设定初始时间
    specified_time_str = "11-29 00:00"  # 可以根据需要修改这个时间
    current_year = datetime.datetime.now().year
    full_time_str = f"{current_year}-{specified_time_str}"
    target_time = datetime.datetime.strptime(full_time_str, "%Y-%m-%d %H:%M")
    
    # 生成历史数据Excel文件
    output_path = generate_historical_excel(target_time)
    
    print(f"历史数据文件已生成: {output_path}")