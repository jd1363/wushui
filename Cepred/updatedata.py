#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双向参数更新程序
功能：
1. 从数据库读取好氧池出水COD、数据选择窗口、准确率三个参数并更新到configCe.json
2. 从configCe.json读取模型版本、训练开始时间和结束时间并更新到数据库相应表中
"""

import json
import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float
from sqlalchemy.orm import sessionmaker, declarative_base

# 数据库连接信息
DATABASE_URL = "mysql+pymysql://root:k8gYzk8P4Fly6H3j@127.0.0.1:3306/bimonitor" # 本地连接（在服务器上用这个）
# DATABASE_URL = "mysql+pymysql://hldz:M58L4Bu8OpDhvJCEz@rm-2ze6uzs23236p0amwgo.mysql.rds.aliyuncs.com:3306/bimonitor" # 远程连接

# 创建数据库引擎
engine = create_engine(
    DATABASE_URL,
    pool_size=5,
    max_overflow=10,
    pool_recycle=3600
)

# 创建会话
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# 创建基类
Base = declarative_base()

# 定义模型基础信息表
class CeModelBaseInfo(Base):
    __tablename__ = "ce_model_base_info"
    
    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String(255))  # 模型名称
    model_version = Column(String(50))  # 模型版本
    version_describe = Column(String(500))  # 版本描述
    update_time = Column(DateTime)  # 更新时间

# 定义参数率定表
class CeParameterCalibration(Base):
    __tablename__ = "ce_parameter_calibration"
    
    id = Column(Integer, primary_key=True, index=True)
    update_time = Column(DateTime)  # 参数率定时间
    update_method = Column(String(10))  # 参数率定方式 01-手动率定 02-自动率定

# 定义模型边界表
class CeModelBorder(Base):
    __tablename__ = "ce_model_border"
    
    id = Column(Integer, primary_key=True, index=True)
    cscod_val = Column(Float)  # 进水COD浓度(mg/L)
    csxjd_val = Column(Float)  # 好氧池出水COD(mg/L)
    hycph_val = Column(Float)  # 进水氨氮浓度(mg/L)
    lhcph_val = Column(Float)  # 生化池出水氨氮(mg/L)

# 定义手动更新表
class CeManual(Base):
    __tablename__ = "ce_manual"
    
    id = Column(Integer, primary_key=True, index=True)
    start_time = Column(DateTime)  # 算法更新起始时间
    end_time = Column(DateTime)  # 算法更新截止时间
    basic_error_rate = Column(Float)  # 基础误差率
    improve_methods = Column(String(10))  # 多尺度提升方法 01-下采样率 02-其他方法

# 定义自动更新表
class CeAuto(Base):
    __tablename__ = "ce_auto"
    
    id = Column(Integer, primary_key=True, index=True)
    accuracy = Column(Float)  # 准确率
    basic_error_rate = Column(Float)  # 基础误差率
    improve_methods = Column(String(10))  # 多尺度提升方法 01-下采样率 02-其他方法
    ce_windows = Column(String(50))  # 数据选择窗口

# 配置文件路径
CONFIG_FILE_PATH = "C:\\Users\\admin\\Desktop\\Cepred\\configCe.json"


def load_config():
    """加载配置文件"""
    try:
        with open(CONFIG_FILE_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"加载配置文件时出错: {e}")
        return None


def save_config(config):
    """保存配置文件"""
    try:
        with open(CONFIG_FILE_PATH, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=4)
        return True
    except Exception as e:
        print(f"保存配置文件时出错: {e}")
        return False


def update_config_from_database():
    """从数据库读取参数并更新配置文件"""
    print("正在从数据库读取参数并更新配置文件...")
    
    db = SessionLocal()
    try:
        config = load_config()
        if not config:
            return False
            
        # 读取好氧池出水COD(mg/L)并更新到fixed_ce_value
        border_record = db.query(CeModelBorder).first()
        if border_record and border_record.csxjd_val is not None:
            config['inverse_problem_parameters']['fixed_ce_value'] = border_record.csxjd_val
            print(f"已更新fixed_ce_value: {border_record.csxjd_val}")
        
        # 读取数据选择窗口并更新到history_days
        auto_record = db.query(CeAuto).first()
        if auto_record and auto_record.ce_windows is not None:
            config['data_processing_parameters']['history_days'] = int(auto_record.ce_windows)
            print(f"已更新history_days: {auto_record.ce_windows}")
        
        # 读取准确率并更新到target_accuracy
        if auto_record and auto_record.accuracy is not None:
            config['inverse_problem_parameters']['target_accuracy'] = auto_record.accuracy
            print(f"已更新target_accuracy: {auto_record.accuracy}")
        
        # 保存配置文件
        if save_config(config):
            print("配置文件更新成功！")
            return True
        else:
            print("配置文件保存失败！")
            return False
            
    except Exception as e:
        print(f"从数据库更新配置文件时出错: {e}")
        return False
    finally:
        db.close()


def update_database_from_config():
    """从配置文件读取参数并更新数据库"""
    print("正在从配置文件读取参数并更新数据库...")
    
    db = SessionLocal()
    try:
        config = load_config()
        if not config:
            return False
            
        # 获取配置参数
        model_version = config.get('model_version')
        training_start_time = config.get('training_start_time')
        training_end_time = config.get('training_end_time')
        
        # 转换时间格式
        start_time = None
        end_time = None
        if training_start_time:
            try:
                start_time = datetime.strptime(training_start_time, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                print(f"训练开始时间格式不正确: {training_start_time}")
        if training_end_time:
            try:
                end_time = datetime.strptime(training_end_time, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                print(f"训练结束时间格式不正确: {training_end_time}")
        
        # 更新模型基础信息表
        model_base_record = db.query(CeModelBaseInfo).first()
        if model_base_record:
            model_base_record.model_version = str(model_version)
            # 如果有更新时间，也更新它
            if end_time:
                model_base_record.update_time = end_time
        else:
            # 如果没有记录，则创建新记录
            new_model_base_record = CeModelBaseInfo(
                model_name="出水COD模型",
                model_version=str(model_version),
                version_describe="本模型融合Langmuir方程与LSTM模型，适用于活性炭吸附过程的数据预测",
                update_time=end_time
            )
            db.add(new_model_base_record)
        
        # 更新手动更新表（算法更新起始时间和截止时间）
        manual_record = db.query(CeManual).first()
        if manual_record:
            manual_record.start_time = start_time
            manual_record.end_time = end_time
        else:
            # 如果没有记录，则创建新记录
            new_manual_record = CeManual(
                start_time=start_time,
                end_time=end_time,
                basic_error_rate=None,
                improve_methods=None
            )
            db.add(new_manual_record)
        
        # 更新参数率定表（参数率定时间）
        calibration_record = db.query(CeParameterCalibration).first()
        if calibration_record:
            calibration_record.update_time = end_time
        else:
            # 如果没有记录，则创建新记录
            new_calibration_record = CeParameterCalibration(
                update_time=end_time,
                update_method="02"  # 自动率定
            )
            db.add(new_calibration_record)
        
        db.commit()
        print("数据库更新成功！")
        return True
        
    except Exception as e:
        print(f"从配置文件更新数据库时出错: {e}")
        db.rollback()
        return False
    finally:
        db.close()


def main():
    """主函数"""
    print("=" * 50)
    print("双向参数更新程序")
    print("=" * 50)
    
    # 从数据库读取参数并更新配置文件
    success1 = update_config_from_database()
    
    print("-" * 30)
    
    # 从配置文件读取参数并更新数据库
    success2 = update_database_from_config()
    
    print("-" * 30)
    if success1 and success2:
        print("双向参数更新完成！")
    else:
        print("参数更新过程中出现错误，请检查日志。")


if __name__ == "__main__":
    main()