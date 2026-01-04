"""
读取模型信息数据库表的程序
用于从数据库中读取模型基础信息、参数率定、模型边界、手动更新和自动更新等表的数据并打印
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy import Column, Integer, String, DateTime, Float
import json
import os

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
    version_describe = Column(String(500))  # 模型描述
    model_running = Column(Integer)  # 运行状态 0-停止运行 1-正在运行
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
    
    @classmethod
    def check_and_insert_empty_record(cls, db):
        """
        检查表中是否存在记录，如果不存在则插入一条空记录
        """
        try:
            # 检查是否已存在记录
            existing_record = db.query(cls).first()
            if not existing_record:
                # 创建空记录
                empty_record = cls(
                    accuracy=None,
                    basic_error_rate=None,
                    improve_methods=None,
                    ce_windows=None
                )
                db.add(empty_record)
                db.commit()
                print("已向ce_auto表插入一条空记录")
                return True
            return False
        except Exception as e:
            print(f"检查或插入ce_auto表记录时出错: {e}")
            db.rollback()
            return False

# 获取数据库会话
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# 读取模型基础信息表数据
def get_ce_model_base_info(limit: int = 100):
    db = SessionLocal()
    try:
        results = db.query(CeModelBaseInfo).order_by(CeModelBaseInfo.update_time.desc()).limit(limit).all()
        return results
    except Exception as e:
        print(f"读取ce_model_base_info表数据时出错: {e}")
        return []
    finally:
        db.close()

# 读取参数率定表数据
def get_ce_parameter_calibration(limit: int = 100):
    db = SessionLocal()
    try:
        results = db.query(CeParameterCalibration).order_by(CeParameterCalibration.update_time.desc()).limit(limit).all()
        return results
    except Exception as e:
        print(f"读取ce_parameter_calibration表数据时出错: {e}")
        return []
    finally:
        db.close()

# 读取模型边界表数据
def get_ce_model_border(limit: int = 100):
    db = SessionLocal()
    try:
        results = db.query(CeModelBorder).order_by(CeModelBorder.id.desc()).limit(limit).all()
        return results
    except Exception as e:
        print(f"读取ce_model_border表数据时出错: {e}")
        return []
    finally:
        db.close()

# 读取手动更新表数据
def get_ce_manual(limit: int = 100):
    db = SessionLocal()
    try:
        results = db.query(CeManual).order_by(CeManual.end_time.desc()).limit(limit).all()
        return results
    except Exception as e:
        print(f"读取ce_manual表数据时出错: {e}")
        return []
    finally:
        db.close()

# 读取自动更新表数据
def get_ce_auto(limit: int = 100):
    db = SessionLocal()
    try:
        # 检查并插入空记录（如果表为空）
        CeAuto.check_and_insert_empty_record(db)
        
        results = db.query(CeAuto).order_by(CeAuto.id.desc()).limit(limit).all()
        return results
    except Exception as e:
        print(f"读取ce_auto表数据时出错: {e}")
        return []
    finally:
        db.close()

# 更新指定参数的函数
def update_parameters(csxjd_val: float = 80, ce_windows: str = "45", accuracy: float = 90):
    """
    更新指定的参数值
    :param csxjd_val: 好氧池出水COD(mg/L)，默认80
    :param ce_windows: 数据选择窗口，默认"45"
    :param accuracy: 准确率，默认90
    """
    db = SessionLocal()
    try:
        # 更新模型边界表中的好氧池出水COD值
        border_record = db.query(CeModelBorder).first()
        if border_record:
            border_record.csxjd_val = csxjd_val
        else:
            # 如果没有记录，则创建新记录
            new_border_record = CeModelBorder(
                cscod_val=None,
                csxjd_val=csxjd_val,
                hycph_val=None,
                lhcph_val=None
            )
            db.add(new_border_record)
        
        # 更新自动更新表中的数据选择窗口和准确率
        auto_record = db.query(CeAuto).first()
        if auto_record:
            auto_record.ce_windows = ce_windows
            auto_record.accuracy = accuracy
        else:
            # 如果没有记录，则创建新记录
            new_auto_record = CeAuto(
                accuracy=accuracy,
                basic_error_rate=None,
                improve_methods=None,
                ce_windows=ce_windows
            )
            db.add(new_auto_record)
        
        db.commit()
        print("参数更新成功！")
        return True
    except Exception as e:
        print(f"更新参数时出错: {e}")
        db.rollback()
        return False
    finally:
        db.close()

# 打印模型基础信息表数据
def print_ce_model_base_info():
    print("=" * 50)
    print("模型基础信息表 (ce_model_base_info)")
    print("=" * 50)
    
    data = get_ce_model_base_info()
    if not data:
        print("未读取到数据")
        return
    
    for item in data:
        # 根据model_running字段值确定运行状态显示文本
        if item.model_running == 1:
            running_status = "正在运行"
        elif item.model_running == 0:
            running_status = "停止运行"
        else:
            running_status = "未知状态"
            
        print(f"模型名称: {item.model_name}")
        print(f"运行状态: {running_status}")
        print(f"模型版本: {item.model_version}")
        print(f"模型描述: {item.version_describe}")
        print(f"更新时间: {item.update_time}")
        print("-" * 30)

# 打印参数率定表数据
def print_ce_parameter_calibration():
    print("=" * 50)
    print("参数率定表 (ce_parameter_calibration)")
    print("=" * 50)
    
    data = get_ce_parameter_calibration()
    if not data:
        print("未读取到数据")
        return
    
    method_map = {
        "01": "手动率定",
        "02": "自动率定"
    }
    
    for item in data:
        print(f"参数率定时间: {item.update_time}")
        print(f"参数率定方式: {method_map.get(item.update_method, item.update_method)}")
        print("-" * 30)

# 打印模型边界表数据
def print_ce_model_border():
    print("=" * 50)
    print("模型边界表 (ce_model_border)")
    print("=" * 50)
    
    data = get_ce_model_border()
    if not data:
        print("未读取到数据")
        return
    
    for item in data:
        print(f"进水COD浓度(mg/L): {item.cscod_val}")
        print(f"好氧池出水COD(mg/L): {item.csxjd_val}")
        print(f"进水氨氮浓度(mg/L): {item.hycph_val}")
        print(f"生化池出水氨氮(mg/L): {item.lhcph_val}")
        print("-" * 30)

# 打印手动更新表数据
def print_ce_manual():
    print("=" * 50)
    print("手动更新表 (ce_manual)")
    print("=" * 50)
    
    data = get_ce_manual()
    if not data:
        print("未读取到数据")
        return
    
    method_map = {
        "01": "下采样率",
        "02": "其他方法"
    }
    
    for item in data:
        print(f"算法更新起始时间: {item.start_time}")
        print(f"算法更新截止时间: {item.end_time}")
        print(f"基础误差率: {item.basic_error_rate}")
        print(f"多尺度提升方法: {method_map.get(item.improve_methods, item.improve_methods)}")
        print("-" * 30)

# 打印自动更新表数据
def print_ce_auto():
    print("=" * 50)
    print("自动更新表 (ce_auto)")
    print("=" * 50)
    
    data = get_ce_auto()
    if not data:
        print("未读取到数据")
        return
    
    method_map = {
        "01": "下采样率",
        "02": "其他方法"
    }
    
    for item in data:
        print(f"准确率: {item.accuracy}")
        print(f"基础误差率: {item.basic_error_rate}")
        print(f"多尺度提升方法: {method_map.get(item.improve_methods, item.improve_methods)}")
        print(f"数据选择窗口: {item.ce_windows}")
        print("-" * 30)

# 主函数
def main():
    print("开始读取数据库中的模型信息...")
    
    # 更新指定参数
    #print("更新参数...")
    update_parameters(csxjd_val=90, ce_windows="45", accuracy=85)
    
    print_ce_model_base_info()
    print_ce_parameter_calibration()
    print_ce_model_border()
    print_ce_manual()
    print_ce_auto()
    
    print("数据读取完成。")

if __name__ == "__main__":
    main()