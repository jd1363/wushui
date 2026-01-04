from sqlmodel import Session, select, SQLModel, Field, create_engine
from typing import Optional
import datetime
import pandas as pd

# 数据库连接信息
DATABASE_URL = "mysql+pymysql://root:k8gYzk8P4Fly6H3j@127.0.0.1:3306/bimonitor" # 本地连接（在服务器上用这个）
# DATABASE_URL = "mysql+pymysql://hldz:M58L4Bu8OpDhvJCEz@rm-2ze6uzs23236p0amwgo.mysql.rds.aliyuncs.com:3306/bimonitor"

# 创建数据库引擎
engine = create_engine(
    DATABASE_URL,
    pool_size=5,
    max_overflow=10,
    pool_recycle=3600
)

# 定义CepredData模型类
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
    hybrid_pred: Optional[str]  # 混合预测 (0.7*神经网络 + 0.3*物理约束)
    # 实际Ce值（如果有）
    actual_ce: Optional[str]
    # 精度
    nn_accuracy: Optional[str]  # 神经网络预测精度
    physics_accuracy: Optional[str]  # 物理约束预测精度
    hybrid_accuracy: Optional[str]  # 混合预测精度
    # 时间戳
    create_time: datetime.datetime
    # 目标时间
    target_time: Optional[datetime.datetime] = Field(default=None, index=True)

def get_all_cepred_data(limit: int = 10000) -> pd.DataFrame:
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

if __name__ == "__main__":
    # 读取数据库数据
    db_data = get_all_cepred_data()

    if not db_data.empty:
        # 打印数据概览
        print(f"成功读取 {len(db_data)} 条记录")

        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_colwidth', None)
        pd.set_option('display.expand_frame_repr', False)  # 禁止折叠显示
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1000)

        # 显示数据
        print("\n最新数据:")
        print(db_data.tail(100))
        
        # 计算三种预测Ce的精度平均值
        print("\n=== 三种预测Ce的精度平均值 ===")
        
        # 将精度列转换为数值类型，忽略无法转换的值
        nn_accuracy = pd.to_numeric(db_data['nn_acc(%)'], errors='coerce')
        physics_accuracy = pd.to_numeric(db_data['physics_acc(%)'], errors='coerce')
        hybrid_accuracy = pd.to_numeric(db_data['hybrid_acc(%)'], errors='coerce')
        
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
        print(f"神经网络预测精度: {nn_count}/{len(db_data)}")
        print(f"物理约束预测精度: {physics_count}/{len(db_data)}")
        print(f"混合预测精度: {hybrid_count}/{len(db_data)}")
        
    else:
        print("未读取到任何数据")