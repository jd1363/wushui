from sqlmodel import Session, select, SQLModel, Field, create_engine
from typing import Optional
import datetime
import pandas as pd

# 数据库连接信息
DATABASE_URL = "mysql+pymysql://root:k8gYzk8P4Fly6H3j@127.0.0.1:3306/bimonitor"
# DATABASE_URL = "mysql+pymysql://hldz:M58L4Bu8OpDhvJCEz@rm-2ze6uzs23236p0amwgo.mysql.rds.aliyuncs.com:3306/bimonitor"

# 创建数据库引擎
engine = create_engine(
    DATABASE_URL,
    pool_size=5,
    max_overflow=10,
    pool_recycle=3600
)

# 定义CeAmhPred模型类
class CeAmhPred(SQLModel, table=True):
    __tablename__ = "Ce_amh_pred"
    id: Optional[int] = Field(default=None, primary_key=True)
    target_time: Optional[datetime.datetime] = Field(index=True)  # 预测目标时间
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
    pred_ce: Optional[float] = None  # 预测的CE值
    target_ce: Optional[float] = None  # 目标CE设定值
    accuracy_set: Optional[float] = None  # 预测精度（预测Ce vs 设定Ce）
    actual_ce: Optional[float] = None  # 实际CE值（有10小时延时）
    accuracy_actual: Optional[float] = None  # 实际精度（预测Ce vs 实际Ce）
    create_time: Optional[datetime.datetime] = Field(default_factory=datetime.datetime.now)  # 记录创建时间

def get_all_database_data(limit: int = 1000) -> pd.DataFrame:
    """
    读取Ce_amh_pred表中的数据（默认限制1000行）

    返回:
        pd.DataFrame: 包含所有数据库记录的DataFrame
    """
    try:
        with Session(engine) as session:
            # 查询所有字段
            statement = select(
                # CeAmhPred.id,
                CeAmhPred.target_time,
                CeAmhPred.l8321,
                CeAmhPred.l8322,
                CeAmhPred.l8211,
                CeAmhPred.l8212,
                CeAmhPred.ly1,
                CeAmhPred.ly2,
                CeAmhPred.amh,
                CeAmhPred.co1,
                CeAmhPred.co2,
                CeAmhPred.pred_l8321,
                CeAmhPred.pred_l8322,
                CeAmhPred.pred_l8211,
                CeAmhPred.pred_l8212,
                CeAmhPred.pred_ce,
                CeAmhPred.target_ce,
                CeAmhPred.accuracy_set,
                CeAmhPred.actual_ce,
                CeAmhPred.accuracy_actual,
                # CeAmhPred.create_time
            ).order_by(
                CeAmhPred.target_time.asc()  # 按目标时间降序排列（最新在前）
            ).limit(limit)

            results = session.exec(statement)

            results = session.exec(statement)

            # 将结果转换为字典列表
            data_list = [
                {
                    "data_time": r.target_time,
                    "l8321": r.l8321,
                    "l8322": r.l8322,
                    "l8211": r.l8211,
                    "l8212": r.l8212,
                    "ly1": r.ly1,
                    "ly2": r.ly2,
                    "amh": r.amh,
                    "co1": r.co1,
                    "co2": r.co2,
                    "pred_l8321": r.pred_l8321,
                    "pred_l8322": r.pred_l8322,
                    "pred_l8211": r.pred_l8211,
                    "pred_l8212": r.pred_l8212,
                    "pred_ce": r.pred_ce,
                    "target_ce": r.target_ce,
                    "set_acc": r.accuracy_set,
                    "actual_ce": r.actual_ce,
                    "actual_acc": r.accuracy_actual,
                }
                for r in results
            ]

            # 创建DataFrame
            df = pd.DataFrame(data_list)
            return df

    except Exception as e:
        print(f"数据库读取错误: {str(e)}")
        return pd.DataFrame()

def calculate_chemical_changes(df: pd.DataFrame) -> None:
    """
    计算四种加药量的变化（预测加药量-实际加药量）
    并计算所有4个加药量变化的平均值
    
    参数:
        df: 包含数据库记录的DataFrame
    """
    # 检查必要的列是否存在
    required_columns = ['pred_l8321', 'pred_l8322', 'pred_l8211', 'pred_l8212', 
                       'l8321', 'l8322', 'l8211', 'l8212']
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"警告: 缺少以下列: {missing_columns}")
        return
    
    # 过滤掉包含空值的行
    df_filtered = df.dropna(subset=required_columns)
    
    if df_filtered.empty:
        print("警告: 没有足够的数据来计算加药量变化")
        return
    
    # 计算每种加药量的变化（预测 - 实际）
    # 负数表示加药量减少，正数表示加药量增加
    df_filtered = df_filtered.copy()
    df_filtered['l8321_change'] = df_filtered['pred_l8321'] - df_filtered['l8321']  # L/h
    df_filtered['l8322_change'] = df_filtered['pred_l8322'] - df_filtered['l8322']  # L/h
    df_filtered['l8211_change'] = (df_filtered['pred_l8211'] / 1000) - df_filtered['l8211']  # m^3/h
    df_filtered['l8212_change'] = (df_filtered['pred_l8212'] / 1000) - df_filtered['l8212']  # m^3/h
    
    # 计算每种加药量变化的平均值
    avg_l8321_change = df_filtered['l8321_change'].mean()
    avg_l8322_change = df_filtered['l8322_change'].mean()
    avg_l8211_change = df_filtered['l8211_change'].mean()
    avg_l8212_change = df_filtered['l8212_change'].mean()

    # 计算每种加药量的平均值
    avg_l8321 = df_filtered['l8321'].mean()
    avg_l8322 = df_filtered['l8322'].mean()
    avg_l8211 = df_filtered['l8211'].mean()
    avg_l8212 = df_filtered['l8212'].mean()

    # 计算药量变化百分比
    l8321_change_percent = (avg_l8321_change / avg_l8321) * 100
    l8322_change_percent = (avg_l8322_change / avg_l8322) * 100
    l8211_change_percent = (avg_l8211_change / avg_l8211) * 100
    l8212_change_percent = (avg_l8212_change / avg_l8212) * 100
    
    # 打印结果
    print("\n" + "="*50)
    print("加药量变化统计:")
    print("="*50)
    print(f"L8321 加药量变化百分比: {l8321_change_percent:.4f} %")
    print(f"L8322 加药量变化百分比: {l8322_change_percent:.4f} %")
    print(f"L8211 加药量变化百分比: {l8211_change_percent:.4f} %")
    print(f"L8212 加药量变化百分比: {l8212_change_percent:.4f} %")
    print("-"*50)
    
    # 打印一些统计信息
    print("\n详细统计信息:")
    print(f"有效数据记录数: {len(df_filtered)}")
    print(f"L8321 变化范围: {df_filtered['l8321_change'].min():.4f} ~ {df_filtered['l8321_change'].max():.4f} L/h")
    print(f"L8322 变化范围: {df_filtered['l8322_change'].min():.4f} ~ {df_filtered['l8322_change'].max():.4f} L/h")
    print(f"L8211 变化范围: {df_filtered['l8211_change'].min():.4f} ~ {df_filtered['l8211_change'].max():.4f} m³/h")
    print(f"L8212 变化范围: {df_filtered['l8212_change'].min():.4f} ~ {df_filtered['l8212_change'].max():.4f} m³/h")

if __name__ == "__main__":
    # 读取数据库数据
    db_data = get_all_database_data()

    if not db_data.empty:
        # 打印数据概览
        print(f"成功读取 {len(db_data)} 条记录")
        # print("\n数据结构:")
        # print(db_data.info())

        # 打印数据
        print("\n数据样例 :")
        pd.set_option('display.max_rows', None)
        pd.set_option('display.max_colwidth', None)
        pd.set_option('display.expand_frame_repr', False)  # 禁止折叠显示
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 10000)
        # print(db_data.head(1000))  # 旧的显示方式，注释掉
        
        # 显示数据
        print("\n数据:")
        print(db_data.tail(10000))
        
        # 计算并打印加药量变化
        calculate_chemical_changes(db_data)

        # 保存到CSV文件
        # csv_path = "/home/Cepred/ce_amh_pred_data.csv"
        # db_data.to_csv(csv_path, index=False)
        # print(f"\n完整数据已保存至: {csv_path}")
    else:
        print("未读取到任何数据")