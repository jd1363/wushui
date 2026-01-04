#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据同步模块
将训练数据和模型文件同步到其他服务器

此模块提供了一个通用的数据同步功能，可以在训练完成后自动调用
"""

import os
import paramiko
import time
from pathlib import Path
import tempfile

# 服务器配置 - 这些配置应该从环境变量或配置文件中读取
SOURCE_SERVER = "222.132.88.166"  # 大服务器(有显卡，进行训练)
SOURCE_SSH_PORT = 5521
TARGET_SERVER = "222.132.88.166"  # 小服务器(无显卡，不启用训练功能)
TARGET_SSH_PORT = 5520
USERNAME = "root"  # 根据实际情况修改用户名
PASSWORD = "ZHZB_admin_2025"  # 根据实际情况修改密码

# 需要同步的文件和目录
SYNC_ITEMS = [
    "Cedata/trainCedata.xlsx",
    "checkpoints/",
    "configCe.json"
]

# 本地脚本所在目录
BASE_DIR = "/home/Cepred"  # 基础目录


def create_ssh_client(hostname, port, username, password):
    """创建SSH客户端连接"""
    try:
        client = paramiko.SSHClient()
        client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        client.connect(hostname, port=port, username=username, password=password)
        print(f"成功连接到 {hostname}")
        return client
    except Exception as e:
        print(f"连接到 {hostname} 失败: {e}")
        return None


def sync_file_or_directory(source_sftp, target_sftp, source_path, target_path):
    """
    同步文件或目录（从源服务器到目标服务器）
    
    Args:
        source_sftp: 源服务器SFTP客户端
        target_sftp: 目标服务器SFTP客户端
        source_path: 源路径
        target_path: 目标路径
    """
    try:
        # 检查源路径是否存在
        try:
            source_stats = source_sftp.stat(source_path)
        except FileNotFoundError:
            print(f"警告: 源路径不存在 {source_path}")
            return
        except Exception as e:
            print(f"检查源路径 {source_path} 时出错: {e}")
            return
        
        # 如果是目录
        if source_stats.st_mode & 0o040000:  # 检查是否为目录
            print(f"处理目录: {source_path}")
            # 确保目标目录存在
            try:
                target_sftp.stat(target_path)
            except FileNotFoundError:
                # 目标目录不存在，创建它
                try:
                    target_sftp.mkdir(target_path)
                    print(f"创建目录: {target_path}")
                except Exception as e:
                    print(f"创建目录 {target_path} 失败: {e}")
                    return
            except Exception:
                # 目录存在或其他错误
                pass
            
            # 遍历目录中的所有文件
            try:
                items = source_sftp.listdir(source_path)
            except Exception as e:
                print(f"列出目录 {source_path} 中的文件时出错: {e}")
                return
                
            for item in items:
                source_item_path = os.path.join(source_path, item).replace("\\", "/")
                target_item_path = os.path.join(target_path, item).replace("\\", "/")
                
                # 对于checkpoints目录，只同步.pth文件
                if "checkpoints" in source_path:
                    if item.endswith(".pth"):
                        sync_file_or_directory(source_sftp, target_sftp, source_item_path, target_item_path)
                    else:
                        print(f"跳过非.pth文件: {item}")
                else:
                    sync_file_or_directory(source_sftp, target_sftp, source_item_path, target_item_path)
        else:
            # 如果是文件，直接从源服务器复制到目标服务器
            print(f"处理文件: {source_path}")
            
            # 先创建临时本地文件
            with tempfile.NamedTemporaryFile(delete=False) as temp_file:
                temp_path = temp_file.name
            
            try:
                # 从源服务器下载到临时文件
                source_sftp.get(source_path, temp_path)
                print(f"从源服务器下载文件: {source_path} -> {temp_path}")
                
                # 上传临时文件到目标服务器
                target_sftp.put(temp_path, target_path)
                print(f"上传文件到目标服务器: {temp_path} -> {target_path}")
            except Exception as e:
                print(f"传输文件 {source_path} 失败: {e}")
            finally:
                # 清理临时文件
                try:
                    os.unlink(temp_path)
                except:
                    pass
            
    except Exception as e:
        print(f"同步 {source_path} 时出错: {e}")


def sync_training_data():
    """
    执行训练数据同步功能
    在训练完成后调用此函数来同步训练数据和模型文件
    
    Returns:
        bool: 同步成功返回True，失败返回False
    """
    print("开始同步训练数据...")
    print(f"源服务器: {SOURCE_SERVER}:{SOURCE_SSH_PORT}")
    print(f"目标服务器: {TARGET_SERVER}:{TARGET_SSH_PORT}")
    print("=" * 50)
    
    # 记录开始时间
    start_time = time.time()
    
    # 创建SSH连接到源服务器和目标服务器
    source_ssh_client = create_ssh_client(SOURCE_SERVER, SOURCE_SSH_PORT, USERNAME, PASSWORD)
    if not source_ssh_client:
        print("无法连接到源服务器，同步失败")
        return False
        
    target_ssh_client = create_ssh_client(TARGET_SERVER, TARGET_SSH_PORT, USERNAME, PASSWORD)
    if not target_ssh_client:
        print("无法连接到目标服务器，同步失败")
        try:
            source_ssh_client.close()
        except:
            pass
        return False
    
    source_sftp = None
    target_sftp = None
    try:
        # 创建SFTP客户端
        source_sftp = source_ssh_client.open_sftp()
        target_sftp = target_ssh_client.open_sftp()
        print("SFTP连接已建立")
        
        # 同步每个项目
        for item in SYNC_ITEMS:
            # 构建源路径和目标路径
            if item.endswith("/"):  # 目录
                source_path = f"{BASE_DIR}/{item.rstrip('/')}"
                target_path = f"{BASE_DIR}/{item.rstrip('/')}"
            else:  # 文件
                source_path = f"{BASE_DIR}/{item}"
                target_path = f"{BASE_DIR}/{item}"
            
            print(f"\n正在同步: {item}")
            print(f"从 {SOURCE_SERVER}:{SOURCE_SSH_PORT}{source_path} 到 {TARGET_SERVER}:{TARGET_SSH_PORT}{target_path}")
            sync_file_or_directory(source_sftp, target_sftp, source_path, target_path)
        
        # 记录结束时间
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print("\n" + "=" * 50)
        print("训练数据同步完成!")
        print(f"耗时: {elapsed_time:.2f} 秒")
        return True
        
    except Exception as e:
        print(f"同步过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        # 关闭连接
        try:
            if source_sftp:
                source_sftp.close()
                print("源服务器SFTP连接已关闭")
        except:
            pass
        try:
            if target_sftp:
                target_sftp.close()
                print("目标服务器SFTP连接已关闭")
        except:
            pass
        try:
            if source_ssh_client:
                source_ssh_client.close()
                print("源服务器SSH连接已关闭")
        except:
            pass
        try:
            if target_ssh_client:
                target_ssh_client.close()
                print("目标服务器SSH连接已关闭")
        except:
            pass


if __name__ == "__main__":
    # 可以直接运行此脚本进行数据同步测试
    success = sync_training_data()
    if success:
        print("\n数据同步成功!")
    else:
        print("\n数据同步失败!")