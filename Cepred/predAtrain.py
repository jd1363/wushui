import os
import torch
import pandas as pd
import numpy as np
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
import threading
import time
import multiprocessing as mp
from openpyxl import load_workbook
import subprocess

import warnings
warnings.filterwarnings('ignore', category=UserWarning)

try:
    from .trainCe import CePINN, compute_physics
    from .utils import load_config
except ImportError:
    from trainCe import CePINN, compute_physics
    from utils import load_config

class FileWatcher:
    def __init__(self, file_path, callback, result_callback=None, interval=1):
        self.file_path = file_path
        self.callback = callback
        self.result_callback = result_callback  # 结果回调
        self.interval = interval
        self.last_size = 0
        self.last_mtime = 0
        self.running = False
        self.thread = None

    def start(self):
        if self.thread is None or not self.thread.is_alive():
            self.running = True
            self.thread = threading.Thread(target=self._watch)
            self.thread.daemon = True
            self.thread.start()

    def stop(self):
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1)

    def _watch(self):
        while self.running:
            try:
                current_size = os.path.getsize(self.file_path)
                current_mtime = os.path.getmtime(self.file_path)

                # 检查文件是否被修改
                if current_size != self.last_size or current_mtime != self.last_mtime:
                    self.last_size = current_size
                    self.last_mtime = current_mtime
                    # 调用callback并获取结果
                    result = self.callback(self.file_path)
                    # 如果有结果回调则传递结果
                    if self.result_callback and result is not None:
                        self.result_callback(result)
            except Exception as e:
                print(f"文件监控错误: {e}")

            time.sleep(self.interval)

class InverseProblemSolver:
    def __init__(self, config_path='C:\\Users\\admin\\Desktop\\Cepred\\configCe.json', history_data_path='C:\\Users\\admin\\Desktop\\Cepred\\Cedata\\trainCedata.xlsx'):
        """
        初始化反问题求解器
        """
        self.config = load_config(config_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.history_data_path = history_data_path  # 保存路径

        # 从配置文件中读取参数
        inverse_params = self.config.get('inverse_problem_parameters', {})
        self.fixed_ce_value = inverse_params.get('fixed_ce_value', 80.0)  # 设定Ce，读不到数就默认80
        self.target_accuracy = inverse_params.get('target_accuracy', 90.0)  # 目标精度
        self.max_predictions = inverse_params.get('max_predictions', 3)  # 重新加载前的最大预测次数
        self.min_predictions_for_eval = inverse_params.get('min_predictions_for_eval', 6)  # 最少预测次数后才评估精度，可以在main中设定
        
        # 从配置文件中读取混合比例参数
        training_params = self.config.get('training_parameters', {})
        # self.nn_weight = training_params.get('data_weight', 0.7)  # 神经网络权重
        # self.physics_weight = training_params.get('physics_weight', 0.3)  # 物理约束权重
        self.nn_weight = 1
        self.physics_weight = 0

        # 检查点检测机制
        # self.checkpoint_dir = self.config['training_parameters']['checkpoint_dir']
        # 修改后：转换为绝对路径
        checkpoint_dir = self.config['training_parameters']['checkpoint_dir']
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        self.old_checkpoint_path = os.path.join(self.checkpoint_dir, 'old_best_checkpoint.pth')
        self.best_checkpoint_path = os.path.join(self.checkpoint_dir, 'best_checkpoint.pth')

        # 检测并选择检查点文件
        old_exists = os.path.exists(self.old_checkpoint_path)
        best_exists = os.path.exists(self.best_checkpoint_path)

        if best_exists:
            self.actual_checkpoint_path = self.best_checkpoint_path
        elif old_exists:
            self.actual_checkpoint_path = self.old_checkpoint_path
        else:
            raise FileNotFoundError(f"未找到任何检查点文件: {self.checkpoint_dir}")

        self.model, self.calib_params = self._initialize_model()
        self.fixed_params = self.config['fixed_parameters']
        self.history_avg_params = self._load_history_avg_params(self.history_data_path)

        self.last_processed_row = None
        self.last_processed_time = None
        self.prediction_count = 0  # 预测计数器
        self.accuracy_history = []  # 存储每轮预测的精度
        self.current_round_accuracies = []  # 存储当前轮的精度

        # 多进程管理
        self.training_process = None
        self.shared_state = mp.Manager().dict()
        self.shared_state.update({
            'training_in_progress': False,
            'model_updated': False,
            'last_accuracy': self.target_accuracy
        })

        # 日志文件路径配置
        self.log_file_path = "pred_log.txt"
        # print(f"日志文件路径: {os.path.abspath(self.log_file_path)}")

        print(f"初始化完成: 设定Ce={self.fixed_ce_value}, 目标精度={self.target_accuracy}%")


    def _load_history_avg_params(self, history_data_path):
        """
        从历史数据文件读取832、821加药量的平均值
        """
        try:
            # 读取历史数据文件
            history_df = pd.read_excel(history_data_path)

            # 检查必需的列
            required_columns = ['L8321', 'L8322', 'L8211', 'L8212']
            if not all(col in history_df.columns for col in required_columns):
                missing = [col for col in required_columns if col not in history_df.columns]
                raise ValueError(f"历史数据文件中缺少必需的列: {missing}")

            # 计算四列的平均值
            L8321_avg = history_df['L8321'].mean()
            L8322_avg = history_df['L8322'].mean()
            L8211_avg = history_df['L8211'].mean()
            L8212_avg = history_df['L8212'].mean()

            return [L8321_avg, L8322_avg, L8211_avg, L8212_avg]

        except Exception as e:
            print(f"加载历史数据失败: {e}, 使用默认值")
            # 返回合理的默认初始值
            return [19.22, 141.48, 1.63, 1.52]

    def _initialize_model(self):
        # 使用检测到的实际检查点路径
        if not os.path.exists(self.actual_checkpoint_path):
            raise FileNotFoundError(f"模型检查点未找到: {self.actual_checkpoint_path}")

        checkpoint = torch.load(self.actual_checkpoint_path, map_location=self.device)

        # 初始化模型
        model = CePINN(
            input_size=9,
            hidden_layers=[64, 32],
            output_size=1,
            activation="Tanh",
            calib_initial=self.config['calibration_parameters'],
            fixed_params=self.config['fixed_parameters']
        ).to(self.device)

        # 加载模型参数
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)

        # 处理可能的旧检查点格式
        if 'qm' in checkpoint:
            model.qm.data = checkpoint['qm'].to(self.device)
        if 'Kl' in checkpoint:
            model.Kl.data = checkpoint['Kl'].to(self.device)
        if 'bl' in checkpoint:
            model.bl.data = checkpoint['bl'].to(self.device)

        # 获取校准参数
        calib_params = {
            'qm': model.qm.item(),
            'Kl': model.Kl.item(),
            'bl': model.bl.item()
        }

        print(f"模型加载成功: {self.actual_checkpoint_path}")
        print(f"校准参数: qm={calib_params['qm']:.4f}, Kl={calib_params['Kl']:.4f}, bl={calib_params['bl']:.4f}")

        return model, calib_params

    def compute_physics_separate(self, inputs, model):
        """
        分别计算两个反应池的Ce值
        """
        Co1, Co2, amh, L8321, L8322, L8211, L8212, Ly1, Ly2 = inputs.unbind(dim=1)
        qm, Kl, bl = model.qm, model.Kl, model.bl
        nd = model.nd

        def solve_single_system(Co, Ly, L832, L821):
            S = (amh * L821 + bl * L832 * nd) * 1000
            a = Kl * Ly
            b = Ly + S * qm * Kl - Co * Kl * Ly
            c = - Co * Ly

            a = torch.clamp(a, min=1e-8)
            delta = b ** 2 - 4 * a * c
            delta = torch.clamp(delta, min=0.0)

            sqrt_delta = torch.sqrt(delta)
            Ce_plus = (-b + sqrt_delta) / (2 * a)
            Ce_minus = (-b - sqrt_delta) / (2 * a)

            min_tensor = torch.tensor(0.0, dtype=Co.dtype, device=Co.device)
            valid_Ce = torch.where(
                (Ce_plus >= min_tensor) & (Ce_plus <= Co),
                Ce_plus,
                torch.where(
                    (Ce_minus >= min_tensor) & (Ce_minus <= Co),
                    Ce_minus,
                    torch.clamp(Ce_plus, min=min_tensor, max=Co)
                )
            )
            return valid_Ce

        Ce1 = solve_single_system(Co1, Ly1, L8321, L8211)
        Ce2 = solve_single_system(Co2, Ly2, L8322, L8212)

        return Ce1.unsqueeze(1), Ce2.unsqueeze(1)

    def solve_inverse_problem(self, inputs, targets, initial_guess, max_iters=250, lr=0.01, tol=1e-4):
        """
        求解反问题：固定Ce值，分别约束两个反应池的Ce值
        """
        # 定义参数范围约束
        param_bounds = {
            'L8321': (0.01, 1000.0),
            'L8322': (0.01, 1000.0),
            'L8211': (0.01, 5.0),
            'L8212': (0.01, 5.0)
        }

        # 正则化系数
        lambda_reg = 0.001

        # 损失权重（从配置文件读取）
        nn_weight = self.nn_weight
        physics_weight = self.physics_weight

        # 将未知参数设为可优化变量
        unknown_params = torch.nn.Parameter(initial_guess.clone(), requires_grad=True)
        optimizer = Adam([unknown_params], lr=lr)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=25)

        for iter in range(max_iters):
            optimizer.zero_grad()

            # 解包未知参数
            L8321, L8322, L8211, L8212 = unknown_params

            # 应用参数范围约束
            L8321_clamped = torch.clamp(L8321, param_bounds['L8321'][0], param_bounds['L8321'][1])
            L8322_clamped = torch.clamp(L8322, param_bounds['L8322'][0], param_bounds['L8322'][1])
            L8211_clamped = torch.clamp(L8211, param_bounds['L8211'][0], param_bounds['L8211'][1])
            L8212_clamped = torch.clamp(L8212, param_bounds['L8212'][0], param_bounds['L8212'][1])

            # 从输入中提取已知参数
            Co1 = inputs[:, 0]
            Co2 = inputs[:, 1]
            amh = inputs[:, 2]
            Ly1 = inputs[:, 3]
            Ly2 = inputs[:, 4]

            # 确保所有张量维度一致
            full_inputs = torch.stack([
                Co1,
                Co2,
                amh,
                L8321_clamped.expand_as(Co1),
                L8322_clamped.expand_as(Co1),
                L8211_clamped.expand_as(Co1),
                L8212_clamped.expand_as(Co1),
                Ly1,
                Ly2
            ], dim=1)

            # 分别计算两个反应池的Ce值（物理约束）
            ce1_pred_physics, ce2_pred_physics = self.compute_physics_separate(full_inputs, self.model)
            
            # 神经网络预测
            nn_pred = self.model(full_inputs)

            # 确保目标值和预测值维度匹配
            if targets.dim() == 1:
                targets = targets.unsqueeze(1)

            # 计算物理约束损失
            fit_loss1_physics = torch.mean((ce1_pred_physics - targets) ** 2)
            fit_loss2_physics = torch.mean((ce2_pred_physics - targets) ** 2)
            physics_loss = fit_loss1_physics + fit_loss2_physics

            # 计算神经网络损失
            fit_loss1_nn = torch.mean((nn_pred - targets) ** 2)
            nn_loss = fit_loss1_nn

            # 双重约束损失（结合物理约束和神经网络）
            fit_loss = physics_weight * physics_loss + nn_weight * nn_loss

            # 计算正则化损失
            log_penalty = 0.0
            log_penalty += torch.log(L8321_clamped / param_bounds['L8321'][0])
            log_penalty += torch.log(L8322_clamped / param_bounds['L8322'][0])
            log_penalty += torch.log(L8211_clamped / param_bounds['L8211'][0])
            log_penalty += torch.log(L8212_clamped / param_bounds['L8212'][0])

            inverse_penalty = 0.0
            inverse_penalty += 1.0 / (param_bounds['L8321'][1] - L8321_clamped)
            inverse_penalty += 1.0 / (param_bounds['L8322'][1] - L8322_clamped)
            inverse_penalty += 1.0 / (param_bounds['L8211'][1] - L8211_clamped)
            inverse_penalty += 1.0 / (param_bounds['L8212'][1] - L8212_clamped)

            # 总损失
            total_loss = fit_loss + lambda_reg * (log_penalty + inverse_penalty)

            # 反向传播
            total_loss.backward()
            optimizer.step()

            # 应用参数约束
            with torch.no_grad():
                unknown_params.data[0] = torch.clamp(unknown_params.data[0],
                                                     param_bounds['L8321'][0],
                                                     param_bounds['L8321'][1])
                unknown_params.data[1] = torch.clamp(unknown_params.data[1],
                                                     param_bounds['L8322'][0],
                                                     param_bounds['L8322'][1])
                unknown_params.data[2] = torch.clamp(unknown_params.data[2],
                                                     param_bounds['L8211'][0],
                                                     param_bounds['L8211'][1])
                unknown_params.data[3] = torch.clamp(unknown_params.data[3],
                                                     param_bounds['L8212'][0],
                                                     param_bounds['L8212'][1])

                # 自适应学习率调整
                close_to_boundary = False
                for i, param_name in enumerate(['L8321', 'L8322', 'L8211', 'L8212']):
                    param_value = unknown_params.data[i].item()
                    min_val, max_val = param_bounds[param_name]
                    if param_value < min_val * 1.01 or param_value > max_val * 0.99:
                        close_to_boundary = True
                        break

                if close_to_boundary:
                    for g in optimizer.param_groups:
                        g['lr'] = max(g['lr'] * 0.7, 1e-4)

            # 更新学习率调度器
            scheduler.step(total_loss)

            # 检查收敛
            if total_loss.item() < tol:
                break

        # 最终参数值
        final_params = unknown_params.detach().cpu().numpy()

        # ===== 检查参数有效性 =====
        param_names = ['L8321', 'L8322', 'L8211', 'L8212']
        problem_params = []

        for i in range(4):
            if np.isnan(final_params[i]) or final_params[i] <= 0:
                print(f"警告: {param_names[i]} 参数无效 ({final_params[i]}), 使用初始值替代")
                final_params[i] = initial_guess[i].item()  # 使用初始值替换无效参数
                problem_params.append(param_names[i])

        if problem_params:
            print(f"参数替换后: L8321={final_params[0]:.4f}, L8322={final_params[1]:.4f}, "
                  f"L8211={final_params[2]:.4f}, L8212={final_params[3]:.4f}")

        # ==================== 超额修正 ====================
        fixed_ce = targets.item()
        Co1 = inputs[:, 0].item()
        Co2 = inputs[:, 1].item()
        amh = inputs[:, 2].item()
        Ly1 = inputs[:, 3].item()
        Ly2 = inputs[:, 4].item()

        current_params = final_params.copy()
        max_correction_iters = 100
        correction_iter = 0
        corrected = False

        while correction_iter < max_correction_iters:
           # 使用混合Ce值进行超额修正
            full_inputs = torch.tensor([
                [Co1, Co2, amh, current_params[0], current_params[1], current_params[2], current_params[3], Ly1, Ly2]
            ], dtype=torch.float32, device=self.device)

            with torch.no_grad():
                ce1_physics_current, ce2_physics_current = self.compute_physics_separate(full_inputs, self.model)
                ce1_physics_current = ce1_physics_current.item()
                ce2_physics_current = ce2_physics_current.item()
                
                # 神经网络预测
                nn_pred_current = self.model(full_inputs).item()
                
                # 计算混合Ce值（使用与predict_from_dict一致的比例）
                nn_ce1_current = nn_pred_current
                nn_ce2_current = nn_pred_current
                
                ce1_current = self.nn_weight * nn_ce1_current + self.physics_weight * ce1_physics_current
                ce2_current = self.nn_weight * nn_ce2_current + self.physics_weight * ce2_physics_current

            # 检查是否在范围内
            pian = 0.025
            if (1 - pian) * fixed_ce <= ce1_current <= (1 + pian) * fixed_ce and (1 - pian) * fixed_ce <= ce2_current <= (
                    1 + pian) * fixed_ce:
                break

            # 应用修正因子
            factor1 = ce1_current / fixed_ce
            factor2 = ce2_current / fixed_ce
            current_params[0] *= factor1
            current_params[2] *= factor1
            current_params[1] *= factor2
            current_params[3] *= factor2

            # 应用参数约束
            current_params[0] = np.clip(current_params[0], param_bounds['L8321'][0], param_bounds['L8321'][1])
            current_params[1] = np.clip(current_params[1], param_bounds['L8322'][0], param_bounds['L8322'][1])
            current_params[2] = np.clip(current_params[2], param_bounds['L8211'][0], param_bounds['L8211'][1])
            current_params[3] = np.clip(current_params[3], param_bounds['L8212'][0], param_bounds['L8212'][1])

            correction_iter += 1
            corrected = True

        if corrected:
            final_params = current_params

        return final_params

    # 修改process_updated_data方法
    def process_updated_data(self, data_path):
        """
        处理更新后的数据文件
        """
        lock_file = data_path + ".lock"
        try:
            # 检查文件是否被锁定
            if os.path.exists(lock_file):
                print(f"文件被锁定: {lock_file}, 跳过处理")
                return

            # 创建锁文件
            with open(lock_file, 'w') as f:
                f.write("locked")

            # 使用openpyxl直接读取最后一行（避免加载整个文件）
            wb = load_workbook(filename=data_path, read_only=True)
            sheet = wb['Sheet1']

            # 获取最后一行数据（跳过标题行）
            last_row_index = sheet.max_row
            if last_row_index <= 1:  # 只有标题行
                return

            # 提取最后一行单元格值
            last_row = [cell.value for cell in sheet[last_row_index]]
            headers = [cell.value for cell in sheet[1]]  # 标题行

            # 转换为字典格式
            last_row_dict = dict(zip(headers, last_row))

            # 使用时间戳检查是否是新数据
            current_data_time = last_row_dict.get('datatime')
            if self.last_processed_time == current_data_time:
                return
            self.last_processed_time = current_data_time

            # ===== 提取输入参数 =====
            # 检查必需的列
            required_columns = ['Co1', 'Co2', 'amh', 'Ly1', 'Ly2']
            if not all(col in headers for col in required_columns):
                missing = [col for col in required_columns if col not in headers]
                raise ValueError(f"数据文件中缺少必需的列: {missing}")

            # 转换数据格式
            inputs = torch.tensor([
                [last_row_dict['Co1'],
                 last_row_dict['Co2'],
                 last_row_dict['amh'],
                 last_row_dict['Ly1'],
                 last_row_dict['Ly2']]
            ], dtype=torch.float32, device=self.device)

            # 目标Ce值
            targets = torch.tensor([self.fixed_ce_value], dtype=torch.float32, device=self.device)

            # ===== 求解反问题 =====
            initial_guess = torch.tensor(self.history_avg_params,
                                         dtype=torch.float32, device=self.device)
            opt_params = self.solve_inverse_problem(
                inputs=inputs,
                targets=targets,
                initial_guess=initial_guess
            )

            # ===== 验证计算结果 =====
            with torch.no_grad():
                full_inputs = torch.tensor([
                    [last_row_dict['Co1'], last_row_dict['Co2'], last_row_dict['amh'],
                     opt_params[0], opt_params[1], opt_params[2], opt_params[3],
                     last_row_dict['Ly1'], last_row_dict['Ly2']]
                ], dtype=torch.float32, device=self.device)

                ce1_pred, ce2_pred = self.compute_physics_separate(full_inputs, self.model)
                # 获取物理约束计算的Ce值
                physics_ce = compute_physics(full_inputs, self.model).item()
                # 获取神经网络预测的Ce值
                nn_ce = self.model(full_inputs).item()
                # 按照配置文件中设置的比例计算最终的validation_ce
                validation_ce = self.nn_weight * nn_ce + self.physics_weight * physics_ce

            # ===== 计算精度 =====
            mape = abs(validation_ce - self.fixed_ce_value) / self.fixed_ce_value
            accuracy = (1 - mape) * 100.0

            # 记录当前预测精度
            self.current_round_accuracies.append(accuracy)

            # ===== 输出结果 =====
            current_time = time.strftime("%H:%M:%S", time.localtime())
            data_time = last_row_dict['datatime']
            if not isinstance(data_time, str):
                try:
                    data_time = pd.to_datetime(data_time).strftime("%Y-%m-%d %H:%M:%S")
                except:
                    data_time = str(data_time)

            # 对832加药量只保留整数部分
            L8321_int = int(opt_params[0])
            L8322_int = int(opt_params[1])
            
            # 对821加药量先乘以1000再保留整数部分
            L8211_int = int(opt_params[2] * 1000)
            L8212_int = int(opt_params[3] * 1000)
            
            # 构建日志消息
            log_messages = [
                f"\n[处理时间: {current_time}] [数据时间: {data_time}]",
                f"预测加药量: 832#1={L8321_int}, 832#2={L8322_int}, "
                f"821#1={L8211_int}, 821#2={L8212_int}",
                f"预测Ce: Ce#1={ce1_pred.item():.2f}, Ce#2={ce2_pred.item():.2f}, "
                f"混合Ce={validation_ce:.2f}, 设定Ce={self.fixed_ce_value:.2f}",
                f"当前预测精度: {accuracy:.2f}% (目标: {self.target_accuracy}%)"
            ]

            # 打印到控制台
            for msg in log_messages:
                print(msg)

            # # 对832加药量只保留整数部分
            # L8321_int = int(opt_params[0])
            # L8322_int = int(opt_params[1])
            
            # # 对821加药量先乘以1000再保留整数部分
            # L8211_int = int(opt_params[2] * 1000)
            # L8212_int = int(opt_params[3] * 1000)
            
            # ===== 返回预测值 =====
            prediction_results = {
                    "timestamp": current_time,
                    "data_time": data_time,
                    "L8321": float(L8321_int),
                    "L8322": float(L8322_int),
                    "L8211": float(L8211_int),
                    "L8212": float(L8212_int),
                    "Ce1": float(ce1_pred.item()),
                    "Ce2": float(ce2_pred.item()),
                    "mixed_Ce": float(validation_ce),
                    "accuracy": float(accuracy),
                    "target_ce": float(self.fixed_ce_value),
                    "target_accuracy": float(self.target_accuracy)
            }

            self.prediction_count += 1

            # ===== 检查是否需要启动训练 =====
            self.check_and_trigger_training(data_path)

            # ===== 检查是否需要重新加载模型 =====
            if self.shared_state.get('model_updated', False):
                print("检测到模型更新，重新加载模型...")
                self._reload_model()
                self.shared_state['model_updated'] = False
                print("新模型已加载完成！")

            # ===== 达到阈值时重新加载模型 =====
            if self.prediction_count >= self.max_predictions:
                print(f"\n已进行{self.prediction_count}次预测，重新加载模型...")
                self._reload_model()
                self.prediction_count = 0
                self.current_round_accuracies = []
                print("模型重新加载完成！开始新一轮预测")

            return prediction_results

        except Exception as e:
            print(f"处理数据时出错: {str(e)}")
        finally:
            # 删除锁文件
            if os.path.exists(lock_file):
                try:
                    os.remove(lock_file)
                except Exception as e:
                    print(f"删除锁文件失败: {e}")

    def check_and_trigger_training(self, data_path):
        """检查是否需要启动训练"""
        # 如果训练已经在进行中，则跳过
        if self.shared_state.get('training_in_progress', False):
            return

        # 如果当前轮次未完成，跳过
        if self.prediction_count < self.min_predictions_for_eval or len(self.current_round_accuracies) == 0:
            return

        # 计算当前平均精度
        current_avg_accuracy = sum(self.current_round_accuracies) / len(self.current_round_accuracies)
        self.shared_state['last_accuracy'] = current_avg_accuracy

        # 检查是否满足训练条件
        if current_avg_accuracy < self.target_accuracy:
            print(f"当前平均精度 {current_avg_accuracy:.2f}% 低于目标 {self.target_accuracy}%，启动重新训练...")
            self.rename_checkpoints()
            self.start_training_process()
            print("训练进程已启动（后台运行）")

    def start_training_process(self):
        """启动训练子进程（跨平台兼容）"""
        # 确保没有正在运行的训练进程
        if self.training_process and self.training_process.poll() is None:
            print("终止现有训练进程...")
            self.training_process.terminate()
            self.training_process = None

        # 构建命令行
        # 获取当前脚本所在目录（确保路径正确）
        current_dir = os.path.dirname(os.path.abspath(__file__))
        script_path = os.path.join(current_dir, "trainCe.py")
        cmd = ["python", script_path]
        
        # 跨平台处理：Linux不需要新控制台
        if os.name == 'nt':  # Windows系统
            self.training_process = subprocess.Popen(
                cmd,
                creationflags=subprocess.CREATE_NEW_CONSOLE
            )
        else:  # Linux/Mac系统
            self.training_process = subprocess.Popen(cmd)

        print(f"训练进程已启动（PID: {self.training_process.pid}）")
        self.shared_state['training_in_progress'] = True
        self.shared_state['model_updated'] = False
        self.shared_state['training_start_time'] = time.time()

    def rename_checkpoints(self):
        """重命名旧的检查点文件，如果目标文件已存在则先删除"""
        files_to_rename = [
            ('best_checkpoint.pth', 'old_best_checkpoint.pth'),
            ('latest_checkpoint.pth', 'old_latest_checkpoint.pth')
        ]

        print("\n重命名旧模型检查点:")
        for old_name, new_name in files_to_rename:
            old_path = os.path.join(self.checkpoint_dir, old_name)
            new_path = os.path.join(self.checkpoint_dir, new_name)

            # 如果源文件不存在，跳过
            if not os.path.exists(old_path):
                print(f"  - 警告: 未找到源文件 {old_name}，跳过")
                continue

            # 如果目标文件已存在，先删除
            if os.path.exists(new_path):
                try:
                    os.remove(new_path)
                    print(f"  - 删除已存在的旧文件 {new_name}")
                except Exception as e:
                    print(f"  - 无法删除已存在的文件 {new_name}: {e}")
                    continue  # 如果删除失败，跳过重命名

            # 现在安全重命名
            try:
                os.rename(old_path, new_path)
                print(f"  - 已将 {old_name} 重命名为 {new_name}")
            except Exception as e:
                print(f"  - 重命名 {old_name} 为 {new_name} 失败: {e}")

    def monitor_file_and_predict(self, data_path, result_callback=None, interval=1):
        """监控文件并预测，多进程管理"""
        print("等待数据文件更新...")

        # 初始化文件监控器
        self.watcher = FileWatcher(
            file_path=data_path,
            callback=self.process_updated_data,
            result_callback=result_callback,
            interval=interval
        )

        # 启动监控
        self.watcher.start()

        try:
            # 主循环
            while True:
                time.sleep(1)

                # 检查训练进程状态
                if self.training_process and self.training_process.poll() is not None:
                    # 进程已完成
                    self.shared_state['training_in_progress'] = False
                    self.training_process = None
                    print("训练进程已完成")

                # 定期打印状态
                current_time = time.time()
                if int(current_time) % 3600 == 0:  # 每分钟打印一次
                    status = "训练" if self.shared_state.get('training_in_progress', False) else "预测"
                    accuracy = self.shared_state.get('last_accuracy', 0)
                    print(f"系统状态: {status} | 最近精度: {accuracy:.2f}% | 预测次数: {self.prediction_count}")

        except KeyboardInterrupt:
            print("\n停止监控...")
            self.watcher.stop()

            # 终止训练进程 - 只有在训练进程存在时才终止
            if self.training_process and self.training_process.poll() is None:
                print("终止训练进程...")
                self.training_process.terminate()
                self.training_process.wait()  # 等待进程结束
                print("训练进程已终止")

    def _reload_model(self):
        """重新加载模型参数，支持多进程环境"""
        try:
            # 显式释放现有模型资源
            if hasattr(self, 'model'):
                del self.model
                torch.cuda.empty_cache()  # 清除GPU缓存

            # 检查点检测机制更新
            old_best_path = os.path.join(self.checkpoint_dir, 'old_best_checkpoint.pth')
            best_path = os.path.join(self.checkpoint_dir, 'best_checkpoint.pth')

            # 优先级：新训练模型 > 旧模型备份
            if os.path.exists(best_path):
                checkpoint_path = best_path
                print(f"使用新训练的模型: {best_path}")
            elif os.path.exists(old_best_path):
                checkpoint_path = old_best_path
                print(f"使用旧的备份模型: {old_best_path}")
            else:
                # 尝试使用其他可能的检查点
                latest_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pth')
                if os.path.exists(latest_path):
                    print(f"警告: 未找到最佳检查点，使用最新检查点: {latest_path}")
                    checkpoint_path = latest_path
                else:
                    raise FileNotFoundError(f"未找到任何检查点文件: {self.checkpoint_dir}")

            print(f"加载检查点文件: {checkpoint_path}")

            # 重新初始化模型
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

            # 初始化模型
            self.model = CePINN(
                input_size=9,
                hidden_layers=[64, 32],
                output_size=1,
                activation="Tanh",
                calib_initial=self.config['calibration_parameters'],
                fixed_params=self.config['fixed_parameters']
            ).to(self.device)

            # 加载模型参数
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)

            # 处理可能的旧检查点格式
            if 'qm' in checkpoint:
                self.model.qm.data = checkpoint['qm'].to(self.device)
            if 'Kl' in checkpoint:
                self.model.Kl.data = checkpoint['Kl'].to(self.device)
            if 'bl' in checkpoint:
                self.model.bl.data = checkpoint['bl'].to(self.device)

            # 获取校准参数
            self.calib_params = {
                'qm': self.model.qm.item(),
                'Kl': self.model.Kl.item(),
                'bl': self.model.bl.item()
            }

            # 更新历史平均参数
            self.history_avg_params = self._load_history_avg_params(self.history_data_path)

            print("模型重新加载完成！")
            return True
        except Exception as e:
            print(f"重新加载模型失败: {e}")
            # 尝试回退到初始模型
            try:
                print("尝试使用初始配置重建模型...")
                self.model = CePINN(
                    input_size=9,
                    hidden_layers=[64, 32],
                    output_size=1,
                    activation="Tanh",
                    calib_initial=self.config['calibration_parameters'],
                    fixed_params=self.config['fixed_parameters']
                ).to(self.device)
                return True
            except Exception as e2:
                print(f"重建模型失败: {e2}")
                return False

    def predict_from_dict(self, data_dict):
        """
        直接从数据字典进行预测

        Args:
            data_dict (dict): 包含输入参数的字典，键包括:
                'Co1', 'Co2', 'amh', 'Ly1', 'Ly2', 'datatime'

        Returns:
            dict: 预测结果字典
        """
        try:
            # ===== 提取输入参数 =====
            # 检查必需的列
            required_keys = ['Co1', 'Co2', 'amh', 'Ly1', 'Ly2']
            if not all(key in data_dict for key in required_keys):
                missing = [key for key in required_keys if key not in data_dict]
                raise ValueError(f"数据字典中缺少必需的键: {missing}")

            # 转换数据格式
            inputs = torch.tensor([
                [data_dict['Co1'],
                 data_dict['Co2'],
                 data_dict['amh'],
                 data_dict['Ly1'],
                 data_dict['Ly2']]
            ], dtype=torch.float32, device=self.device)

            # 目标Ce值
            targets = torch.tensor([self.fixed_ce_value], dtype=torch.float32, device=self.device)

            # ===== 求解反问题 =====
            initial_guess = torch.tensor(self.history_avg_params,
                                         dtype=torch.float32, device=self.device)
            opt_params = self.solve_inverse_problem(
                inputs=inputs,
                targets=targets,
                initial_guess=initial_guess
            )

            # ===== 验证计算结果 =====
            with torch.no_grad():
                full_inputs = torch.tensor([
                    [data_dict['Co1'], data_dict['Co2'], data_dict['amh'],
                     opt_params[0], opt_params[1], opt_params[2], opt_params[3],
                     data_dict['Ly1'], data_dict['Ly2']]
                ], dtype=torch.float32, device=self.device)

                ce1_pred, ce2_pred = self.compute_physics_separate(full_inputs, self.model)
                # 获取物理约束计算的Ce值
                physics_ce = compute_physics(full_inputs, self.model).item()
                # 获取神经网络预测的Ce值
                nn_ce = self.model(full_inputs).item()
                # 按照比例计算最终的validation_ce
                validation_ce = self.nn_weight * nn_ce + self.physics_weight * physics_ce

            # ===== 计算精度 =====
            mape = abs(validation_ce - self.fixed_ce_value) / self.fixed_ce_value
            accuracy = (1 - mape) * 100.0

            # ===== 输出结果 =====
            current_time = time.strftime("%H:%M:%S", time.localtime())
            data_time = data_dict.get('datatime', 'N/A')

            # 对832加药量只保留整数部分
            L8321_int = int(opt_params[0])
            L8322_int = int(opt_params[1])
            
            # 对821加药量先乘以1000再保留整数部分
            L8211_int = int(opt_params[2] * 1000)
            L8212_int = int(opt_params[3] * 1000)
            
            # 构建结果字典
            prediction_results = {
                "timestamp": current_time,
                "data_time": data_time,
                "L8321": float(L8321_int),
                "L8322": float(L8322_int),
                "L8211": float(L8211_int),
                "L8212": float(L8212_int),
                "Ce1": float(ce1_pred.item()),
                "Ce2": float(ce2_pred.item()),
                "mixed_Ce": float(validation_ce),
                "accuracy": float(accuracy),
                "target_ce": float(self.fixed_ce_value),
                "target_accuracy": float(self.target_accuracy)
            }

            return prediction_results

        except Exception as e:
            print(f"预测过程中出错: {str(e)}")
            return {"error": str(e)}

if __name__ == "__main__":

    # 历史数据文件路径
    HISTORY_DATA_PATH = 'C:\\Users\\admin\\Desktop\\Cepred\\Cedata\\trainCedata.xlsx'

    # 创建求解器
    solver = InverseProblemSolver(history_data_path=HISTORY_DATA_PATH)

    # 设置开始进行精度评估所需要的预测次数
    solver.min_predictions_for_eval = 1

    # 实时处理数据
    data_path = '/home/Cepred/Cedata/simcod.xlsx'
    

    # 返回预测值的函数
    def pred_result(result_dict):
        """处理预测结果的回调函数"""
        print("\n===== 主程序收到预测结果 =====")
        # 读取时间信息
        timestamp = result_dict['timestamp']  # 处理时间
        data_time = result_dict['data_time']  # 数据时间

        # 读取加药量预测值
        L8321 = result_dict['L8321']  # 832#1加药量
        L8322 = result_dict['L8322']  # 832#2加药量
        L8211 = result_dict['L8211']  # 821#1加药量
        L8212 = result_dict['L8212']  # 821#2加药量

        # 读取Ce预测值
        Ce1 = result_dict['Ce1']  # 1#池Ce值
        Ce2 = result_dict['Ce2']  # 2#池Ce值
        mixed_Ce = result_dict['mixed_Ce']  # 混合Ce值
        target_ce = result_dict['target_ce']  # 目标Ce值

        # 读取精度信息
        accuracy = result_dict['accuracy']  # 当前预测精度
        target_accuracy = result_dict['target_accuracy']  # 目标精度

        # 打印结果,验证是否读取到返回值
        print(f"时间: {timestamp} | 数据时间: {data_time}")
        print(f"加药量预测: 832#1={L8321:.0f}, 832#2={L8322:.0f}")
        print(f"          821#1={L8211:.0f}, 821#2={L8212:.0f}")
        print(f"预测Ce值: 1#池={Ce1:.2f}, 2#池={Ce2:.2f}")
        print(f"混合Ce: {mixed_Ce:.2f} (目标: {target_ce:.2f})")
        print(f"精度: {accuracy:.2f}% (目标: {target_accuracy}%)")
        print("=" * 50)
    # 请在上面的函数中调用需要的值

    # 启动文件监控和预测
    solver.monitor_file_and_predict(data_path, result_callback=pred_result, interval=1)  # 每1秒检查一次文件更新