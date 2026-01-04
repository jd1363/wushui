import torch
import torch.nn as nn
import os
from torch.utils.data import DataLoader, TensorDataset

try:
    from .utils import load_config, get_loss_function, get_optimizer, get_scheduler
    from .readdataCe import features_tensor, label_tensor
except ImportError:
    from utils import load_config, get_loss_function, get_optimizer, get_scheduler
    from readdataCe import features_tensor, label_tensor

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -------------------- 神经网络定义 --------------------
class CePINN(nn.Module):
    def __init__(self, input_size, hidden_layers, output_size,
                 activation="Tanh", calib_initial=None, fixed_params=None):
        super(CePINN, self).__init__()

        # LSTM层
        self.lstm_layers = nn.ModuleList()
        lstm_input_size = input_size
        for hidden_size in hidden_layers:
            self.lstm_layers.append(
                nn.LSTM(
                    input_size=lstm_input_size,  # 输入特征维度
                    hidden_size=hidden_size,  # 隐藏层神经元数量
                    batch_first=True
                )
            )
            lstm_input_size = hidden_size
        # 输出层与激活函数
        self.fc = nn.Linear(lstm_input_size, output_size)
        self.activation = getattr(nn, activation)()

        # 可学习参数
        calib_initial = calib_initial or {'qm': 0.05, 'Kl': 0.01, 'bl': 0.01}
        # 参与反向传播和优化的可学习参数
        self.register_parameter('qm', nn.Parameter(torch.tensor(calib_initial['qm'], dtype=torch.float32)))
        self.register_parameter('Kl', nn.Parameter(torch.tensor(calib_initial['Kl'], dtype=torch.float32)))
        self.register_parameter('bl', nn.Parameter(torch.tensor(calib_initial['bl'], dtype=torch.float32)))

        # 固定参数
        fixed_params = fixed_params or {'nd': 1.0}
        self.register_buffer('nd', torch.tensor(fixed_params['nd'], dtype=torch.float32))
    # 前向传播流程
    def forward(self, x):
        x = x.unsqueeze(1)
        for lstm in self.lstm_layers:
            x, _ = lstm(x)
            x = self.activation(x)
        x = x[:, -1, :]
        return self.fc(x)

# -------------------- 物理约束计算 --------------------
def compute_physics(inputs, model):
    Co1, Co2, amh, L8321, L8322, L8211, L8212, Ly1, Ly2 = inputs.unbind(dim=1)
    qm, Kl, bl = model.qm, model.Kl, model.bl
    nd = model.nd

    def solve_single_system(Co, Ly, L832, L821):
        """
        根据活性污泥法质量平衡原理：
        进入系统的污染物总量 = 流出系统的污染物总量 + 被微生物降解的污染物量 + 系统内积累的污染物量
        求解单池（1#/2#缺氧池）的COD平衡浓度Ce，对应公式 Ly*Co L= y*Ce + V*r_COD
        V*r_COD:缺氧池单位时间内，微生物降解的 COD 总量
        缺氧池的有效容积
        v=Ly × HRT/1000     V 是  池容积（m³），HRT 是水力停留时间（h），代码中整合为Ly（流量）等效容量
        
        r_COD单位时间、单位体积的混合液中，被微生物降解的 COD 量
        r_COD=(qm*ce/kl+ce)*X*amh        微生物降解速率（mg/(L・h)），代码中通过 Monod 模型转化为与 Ce 相关的项
        X: MLSS 浓度（整合到amh（微生物活性）中）；
        amh: 微生物活性系数（与L821回流流量相关）

        V*r_COD 池每小时降解的总 COD

        将r_COD代入质量平衡公式\(Ly * Co = Ly * Ce + (Ly * HRT/1000) * qm * Ce * X * amh/Kl + Ce

        参数：
        Ly: 进水量（L/h）→ 对应Ly1/Ly2
        Co: 进水COD浓度（mg/L）→ 对应Co1/Co2
        amh: 微生物活性系数（与L821回流流量相关）
        L821: 1系/2系821流量计（m³/h）→ 影响amh
        L832: 加药量（L/h）→ 影响bl（降解辅助系数）
        qm: 最大比降解速率（可学习参数）
        Kl: 半饱和常数（可学习参数）
        bl: 加药辅助系数（可学习参数）
        nd: 固定系数（工艺常数）
        """
         # --------------------------
        # 步骤1：构建质量平衡的“源项S”（整合V×r_COD的常数部分）
        # S 对应公式中 V×r_COD 的非Ce相关项（与微生物活性、加药量、回流相关）
        # --------------------------
        S = (amh * L821 * 1 + bl * L832 * nd) * 1000
         # --------------------------
        # 步骤2：将质量平衡公式转化为二次方程 a*Ce² + b*Ce + c = 0
        # 核心：等价于 Ly×Co = Ly×Ce + (S×qm×Ce)/(Kl + Ce)
        # 交叉相乘整理后得到：
        # Ly×Co×(Kl + Ce) = Ly×Ce×(Kl + Ce) + S×qm×Ce
        # 展开：Ly×Co×Kl + Ly×Co×Ce = Ly×Kl×Ce + Ly×Ce² + S×qm×Ce
        # 移项：Ly×Ce² + (Ly×Kl + S×qm - Ly×Co)×Ce - Ly×Co×Kl = 0
        # （代码中简化了Kl的一次项，工程上常将Kl整合到Ly中，最终简化为如下形式）
        # --------------------------
        a = Kl * Ly
        b = Ly + S * qm * Kl - Co * Kl * Ly
        c = - Co * Ly
        # --------------------------
        # 步骤3：求解二次方程的根（Ce）
        # --------------------------
        a = torch.clamp(a, min=1e-8)
        delta = b ** 2 - 4 * a * c
        delta = torch.clamp(delta, min=0.0)

        sqrt_delta = torch.sqrt(delta)  # 平方根
        Ce_plus = (-b + sqrt_delta) / (2 * a)
        Ce_minus = (-b - sqrt_delta) / (2 * a)

        min_tensor = torch.tensor(0.0, dtype=Co.dtype, device=Co.device)  # 下限约束张量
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
    """
    计算总系统的平衡COD（混沉COD），对应1#+2#池的加权平衡
    """
    # 求解1#池Ce1（对应公式 Ly1×Co1 = Ly1×Ce1 + V1×r_COD1）
    Ce1 = solve_single_system(Co1, Ly1, L8321, L8211)
    # 求解2#池Ce2（对应公式 Ly2×Co2 = Ly2×Ce2 + V2×r_COD2）
    Ce2 = solve_single_system(Co2, Ly2, L8322, L8212)
    # 总系统加权平衡（对应1#+2#池总输入=总输出+总降解）
    return ((Ce1 * Ly1 + Ce2 * Ly2) / (Ly1 + Ly2 + 1e-8)).unsqueeze(1)


# -------------------- 检查点管理 --------------------
def save_checkpoint(model, optimizer, scheduler, epoch, losses, config, path):
    torch.save({
        'model_state_dict': model.state_dict(),
        'qm': model.qm.detach().cpu(),
        'Kl': model.Kl.detach().cpu(),
        'bl': model.bl.detach().cpu(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'losses': losses,
        'config': config,
    }, path)

def load_checkpoint(path, device, config=None):
    if os.path.isfile(path):
        checkpoint = torch.load(path, map_location=device)
        if 'bl' not in checkpoint:
            checkpoint['bl'] = torch.tensor(config['calibration_parameters']['bl'])
        return checkpoint
    return None

# -------------------- 训练器类 --------------------
class EnhancedTrainer:
    # 固化学习率比例系数（此处设置qm为1.0倍）
    CALIB_LR_RATIOS = {
        'qm': 1.0,
        'Kl': 0.1,
        'bl': 0.01,  
    }

    def __init__(self, config_path='C:\\Users\\admin\\Desktop\\Cepred\\configCe.json'):
        self.config = load_config(config_path)
        self.device = device

        # 创建目录
        self.checkpoint_dir = self.config['training_parameters']['checkpoint_dir']
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        # 设置最新和最佳模型的检查点路径
        self.checkpoint_path = os.path.join(self.checkpoint_dir, 'latest_checkpoint.pth')
        self.best_checkpoint_path = os.path.join(self.checkpoint_dir, 'best_checkpoint.pth')
        # 调用三个核心设置方法，完成模型、数据和训练配置
        self.setup_model()
        self.setup_data()
        self.setup_training()

    def setup_model(self):
        # 模型初始化
        self.model = CePINN(
            input_size=9,  # 输入维度 ：9维（对应9个输入特征）
            hidden_layers=[64, 32], # 隐藏层配置 ：2层 LSTM，分别有64和32个神经元
            output_size=1, # 输出维度 ：1维（对应1个输出特征）
            activation="Tanh",  # 激活函数 ：Tanh
            calib_initial=self.config['calibration_parameters'],
            fixed_params=self.config['fixed_parameters']
        ).to(self.device)

        # 加载检查点
        checkpoint = load_checkpoint(self.checkpoint_path, self.device, self.config)
        #  从检查点加载模型状态字典 如果检查点存在，恢复模型状态
        if checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            self.model.qm.data = checkpoint['qm'].to(self.device)
            self.model.Kl.data = checkpoint['Kl'].to(self.device)
            self.model.bl.data = checkpoint['bl'].to(self.device)
            self.start_epoch = checkpoint['epoch'] + 1
            self.losses = checkpoint['losses']
            print(f"Loaded checkpoint from epoch {self.start_epoch}")
        # 如果检查点不存在，初始化训练状态
        else:
            self.start_epoch = 0
            self.losses = {
                'train': {'total': [], 'data': [], 'physics': []},
                'val': {'total': [], 'data': [], 'physics': []}
            }

        # 优化器设置
        # 从配置文件获取基准学习率
        base_lr = self.config['training_parameters']['optimizer']['params']['lr']

        param_groups = [
            # 神经网络权重，使用基础学习率
            {
                'params': [p for n, p in self.model.named_parameters()
                           if n not in ['qm', 'Kl', 'bl']],
                'lr': base_lr,
                'name': 'main_network'
            },
            # qm参数 使用基础学习率×1.0
            {
                'params': self.model.qm,
                'lr': base_lr * self.CALIB_LR_RATIOS['qm'],
                'name': 'qm'
            },
            # Kl参数 使用基础学习率×0.1
            {
                'params': self.model.Kl,
                'lr': base_lr * self.CALIB_LR_RATIOS['Kl'],
                'name': 'Kl'
            },
            # bl参数 使用基础学习率×0.01
            {
                'params': self.model.bl,
                'lr': base_lr * self.CALIB_LR_RATIOS['bl'],
                'name': 'bl'
            }
        ]

        self.optimizer = get_optimizer(
            self.config['training_parameters']['optimizer']['name'],
            param_groups,
            self.config['training_parameters']['optimizer']['params']
        )
        self.scheduler = get_scheduler(
            self.config['training_parameters']['scheduler']['name'],
            self.optimizer,
            self.config['training_parameters']['scheduler']['params']
        )

        # 打印学习率配置
        print("\n=== 学习率配置 ===")
        print(f"基准学习率: {base_lr:.6f}")
        print(f"qm学习率: {base_lr * self.CALIB_LR_RATIOS['qm']:.6f} (x{self.CALIB_LR_RATIOS['qm']})")
        print(f"Kl学习率: {base_lr * self.CALIB_LR_RATIOS['Kl']:.6f} (x{self.CALIB_LR_RATIOS['Kl']})")
        print(f"bl学习率: {base_lr * self.CALIB_LR_RATIOS['bl']:.6f} (x{self.CALIB_LR_RATIOS['bl']})")

    def setup_data(self):   # 数据准备和加载
        # 数据验证
        assert features_tensor.shape[1] == 9, "输入特征应为9维"
        assert label_tensor.shape[1] == 1, "输出目标应为1维"

        # 数据集划分
        split_idx = int(len(features_tensor) * self.config['training_parameters']['train_val_split'])
        # 训练集：前split_idx个样本
        # 验证集：剩余样本
        train_dataset = TensorDataset(features_tensor[:split_idx], label_tensor[:split_idx])
        val_dataset = TensorDataset(features_tensor[split_idx:], label_tensor[split_idx:])

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training_parameters']['batch_size'],
            shuffle=True       # 训练集随机打乱
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training_parameters']['batch_size']
        )
    # 设置训练相关参数
    def setup_training(self):
        # 损失函数设置
        self.data_loss_fn = get_loss_function('MSELoss')    #· 数据损失函数：评估模型预测与真实标签的差距
        self.physics_loss_fn = get_loss_function('MSELoss')  #· 物理损失函数：评估神经网络预测与物理模型预测的差距

        self.best_val_loss = float('inf')
        self.best_combined_loss = float('inf')  # 新增：用于跟踪最佳整合损失
    # 执行一个epoch的训练
    def train_epoch(self):
        self.model.train() # 设置为训练模式
        # 初始化训练损失
        total_loss = 0.0
        accumulated_data_loss = 0.0
        accumulated_physics_loss = 0.0
        # 遍历训练数据加载器中的每个批次
        for inputs, targets in self.train_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            # 清空优化器梯度，避免梯度累积
            self.optimizer.zero_grad()

            # 前向计算
            # 神经网络预测
            preds = self.model(inputs)
            # 物理约束预测
            physics_preds = compute_physics(inputs, self.model)

            # 损失计算
            batch_data_loss = self.data_loss_fn(preds, targets)
            # 物理损失：神经网络预测值与物理模型预测值的差距
            batch_physics_loss = self.physics_loss_fn(preds, physics_preds)
            # 总损失：数据损失和物理损失的加权和
            loss = (self.config['training_parameters']['data_weight'] * batch_data_loss +
                    self.config['training_parameters']['physics_weight'] * batch_physics_loss)

            # 反向传播
            loss.backward()
            # 更新模型参数（包括神经网络权重和物理模型参数qm、Kl、bl）
            self.optimizer.step()

            # 记录损失
            total_loss += loss.item()
            accumulated_data_loss += batch_data_loss.item()
            accumulated_physics_loss += batch_physics_loss.item()

        return (
            total_loss / len(self.train_loader),
            accumulated_data_loss / len(self.train_loader),
            accumulated_physics_loss / len(self.train_loader)
        )
    # 执行一个epoch的验证
    def validate(self):
        self.model.eval() # 设置为评估模式
        total_loss = 0.0
        accumulated_data_loss = 0.0
        accumulated_physics_loss = 0.0
        #初始化预测结果和目标结果列表
        all_preds = []
        all_targets = []

        with torch.no_grad():   #禁用梯度计算
            # 遍历验证数据加载器中的每个批次
            for inputs, targets in self.val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                preds = self.model(inputs)
                physics_preds = compute_physics(inputs, self.model)

                # 累加损失计算
                batch_data_loss = self.data_loss_fn(preds, targets)
                batch_physics_loss = self.physics_loss_fn(preds, physics_preds)
                total_loss += (self.config['training_parameters']['data_weight'] * batch_data_loss +
                               self.config['training_parameters']['physics_weight'] * batch_physics_loss)

                accumulated_data_loss += batch_data_loss.item()
                accumulated_physics_loss += batch_physics_loss.item()
                all_preds.append(preds)
                all_targets.append(targets)

        # 合并预测结果
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)

        return (
            total_loss.item() / len(self.val_loader),
            accumulated_data_loss / len(self.val_loader),
            accumulated_physics_loss / len(self.val_loader),
            all_preds,
            all_targets
        )
    # 训练循环主体
    def train(self):
        for epoch in range(self.start_epoch, self.config['training_parameters']['epochs']):
            # 训练阶段
            train_loss, train_data_loss, train_physics_loss = self.train_epoch()

            # 验证阶段
            val_loss, val_data_loss, val_physics_loss, val_preds, val_targets = self.validate()

            # 学习率调整（修复警告问题）
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(metrics=val_loss)
            else:
                self.scheduler.step()

            # 记录损失
            self.losses['train']['total'].append(train_loss)
            self.losses['train']['data'].append(train_data_loss)
            self.losses['train']['physics'].append(train_physics_loss)
            self.losses['val']['total'].append(val_loss)
            self.losses['val']['data'].append(val_data_loss)
            self.losses['val']['physics'].append(val_physics_loss)

            # 打印信息
            if (epoch + 1) % 500 == 0:
                # 获取当前学习率
                current_lrs = {
                    'main': self.optimizer.param_groups[0]['lr'],
                    'qm': self.optimizer.param_groups[1]['lr'],
                    'Kl': self.optimizer.param_groups[2]['lr'],
                    'bl': self.optimizer.param_groups[3]['lr']
                }
                
                # 计算混合损失
                combined_loss = 0.7 * train_loss + 0.3 * val_loss

                print(f"\nEpoch {epoch + 1}/{self.config['training_parameters']['epochs']}")
                print(f"Train Loss: {train_loss:.2f} (Data: {train_data_loss:.2f}, Physics: {train_physics_loss:.2f})")
                print(f"Val Loss: {val_loss:.2f} (Data: {val_data_loss:.2f}, Physics: {val_physics_loss:.2f})")
                print(f"Combined Loss: {combined_loss:.2f} ")
                print(
                    f"当前学习率  基准: {current_lrs['main']:.2e}, qm: {current_lrs['qm']:.2e}, Kl: {current_lrs['Kl']:.2e}, bl: {current_lrs['bl']:.2e}")
                print(
                    f"参数  qm={self.model.qm.item():.4f}, Kl={self.model.Kl.item():.4f}, bl={self.model.bl.item():.4f}")
                print('-' * 50)

            # 保存检查点
            if (epoch + 1) % self.config['training_parameters']['save_interval'] == 0 and epoch > 1700:
                save_checkpoint(
                    self.model, self.optimizer, self.scheduler,
                    epoch, self.losses, self.config, self.checkpoint_path
                )

                # 保存最佳模型 - 使用整合判定条件
                if combined_loss < self.best_combined_loss:
                    self.best_combined_loss = combined_loss
                    # 同时更新best_val_loss以保持向后兼容性
                    self.best_val_loss = val_loss
                    save_checkpoint(
                        self.model, self.optimizer, self.scheduler,
                        epoch, self.losses, self.config, self.best_checkpoint_path
                    )

# -------------------- 主程序 --------------------
if __name__ == "__main__":
    trainer = EnhancedTrainer()
    trainer.train()
    print("\n训练完成")

    best_checkpoint_path = os.path.join(trainer.checkpoint_dir, 'best_checkpoint.pth')
    print(f"最佳检查点路径: {best_checkpoint_path}")
    best_checkpoint = torch.load(best_checkpoint_path, map_location=device)
    print(f"加载最佳检查点epoch: {best_checkpoint['epoch']}")

    # 加载最佳参数到模型（覆盖当前模型参数）
    trainer.model.load_state_dict(best_checkpoint['model_state_dict'])
    trainer.model.qm.data = best_checkpoint['qm'].to(device)
    trainer.model.Kl.data = best_checkpoint['Kl'].to(device)
    trainer.model.bl.data = best_checkpoint['bl'].to(device)

    

    print(
        f"最佳参数: qm={trainer.model.qm.item():.4f}, Kl={trainer.model.Kl.item():.4f}, bl={trainer.model.bl.item():.4f}")
