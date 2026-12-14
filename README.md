# LG-DDPG：大模型引导的电网安全调度

本项目将深度确定性策略梯度（Deep Deterministic Policy Gradient，DDPG）与风险触发的大语言模型（Large Language Model，LLM）引导相结合，用于电网调度决策。控制器根据线路风险提取局部电网拓扑信息，解析大模型给出的机组调整建议，再通过功率配平、新能源优先调整和动作限幅生成最终调度动作。

本项目保留了研究代码、数据、预训练模型和分析脚本。

## 1. 方法流程

1. 根据电网测量值与预测信息构建状态向量。
2. 由 DDPG 的 Actor 网络生成机组有功功率调整建议。
3. 使用线路负载率阈值 `0.85` 检测风险。
4. 从 `grid_schema.json` 检索风险线路周围的电网拓扑，默认邻域范围为两跳。
5. 在检测到风险时请求大模型返回结构化调度建议，并解析机组调整量。
6. 执行功率配平和新能源优先调整，最后将动作限制在环境允许的范围内。

电网配置包含 54 台发电机组、185 条运行线路，模型描述文件为 `model_jm/SG126.model`。控制规则属于启发式调度策略；动作限幅本身不代表对全局潮流可行性的严格保证。

## 2. 项目结构

```text
LLM_DDPG/
├── README.md                       # 项目说明
├── main_ddpg_updated.py             # LG-DDPG 主程序
├── main_ddpg_original.py            # DDPG 对照主程序
├── LLM_Copilot2.py                  # 拓扑检索、风险检测、提示词与 API 请求
├── Re_buffer.py                     # 经验回放缓冲区
├── dispatching_necessity_evaluation.py
├── grid_schema.json                # 电网拓扑及机组属性
├── build_grid_schema_from_model.py  # 将 SG126.model 转换为 JSON
├── yml_creator.py                   # 依赖仿真器的配置生成脚本
├── Environment/                    # 仿真环境封装与状态转移
├── Observation/                    # 电网观测数据结构
├── Reward/                         # 奖励函数
├── utilize/
│   ├── parameters/
│   │   ├── main.yml                # 电网主配置与数据路径
│   │   ├── static.yml
│   │   └── dynamic.yml
│   └── ...                         # 动作约束、预测读取与线路断开等工具
├── sup_p_nor/                       # Actor 网络与监督预训练
├── sup_r_nor/                       # Critic 网络与监督预训练
├── sup_v_nor/                       # 电压相关网络定义
├── data/                           # 电网时序数据与监督学习数据
├── best_model_10/                   # 已提供的预训练模型与预训练损失
├── model_jm/SG126.model             # 电网模型描述
├── example.so                      # 仿真器的 Python 原生扩展
├── lib64/                          # 仿真器依赖的共享库
├── loss_plot/                      # 已保存图表、部分 CSV 日志与绘图脚本
└── score.py                        # 从已有汇总 CSV 中计算指标
```

目录中还保留了 `agent_dqn.py`、`grid_model.py`、`Agent_Supervised.py` 和 `GAN_networks.py` 等历史脚本，它们并非 LG-DDPG 主程序入口。部分辅助脚本使用 PaddlePaddle 等依赖，主控制器采用 PyTorch。

## 3. 运行环境与依赖

### 3.1 平台要求

提供的 `.so` 文件用于 Linux 仿真环境。主程序显式选择 CUDA，并将模型加载到 `cuda`，因此原样运行需要兼容的 NVIDIA GPU、CUDA 运行环境和 PyTorch。

原生扩展中含有 Python 3.6 构建标记，需要核对其 Python 二进制接口（ABI）及 Linux 共享库依赖。新版 Python 不一定能够加载该扩展，应使用匹配的原始环境，或获取重新编译的仿真器扩展。原始代码包没有经过验证的依赖版本锁定文件，因此此处不指定未经核实的精确版本。

### 3.2 Python 依赖

| 依赖包 | 用途 |
|---|---|
| `torch` | Actor/Critic 网络、优化器与模型加载 |
| `numpy` | 数值计算和动作处理 |
| `pandas` | CSV 时序数据读取与结果分析 |
| `PyYAML` | YAML 电网配置读取 |
| `gym` | 动作空间相关工具 |
| `networkx` | 电网拓扑构建与邻域检索 |
| `requests` | 大模型 HTTP 请求 |
| `matplotlib` | 绘图 |
| `seaborn` | 部分绘图脚本 |
| `paddlepaddle` | 可选，仅部分历史 Paddle 脚本使用 |

依赖版本需要与仿真器的 Python ABI、CUDA 环境相匹配。部分历史代码使用 `np.float`，新版 NumPy 已不再支持这一写法；需要选择兼容的历史版本，或另行修改代码。安装上述 Python 包并不等于完成原生仿真器的安装。

### 3.3 工作目录与共享库

配置、数据、模型及日志均使用相对路径，因此应在包含 `main_ddpg_updated.py` 的项目根目录执行命令：

```bash
cd /path/to/LLM_DDPG
export LD_LIBRARY_PATH="$PWD/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

在兼容的 Linux 机器上，可检查原生扩展的类型及依赖：

```bash
file example.so
ldd example.so
```

如有缺失的共享库，应先解决依赖问题，再运行主程序。

## 4. 数据与模型文件

完整代码包包含以下资源：

- **时序数据：** `data/` 中的 `load_p.csv`、`load_q.csv`、`gen_p.csv`、`gen_q.csv`、`gen_v.csv`、`max_renewable_gen_p.csv`，以及支路测量、网损、奖励等 CSV 文件。环境使用的数据路径配置在 `utilize/parameters/main.yml` 中。
- **电网信息：** `grid_schema.json` 和 `model_jm/SG126.model`。
- **Actor 初始化权重：** `best_model_10/pre_training_actor-3000/train_model_p_all_10.pth`。
- **Critic 初始化权重：** `best_model_10/pre_training_critic-1000/train_model_r_all_10.pth`。
- **其他预训练记录：** `pre_training_actor-5000`、`pre_training_critic-100`、`pre_training_critic-100_2` 等目录。

模型加载时，程序会优先查找 `best_model_10/<exp_name>/` 下的 `actor_best_10.pth` 和 `critic_best_10.pth`；对应文件不存在时，分别使用上述预训练权重。现有 `best_model_10` 目录主要保留预训练记录，并未包含论文所有对比、消融实验的完整最终权重与日志。

当前主程序从样本索引 `42312` 开始，每次轨迹最多执行 288 个环境步，也可能提前终止。这里的 288 是步数，不据此推断实际时间长度。若需要声明训练集与评估集相互独立，应进一步核对历史预训练和评估所用的样本索引范围。

## 5. 大模型接口配置

`LLM_Copilot2.py` 支持以下环境变量：

| 环境变量 | 含义 |
|---|---|
| `OPENAI_API_KEY` | 所选兼容 API 服务的访问密钥 |
| `OPENAI_API_BASE` | API 基础地址 |
| `OPENAI_MODEL` | 服务支持的模型标识 |

环境变量配置示例，不包含真实密钥：
```
```bash
export OPENAI_API_BASE="https://your-compatible-provider.example/v1"
export OPENAI_MODEL="your-provider-model-id"
# OPENAI_API_KEY 请在本地终端或服务配置中私下设置。
```

当前辅助模块的默认模型为 `gpt-5-mini-2025-08-07`，请求参数为 `temperature=0.1`、`max_tokens=1000`。研究的实验描述使用 GPT-4o-mini，因此重建实验时应明确指定目标模型。同时，应确认所选模型和服务支持代码中的请求参数。

## 6. 程序入口与输出

以下命令用于说明在已配置的 Linux/CUDA 环境中如何手动启动程序。**两个入口均包含在线学习过程，并会写入结果、保存权重；它们不是只读的评估命令。** 查看已有结果无需运行主程序。

```bash
# LG-DDPG：限制为一个回合，仍包含程序中的学习更新
python main_ddpg_updated.py --exp_name lg_ddpg_run --max_episode 1

# DDPG 对照：同样包含学习更新
python main_ddpg_original.py --exp_name ddpg_run --max_episode 1
```

建议使用新的实验名称，避免与已有日志混合。未指定 `--max_episode` 时，历史默认值为 100000。其他参数包括 `--a_learning_rate`、`--c_learning_rate`、`--gamma`、`--tau`、`--batch_size`、`--update_iteration` 等。

虽然参数解析中有 `--pre_training`，当前主程序内部仍直接设置 `pre_tra = False`，因此仅传入该参数不会启用预训练。

运行结果保存在 `best_model_10/<exp_name>/` 下：

- `test_reward.csv`：轨迹汇总结果。
- `result_online_best_reward.csv`：部分改进结果的汇总记录。
- `result_best_epoch_reward.csv`：选定轨迹的逐步指标。
- `result_online_loss.csv`、`result_loss.csv`：学习损失。
- `actor_best_10.pth`，以及执行相应保存逻辑时的 `critic_best_10.pth`：模型权重。

LG-DDPG 还会在工作目录下写入 `.log`为后缀的日志。该日志文件名在代码中固定，不随 `--exp_name` 变化。

## 7. 查看实验结果

`loss_plot/` 保存了部分 CSV 日志和图表。`score.py` 从汇总 CSV 的最后一条记录中读取数据并计算以下指标：

| 指标 | 原脚本中的计算方式 |
|---|---|
| 累计回报 | `EPRIReward` |
| 累计安全得分 | 线路越限、平衡机组、发电机无功、母线电压四项奖励之和 |
| 平均运行成本 | 累计运行成本除以记录中的 `steps` 值 |
| 平均新能源利用率 | 累计新能源消纳奖励除以记录中的 `steps` 值 |

原脚本使用日志中的 `steps` 字段作为分母。解释平均值前，应核对该字段表示实际步数，还是从零开始的最终步索引；比较历史结果时，不应在未说明的情况下更改计算口径。

查看已有汇总结果时，先将 `score.py` 中的 `file_path` 改为实际存在的 CSV 路径，再执行：

```bash
python score.py
```

`score.py` 当前硬编码的历史实验目录未包含在代码包中。部分绘图脚本也使用历史路径，运行前需要替换为现有 CSV。`loss_plot/metric_caculate.py` 按无表头格式读取数据，而其他日志可能包含表头，应根据文件格式调整读取方式。部分图表使用 SimHei 中文字体，运行机器需要安装该字体或改为本地可用字体。