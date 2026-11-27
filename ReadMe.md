# 工业多变量时间序列生成评价模块（Generation Quality Evaluation）

本模块用于评价无配对的多变量时间序列生成结果，包括统计分布保真度、时间依赖性、跨变量关联性、序列可辨别性、下游软测量数据增强效果及生成效率。所有质量指标统一在**由真实训练集拟合的 Z-score 空间**中计算；通过冻结参考数据、随机种子、核带宽和文件指纹，支持不同生成模型之间的可复现比较。

> 本 README 根据现有六个 Python 文件编写，不修改源码。统计保真度以真实训练窗口为参照，不是对独立真实测试集的生成保真度评估；软测量实验才使用真实验证集与测试集。

## 1. 文件结构与集成方式

```text
<project-root>/
├── <package>/                      # 原项目的 Python 包名
│   ├── data.py                     # 外部依赖：数据读取、切分、标准化、窗口构建
│   ├── utils.py                    # 外部依赖：配置、JSON、SHA-256 工具
│   └── evaluation/                 # 示例子包名，按实际工程替换
│       ├── __init__.py
│       ├── evaluate.py
│       ├── evaluate_zscore.py
│       ├── evaluation_reference.py
│       ├── learned_metrics.py
│       └── quality_metrics.py
├── configs/
│   └── example.yaml
└── runs/
    ├── evaluation/
    └── example_run/
```

上传文件中的 `__init__(1).py`、`evaluate(1).py` 应分别恢复为 `__init__.py`、`evaluate.py`。代码使用包内相对导入，因此不能直接将六个文件作为独立脚本散放执行。

| 文件 | 主要职责 | 核心接口 |
| --- | --- | --- |
| `__init__.py` | 子包初始化，仅包含模块说明 | 无 |
| `quality_metrics.py` | 无配对统计保真度指标、数据及 lag 校验 | `wasserstein_marginal`, `acf_distance`, `lagged_ccf_distance`, `mmd2_rbf` |
| `evaluation_reference.py` | 统一训练参考集、Z-score 参数、MMD 带宽、协议及指纹 | `prepare_reference`, `generation_ratio`, `generation_sample_count` |
| `evaluate.py` | 单次保真度/效率评价、多种子汇总、生成数据溯源 | `evaluate`, `aggregate` |
| `learned_metrics.py` | GRU 判别器、GRU 软测量预测器、早停及增强收益 | `timegan_discriminative`, `soft_sensor_arrays`, `soft_sensor_augmentation` |
| `evaluate_zscore.py` | 联合运行统计指标、判别指标与软测量增强实验 | `evaluate_zscore` |

### 1.1 环境依赖

推荐在原项目的 Python 环境中安装所需依赖：

```bash
pip install numpy scipy scikit-learn joblib torch
```

`data.py` 和 `utils.py` 还可能需要其他依赖（例如配置解析、表格读取依赖），以原项目环境为准。源码未提供固定版本的依赖清单；上面的命令不是完整项目的环境锁定文件。CUDA 版 PyTorch 应按实际驱动和 CUDA 环境安装。

外部接口必须与当前代码兼容：

- `data.py`：`TimeSeriesData`、`validate_zscore_scaler`、`build_scaler`、`chronological_split`、`load_raw_dataframe`、`load_segment_starts`、`window_start_rows`。
- `utils.py`：`file_sha256`、`load_config`、`load_json`。

其中 `load_config` 返回的配置对象须同时支持 `cfg.data` 等属性访问与 `.get()`；`TimeSeriesData` 须提供 `raw`、`dataset_sha256`、`scaler`、`variable_names`、`quality_index`、`num_variables` 等属性。`build_scaler` 应返回已拟合的、与 Z-score 协议一致的 StandardScaler。

## 2. 数据规范

### 2.1 张量与数据切分

| 符号 | 含义 |
| --- | --- |
| $N$ | 窗口数量 |
| $K$ | 变量数量（包括辅助变量和质量变量） |
| $L$ | 时间窗口长度 |
| $X$ | 真实窗口集合，形状 `[N_real, K, L]` |
| $G$ | 生成窗口集合，形状 `[N_gen, K, L]` |
| $h$ | 时间滞后阶数（lag） |

输入统一为 NumPy 三维数组 `[N, K, L]`，即 `BKL`。真实与生成窗口的 `K`、`L` 和变量顺序必须一致；两组数量允许不同，均至少为 2。禁止 NaN、Inf 和非实数类型。CCF 还要求至少两个变量。

真实 CSV 按原文件行序进行时间顺序划分（train/val/test），先切分原始行，再在各分区内通过 `window_start_rows` 构造窗口；存在工况/序列分段时，分段信息交由 `load_segment_starts` 和窗口函数处理。具体分段及切分细节取决于外部 `data.py`，不能由这六个文件单独验证。

### 2.2 统一标准化空间

对每个变量使用真实训练行拟合均值和标准差：

$$
z_{t,k}=\frac{x_{t,k}-\mu_k}{s_k}.
$$

标准化方差采用 `ddof=0`，实际除数使用 scaler 的 `scale_`，避免将零方差变量直接除以零。真实验证集、测试集以及生成数据均使用同一组训练参数。

生成数据读取优先级：

1. `generated_norm.npy`：优先读取归一化结果，要求对应的 `scaler.joblib`。
2. `generated_raw.npy`：在未声明/选择归一化结果时读取原始尺度结果，直接转换到冻结的 Z-score 空间。

支持的尺度映射：

| `scale_mapping` | 处理方法 |
| --- | --- |
| `shared_zscore` | 源 scaler 与冻结 scaler 指纹一致，直接使用 |
| `source_normalized_to_raw_to_zscore` | 使用源 StandardScaler/MinMaxScaler 逆变换，再统一 Z-score |
| `raw_to_zscore` | 原始尺度直接统一 Z-score |

不同源 scaler 必须具有生成时记录的 `scaler_sha256`，否则拒绝转换，需提供可信的原始尺度输出。若同时声明两种文件但归一化文件有问题，代码不会自动回退到 raw 文件。

### 2.3 生成池与评价子集

`evaluation.generation_ratio` 表示 `[真实, 生成]`，默认 `[1, 3]`，会约分为最简整数比。假设真实训练窗口数为 $N_t$，比例为 $a:b$，则参考协议建议的生成数量为：

$$
N_{\mathrm{default}}=\max(2,\lceil N_t b/a\rceil).
$$

`prepare_reference` 将其保存为 `default_generated_count`，但 `evaluate` 不会强制实际生成池达到该数量。

- 真实参考：默认所有真实训练窗口；可用 `evaluation.sample_count` 固定抽样数量。
- 统计保真度：生成池按固定 `subset_seed` 无放回抽取 $\min(N_{\mathrm{pool}},N_{\mathrm{reference}})$ 个窗口，索引排序后记录。生成池不足时不会自动缩减真实参考集；两组数量可能不等。
- 判别实验：从真实训练窗口和生成池按设定比例组成完整组，剩余不完整组样本不参与。
- 软测量增强：使用完整生成池与真实训练窗口拼接，不使用保真度抽样子集，也不会按比例再次裁剪生成池。

## 3. 评价流程

```mermaid
flowchart TD
    A[真实 CSV + 配置] --> B[按时间切分]
    B --> C[真实训练行拟合 Z-score]
    C --> D[冻结训练窗口与 MMD 带宽]
    D --> E[manifest.json + train_windows.npy]
    F[生成 NPY + generation_meta.json] --> G[来源校验与尺度转换]
    E --> G
    G --> H[固定生成评价子集]
    E --> I[统计保真度]
    H --> I
    I --> J[eval_metrics_v2.json]
    F --> K[生成效率]
    K --> L[eval_efficiency_v2.json]
    G --> M[GRU 真假判别]
    G --> N[GRU 软测量增强]
    B --> N
    I --> O[eval_metrics_zscore_v3.json]
    M --> O
    N --> O
    J --> P[多种子统计汇总]
```

## 4. 统计保真度指标（`quality_metrics.py`）

四项主指标均为无配对评价，不要求真实窗口与生成窗口一一对应。通常数值越低越好。

| JSON 字段 | 指标名称 | 评价维度 | 方向 |
| --- | --- | --- | --- |
| `WD` | Marginal Wasserstein-1 Distance | 单变量边缘分布 | ↓ |
| `ACF_Dist` | Autocorrelation Distance | 变量内部时间依赖 | ↓ |
| `CCF_Dist` | Lagged Cross-correlation Distance | 跨变量同期及滞后关联 | ↓ |
| `MMD2` | RBF Maximum Mean Discrepancy Squared | 完整窗口联合分布 | ↓ |

### 4.1 WD：边缘 Wasserstein 距离

对每个变量，将所有窗口和时间点展平，再计算一维 Wasserstein-1 距离，最后在变量维度平均：

$$
D_{\mathrm{WD}}=\frac1K\sum_{k=1}^{K} W_1(
\{X_{i,k,t}\}_{i,t},\{G_{j,k,t}\}_{j,t}).
$$

调用 SciPy `wasserstein_distance`。该指标不直接衡量时间顺序或跨变量依赖。

### 4.2 ACF-Dist：自相关距离

对每个窗口和变量先沿时间去均值。令 $\tilde x_t=x_t-\bar x$，则：

$$
r(h)=\frac{\sum_{t=0}^{L-h-1}\tilde x_t\tilde x_{t+h}}
{\sum_{t=0}^{L-1}\tilde x_t^2}.
$$

分母使用完整窗口能量，不按 $L-h$ 作额外修正。对真实和生成窗口分别求 ACF 均值，再对变量和 lag 的绝对差取平均：

$$
D_{\mathrm{ACF}}=\frac1{K|\mathcal H_A|}
\sum_k\sum_{h\in\mathcal H_A}
|\overline r^X_k(h)-\overline r^G_k(h)|.
$$

默认 lag 为 1–8，要求每个 lag 满足 `1 <= h < L`。能量不大于 `1e-12` 的窗口变量，其 ACF 系数设为 0，同时记录常量窗口比例。若某生成变量的常量窗口比例至少 0.5 且高于真实比例，则记录为退化变量（诊断提示，不直接修改指标）。

### 4.3 CCF-Dist：滞后跨变量相关距离

代码不是逐窗口计算 Pearson 再平均，而是将同一滞后下所有窗口的合法时间对汇集为二维矩阵，计算早期变量 $k$ 与晚期变量 $j$ 的 Pearson 相关系数：

$$
C_{kj}(h)=\mathrm{Corr}_{i,t}(x_{i,k,t},x_{i,j,t+h}).
$$

对所有有序非对角变量对（$k\ne j$）和指定 lag 求平均绝对差：

$$
D_{\mathrm{CCF}}=\frac{1}{|\mathcal H_C|K(K-1)}
\sum_{h\in\mathcal H_C}\sum_{k\ne j}|C^X_{kj}(h)-C^G_{kj}(h)|.
$$

默认 lag 为 `0` 和不超过 `L-1` 的 1–8。`h=0` 衡量同期相关；正 lag 衡量滞后关系。排除对角线，避免重复计入变量自身自相关；保留有序对，正 lag 下两个方向一般不同。常量变量或相关系数分母无效时记为 0，相关系数裁剪到 [-1,1]，并记录常量变量索引。

额外诊断字段：

- `CCF0_Dist`：零滞后距离（未配置 lag 0 时为 null）。
- `CCF_positive_lags_Dist`：已配置正滞后的平均距离。
- `CCF_lag1_8_Dist`：仅当正 lag 恰好为 1–8 时生成。
- `CCF_by_lag`：逐 lag 距离。
- `ccf_constant_variables_by_lag`：真实/生成早期与晚期常量变量索引（从 0 开始）。

### 4.4 MMD²：固定 RBF 核的 U-statistic 形式

将窗口展平为 $KL$ 维向量。核函数定义为：

$$
k(x,y)=\exp(-\gamma\|x-y\|_2^2),\qquad
\gamma=\frac1{2\sigma^2}.
$$

对真实样本 $x_1,\ldots,x_n$ 和生成样本 $y_1,\ldots,y_m$：

$$
\widehat{\mathrm{MMD}}^2=
\frac{\sum_{i\ne j}k(x_i,x_j)}{n(n-1)}
+\frac{\sum_{i\ne j}k(y_i,y_j)}{m(m-1)}
-\frac{2\sum_{i,j}k(x_i,y_j)}{nm}.
$$

带宽只在真实训练窗口的固定子集上拟合，采用不同索引窗口之间欧氏距离的中位数。若中位数为 0，则改用正距离中位数；所有抽样窗口相同则报错。对同一冻结协议，不同生成模型共用同一 $\sigma$ 和 $\gamma$。

核计算按行分块，避免一次构造完整距离矩阵；计算量仍随样本数量二次增长。估计值允许为负，不取平方根、不取绝对值、不裁剪为 0。有限样本负值不意味着真实总体 MMD² 为负，也不应将微小负值机械地视作更强的生成能力。重叠窗口存在依赖，因此这里使用的是 **U-statistic 形式**，不额外承诺独立样本条件下的无偏性。

## 5. 学习型评价（`learned_metrics.py`）

### 5.1 Discriminative Score

使用 TimeGAN 风格的后验判别任务，但本实现不是其官方评价代码的逐行复现。

- 模型：单层 GRU → 最后隐藏状态 → Linear（单个 logit）。
- 真实样本仅来自原始训练窗口；生成样本来自生成池。
- 按 `generation_ratio` 组成完整组，固定随机种子打乱并拆分判别器 train/val/test，三者的窗口索引不交叉。
- 损失：真实类平均 BCE 与生成类平均 BCE 之和；优化器 Adam。
- 验证损失早停，恢复最优模型后，在判别器内部测试集计算真实类/生成类准确率。

$$
A_{\mathrm{bal}}=\frac{A_{\mathrm{real}}+A_{\mathrm{gen}}}{2},\qquad
DS=|A_{\mathrm{bal}}-0.5|.
$$

`Discriminative_Score` 取多个判别器训练种子的 DS 均值，范围为 [0,0.5]，越接近 0 越难区分。但判别器训练不足也可能使 DS 偏低，必须结合其他指标解释。

默认：种子 `[0,1,2]`，隐藏维度 `K//2`，最多 2000 steps，batch_size 参数 128，学习率 0.001，每 50 步验证，早停 patience 10 次验证。实际真假 batch 大小按比例组动态确定，不保证总 batch 为 128。

### 5.2 Soft-sensor Augmentation：软测量数据增强

以窗口末端质量变量为预测目标。默认使用 `TimeSeriesData.quality_index` 指定的质量列，可通过 `target_columns` 指定多个目标列；若数据最后一列是质量变量，请确保外部 `data.py` 的 `quality_index` 正确。

设窗口中辅助变量为 $p_t$，质量变量为 $q_t$，可用性标志为 $a_t$：

$$
u_t=[p_t,q_{t-1},a_t],\quad t=0,\ldots,L-1.
$$

首个时刻的历史质量用 0 填充且 $a_0=0$；其余时刻 $a_t=1$。标签为 $q_{L-1}$。因此末端当前辅助变量参与预测，而末端当前质量变量不进入输入；这是当前时刻质量估计，不是仅使用截至上一时刻信息的未来预测。

| 实验组 | 训练数据 | 验证/测试 |
| --- | --- | --- |
| `real_only` | 真实训练窗口 | 真实 val/test |
| `real_plus_synthetic` | 真实训练窗口 + 完整生成池 | 同一真实 val/test |
| `persistence` | 无需训练，直接使用 $q_{L-2}$ | 同一真实 test |

两组学习模型均为 GRU + Linear，使用相同种子、超参数和真实验证 MSE 早停策略。每轮更新批次数上限按真实训练量计算（`ceil(N_train/batch_size)`）；增强组每轮从混合数据随机抽样，不必遍历完整混合数据。早停可能导致实际优化步数不同。

每个目标单独报告：

$$
\mathrm{MAE}=\frac1n\sum_i|y_i-\hat y_i|,\quad
\mathrm{RMSE}=\sqrt{\frac1n\sum_i(y_i-\hat y_i)^2},
$$

$$
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.
$$

目标为常量时 $R^2$ 输出 null。全部误差指标在训练 Z-score 空间计算，不是工业原始单位的误差。

增强收益定义：

- `gain.MAE = MAE_real_only - MAE_real_plus_synthetic`
- `gain.RMSE = RMSE_real_only - RMSE_real_plus_synthetic`
- `gain.R2 = R2_real_plus_synthetic - R2_real_only`

三项收益均为正值时表示增强取得改善。按学习型评价种子汇总均值及样本标准差 `ddof=1`；只有一个种子时标准差为 null。该种子波动不等于生成模型多次独立训练的波动。

默认：隐藏维度 32、40 epochs、patience 8、batch_size 64、学习率 0.001；Adam + MSE，梯度裁剪最大范数 1.0。

## 6. 配置示例

以下 YAML 是依据源码可见配置字段构造的**评价配置示例**，不是完整训练配置；路径、列数、切分和窗口参数应与原项目实际设置一致。

```yaml
data:
  path: data/example.csv
  num_variables: 8
  seq_len: 32
  stride: 1
  split: [0.7, 0.1, 0.2]

evaluation:
  generation_ratio: [1, 3]
  training_seeds: [0, 1, 2, 3, 4]
  subset_seed: 0
  stride: 1
  sample_count: null
  acf_lags: [1, 2, 3, 4, 5, 6, 7, 8]
  ccf_lags: [0, 1, 2, 3, 4, 5, 6, 7, 8]
  mmd_bandwidth_seed: 0
  mmd_bandwidth_max_windows: 2000
  mmd_block_size: 256
  learned_metrics:
    seeds: [0, 1, 2]
    discriminator:
      steps: 2000
      validation_interval: 50
      patience: 10
    soft_sensor:
      hidden_size: 32
      epochs: 40
      patience: 8
      batch_size: 64
      lr: 0.001
      # target_columns: ["实际CSV质量列名"]
```

| 配置项（`evaluation` 下） | 默认值/行为 |
| --- | --- |
| `generation_ratio` | `[1,3]`，正整数比 |
| `training_seeds` | `[0,1,2,3,4]`；兼容旧字段 `seeds` |
| `stride` | `cfg.data.stride` |
| `sample_count` | null，真实训练参考窗口全量；显式设置时不得超过可用数量 |
| `subset_seed` | 0 |
| `acf_lags` | 1–8；兼容旧字段 `lags`，短窗口需手动调整 |
| `ccf_lags` | 0 至 min(8,L-1) |
| `mmd_bandwidth_seed` | 0 |
| `mmd_bandwidth_max_windows` | 2000，实际取可用训练窗口数与此值的较小者 |
| `mmd_block_size` | 256 |
| `learned_metrics.seeds` | `[0,1,2]`，至少一个不重复的非负整数 |
| `learned_metrics.soft_sensor.target_columns` | 默认质量列；必须是有效、不重复且未覆盖全部变量的 CSV 列名 |

注意：`data.seq_len` 至少 2，默认 ACF lag 1–8 实际要求 `L >= 9`。学习型实验要求真实各分区至少两个合法窗口，且判别器分组后各分区至少两个完整组。真实训练与生成样本比例、时间切分及窗口构建策略应跨方法保持一致。

## 7. 生成结果目录与元数据契约

```text
runs/example_run/
├── generation_meta.json      # 必需
├── generated_raw.npy         # 与 normalized 输出至少提供一种
├── generated_norm.npy        # 如果选择此文件，须有 scaler.joblib
├── scaler.joblib
├── vae_meta.json             # 可选，按实际模型提供
├── ct_meta.json              # 可选
├── vae_best.pt               # 可选，本模块不加载模型权重
├── ct_best.pt
└── baseline_best.pt
```

下面为直接使用 `generated_raw.npy` 的最小示意（可完成单次评价的元数据结构，不代表完整溯源）：

```json
{
  "method": "ExampleGenerator",
  "generation_type": "example",
  "seed": 0,
  "layout": "BKL",
  "variable_names": ["x1", "x2", "x3", "x4", "x5", "x6", "x7", "quality"],
  "num_samples": 100,
  "shape": [100, 8, 32],
  "outputs": {
    "generated_raw.npy": [100, 8, 32]
  }
}
```

必须将变量名、样本数量、形状、方法名称与实际生成文件一致。生成类型是实际采样方式的标识，不应凭空填写。若使用 ICT，采样日程从 `sigmas` 读取；其他类型从 `sampling_steps` 或 `ddpm_steps` 读取；`prior` 类型会跳过 denoiser checkpoint 记录。

正式复现实验还应由训练/生成脚本自动写入：

| 字段 | 含义 |
| --- | --- |
| `training_data` | 真实训练数据元信息，包括 `num_rows`, `num_variables`, `variable_names`, `seq_len`, `split`, `split_sizes`, `dataset_sha256`；如有分段还需 `segment_start_rows` |
| `denoiser_training_data` | 去噪器训练数据元信息（如适用） |
| `outputs_sha256` | 生成文件名到 SHA-256 的映射 |
| `scaler_sha256` | 生成时使用的 scaler 文件 SHA-256（归一化输出适用） |
| `normalization` | 源归一化标识，如 `z_score` |
| `training_seeds` | 各训练组件的 seed 映射，组件名为 `vae`, `denoiser`, `baseline` |
| `vae_checkpoint_sha256` | VAE 权重文件指纹 |
| `ct_checkpoint_sha256` | 去噪器权重文件指纹 |
| `baseline_checkpoint_sha256` | 基线模型权重指纹 |
| `sigmas` / `sampling_steps` / `ddpm_steps` | 采样计划，按实际方法选择 |
| `sampler` | 可选采样器标识 |
| `efficiency` | 生成阶段实测效率信息 |

`training_data` 缺失时可尝试从 `vae_meta.json` 的 `data` 获取。缺少训练数据或生成文件的生成时指纹会记录警告；单次评价可能继续执行，多种子聚合则对 checkpoint 指纹有更严格要求。已有权重文件若与记录的 SHA-256 不一致将报错，但缺少权重文件时不一定报错，因此记录存在不等价于全部来源经过重新验证。

## 8. 使用方法

从项目根目录运行。以下用 `your_package.evaluation` 表示实际评价子包的完整 Python 导入路径，**请将其替换为你的工程包名**。如使用 Windows PowerShell，可直接执行各单行命令。

### 8.1 冻结评价参考（建议首次先执行）

```bash
python -m your_package.evaluation.evaluate --config configs/example.yaml --prepare
```

默认生成：

```text
runs/evaluation/<CSV文件stem>-<protocol_id前16位>/
├── manifest.json
└── train_windows.npy
```

同一数据及协议会复用已有参考，并检查冻结文件一致性。参考包含真实训练窗口、窗口索引、切分边界、归一化参数、MMD 固定带宽、训练种子和文件指纹。使用 `--reference-root` 可以指定其他目录。后续命令也应使用同一参考根目录。

### 8.2 单次生成保真度与效率

```bash
python -m your_package.evaluation.evaluate --config configs/example.yaml --run-dir runs/example_run
```

在该运行目录输出：

- `eval_metrics_v2.json`：四项统计指标、常量/退化诊断及协议与生成来源信息。
- `eval_efficiency_v2.json`：生成效率及来源指纹。

不需要 GPU，也不训练判别器或软测量模型。若参考尚未生成，会先准备参考。

### 8.3 统计指标 + 判别器 + 下游软测量

```bash
python -m your_package.evaluation.evaluate_zscore --config configs/example.yaml --run-dir runs/example_run --device cuda
```

CPU 版本：

```bash
python -m your_package.evaluation.evaluate_zscore --config configs/example.yaml --run-dir runs/example_run --device cpu --cpu-threads 4
```

默认 `--device cpu`、`--cpu-threads 1`。输出 `runs/example_run/eval_metrics_zscore_v3.json`，可通过 `--output` 指定其他 JSON 文件。请求 CUDA 但不可用时将报错，不自动切换 CPU。此入口不会单独生成 `eval_efficiency_v2.json` 或 `eval_metrics_v2.json`；如需这两个文件还须执行 8.2。

### 8.4 多种子正式统计

先对每个运行目录执行 8.2，再汇总。

独立训练种子（默认使用配置中的五个 seed）：

```bash
python -m your_package.evaluation.evaluate --config configs/example.yaml --aggregate runs/seed0 runs/seed1 runs/seed2 runs/seed3 runs/seed4 --aggregate-mode training --output runs/summary_training.json
```

固定权重、不同生成种子：

```bash
python -m your_package.evaluation.evaluate --config configs/example.yaml --aggregate runs/sample0 runs/sample1 runs/sample2 runs/sample3 runs/sample4 --aggregate-mode sampling --output runs/summary_sampling.json
```

| 模式 | 种子来源 | checkpoint 要求 |
| --- | --- | --- |
| `training` | 各组件训练 seed，每次运行内部一致 | 每个组件在不同运行之间的哈希均不同 |
| `sampling` | `generation_meta.json` 的生成 seed | 每个组件在所有运行中使用同一哈希 |

两种模式均要求种子集合完全匹配 `evaluation.training_seeds`，至少两个不同种子；方法、生成类型、采样计划、采样器、代码指纹及协议一致；生成池哈希各不相同，checkpoint 组件集合相同且有哈希记录。

对每项统计指标输出 `mean` 与 `sample_std`（`ddof=1`）。当前 `aggregate` 只汇总 `eval_metrics_v2.json` 中的四项统计指标，**不汇总 learned metrics 或效率**；如论文需要生成模型跨训练种子的 DS/软测量/效率统计，需另外实现汇总逻辑并明确统计层级。

### 8.5 直接从 Python 调用

```python
from your_package.utils import load_config
from your_package.evaluation.evaluate import evaluate
from your_package.evaluation.evaluate_zscore import evaluate_zscore
from your_package.evaluation.evaluation_reference import prepare_reference

cfg = load_config("configs/example.yaml")
manifest, real, path = prepare_reference(cfg)
quality = evaluate(cfg, "runs/example_run")
full = evaluate_zscore(cfg, "runs/example_run", device="cpu")
```

单独调用指标函数（输入需已经处在相同标准化空间）：

```python
import numpy as np
from your_package.evaluation.quality_metrics import (
    wasserstein_marginal, acf_distance,
    lagged_ccf_distance, mmd2_rbf,
)

real = np.load("real_zscore.npy", allow_pickle=False)
gen = np.load("generated_zscore.npy", allow_pickle=False)

wd = wasserstein_marginal(real, gen)
acf = acf_distance(real, gen, list(range(1, 9)))
ccf = lagged_ccf_distance(real, gen, list(range(9)))
# 使用同一数据集冻结 manifest 中记录的带宽
mmd = mmd2_rbf(real, gen, sigma=manifest["mmd_bandwidth"]["sigma"])
```

以上指标调用示例假设 `L >= 9`，且已在同一 Python 会话中获得 `manifest`。

## 9. 输出文件说明

| 文件 | 协议/用途 |
| --- | --- |
| `manifest.json` | `generation_quality_zscore_train_v5`，冻结参考协议 |
| `train_windows.npy` | 冻结的真实训练参考窗口（不一定为全量） |
| `eval_metrics_v2.json` | 同一统计协议，包含四项保真度指标及诊断 |
| `eval_efficiency_v2.json` | 生成效率记录 |
| `eval_metrics_zscore_v3.json` | `generation_quality_zscore_train_learned_v5`，增加学习型评价设置与结果 |
| 自定义汇总 JSON | 多种子统计，含 `seed_mode`, `seeds`, `runs`, `quality` |

`eval_metrics_zscore_v3.json` 的主要结构（省略溯源和诊断字段）：

```text
protocol_version
protocol_id
settings
normalization
generation
n_real / n_gen
WD / ACF_Dist / CCF_Dist / MMD2
Discriminative_Score
discriminative
  score: {mean, sample_std}
  per_seed
  n_real / n_synthetic
  real_split_indices / synthetic_split_indices
soft_sensor_augmentation
  target_metrics
    <目标列名>
      real_only
        MAE / RMSE / R2: {mean, sample_std}
      real_plus_synthetic
        MAE / RMSE / R2: {mean, sample_std}
      gain
        MAE / RMSE / R2: {mean, sample_std}
      persistence
        MAE / RMSE / R2
  per_seed
  n_real_train / n_synthetic_train
  n_validation / n_test
  max_optimizer_steps_per_fit
```

生成效率来自生成元数据中的 `efficiency`；如果没有，则尝试读取旧字段（标记 `legacy_reported`）。可包含 NFE、生成耗时、GPU 峰值显存、设备、batch_size、计时范围等。仅当耗时为有限正数时计算 `windows_per_second = 完整生成池数量 / 生成耗时`。本评价模块不重新测量生成耗时，也不强制不同模型采用相同计时范围。

## 10. 常见问题与论文复现注意事项

| 现象 | 检查项 |
| --- | --- |
| `attempted relative import ...` | 恢复真实包结构，用 `python -m`，不要直接执行 `.py` |
| `ModuleNotFoundError` | 检查项目父包、`data.py`、`utils.py` 和安装环境 |
| `[N,K,L]` / 形状报错 | 检查转置、变量数量、窗口长度、样本数 |
| `ACF lags must ...` | 缩短 lag 范围，所有 ACF lag 必须小于 L |
| scaler 指纹错误 | 核对生成时保存的 scaler 与 SHA-256，不要重新拟合替代 |
| 数据或协议不一致 | 检查 CSV、列顺序、切分、stride、分段和评价配置 |
| MMD 带宽拟合失败 | 检查真实训练窗口是否全部相同 |
| 判别器分组样本不足 | 增加实际生成池/训练窗口或调整合理比例及切分 |
| `Duplicate ... seed` / checkpoint 错误 | 核对训练种子、生成种子、权重哈希与聚合模式 |
| `R2: null` | 检查真实测试目标是否为常量 |
| CUDA unavailable | 检查 PyTorch CUDA 环境或改用 `--device cpu` |

正式实验应特别关注以下边界：

1. **统一评价协议。** 同一数据集的不同方法共享真实参考、变量顺序、窗口长度、随机子集策略、MMD 带宽、生成数量及标准化参数。生成池不足可能导致统计样本量不同；代码允许这种情况，但论文公平对比宜预先统一生成量。
2. **明确训练参考与测试参考。** 四项统计指标和判别器以真实训练窗口为基础，不能写成在独立测试集验证了生成保真度。判别器随机划分窗口时，相邻重叠窗口可能分布在不同内部子集；索引不交叉不代表原始时间行不交叉。
3. **识别时间信息可用性。** 软测量使用当前辅助变量和上一时刻真实质量历史，假设质量历史能够及时获得。若工业质量存在较长检测延迟，应先修改输入对齐协议再比较。输出的 `test_target_rows` 为原始测试窗口顺序的末端行索引，而软测量内部会打乱测试窗口；当前只报告聚合指标，未输出可直接逐行对齐的预测数组。
4. **区分种子来源。** 判别器及软测量种子只代表评价模型训练随机性；生成模型独立训练种子和固定权重采样种子必须分别统计。PyTorch 设置了种子，但未显式强制所有 CUDA 运算确定性。
5. **谨慎解释距离。** WD 仅衡量边缘分布，ACF/CCF 主要反映特定二阶统计结构，MMD 使用固定核；不能由单项指标推出全部生成质量，更不能保证下游增强必然有效。常量变量诊断应一并检查。
6. **效率与数据完整性。** 使用同一硬件、batch_size、样本数量及计时范围记录效率；保存原始数据、权重、scaler、生成文件、配置与协议指纹。代码指纹用于溯源，不会自动证明生成过程没有数据泄漏。
7. **评价范围。** 当前没有 DTW、TimeGAN Predictive Score、插补 MAE/RMSE 或显著性检验的实现；软测量 MAE/RMSE/R2 与插补指标不同。不要将未实现的功能写入实验结果说明。

## 11. 建议的论文结果组织

生成保真度主表：

| Method | WD ↓ | ACF-Dist ↓ | CCF-Dist ↓ | MMD² ↓ |
| --- | --- | --- | --- | --- |
| Baseline | — | — | — | — |
| Proposed | — | — | — | — |

学习型评价和下游增强可分别报告 DS、真实数据训练与增强训练的 MAE/RMSE/R²，以及增强收益，注明 Z-score 尺度、评价模型和种子统计口径。采样效率另列 NFE、生成时间、吞吐量和显存，缺失值不得当作 0。上表是报告模板，并非已运行的实验结果。

---

**文档验证范围：** 已读取六个文件并进行 Python 语法树解析。未提供完整项目的 `data.py`、`utils.py`、真实数据、运行目录或训练/生成脚本，因此本文档的完整工程运行命令、外部依赖行为和实验结果未经过端到端运行验证。示例路径、包名、配置数值及列名仅用于展示接口，不是从现有训练配置中读取的真实项目设置。
