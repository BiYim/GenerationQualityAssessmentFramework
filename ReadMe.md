# 生成质量评估

评估沿用 TSGCM 协议。Z-score 统计量与 RBF 核带宽只用真实训练段拟合，参考窗口、抽样索引和数据指纹写进清单。保真度报告包含边际
Wasserstein 距离、ACF 距离、滞后 CCF 距离和 MMD²。完整报告还包含 GRU 判别分数，以及使用生成数据增广后在真实测试集上的软测量
MAE、RMSE 和 R² 变化。

## CCF 与 Soft Sensor 协议

参考协议为 `generation_quality_zscore_train_v6`，`evaluation.ccf_mode` 固定为
`window_centered_pooled_lagged_pearson_offdiag`：CCF 在内部先对每个窗口每个变量沿时间轴去均值，再沿用原 pooled lagged
Pearson 内核与非对角聚合；WD、ACF、MMD² 的输入不变。
学习型协议为 `generation_quality_zscore_train_learned_v7`，`soft_sensor.training_protocol` 固定为
`full_dataset_per_epoch`：只训练 Real-only 与 Real+Synthetic 两组，每组每轮完整遍历本组数据（含尾部不足一个 batch
的批次），早停只用真实验证集，真实测试集只用于最终评价。
报告中的 `ccf_mode`、`training_protocol`、`steps_per_epoch`、`max_optimizer_steps_per_fit` 与各组实际 `optimizer_steps`
记录口径；旧协议报告须另行保存，不能与新结果合并比较。

## 判别分数的随机划分

判别分数只使用两类来源：真实训练集窗口与生成窗口；真实验证/测试窗口和其他来源均不参与。划分与原始 CSV 的时间顺序无关：

1. 以 `evaluation.generation_ratio: [real, generated]` 为一个抽样单元的构成（默认 `[1, 3]`，即每组 1 个真实窗 + 3 个生成窗）。
2. 用 `evaluation.subset_seed` 初始化的单个 `numpy.random.default_rng`，从两个来源池分别**无放回随机抽取** `组数 × 每组个数`
   个样本，并按组配对。
3. 组编号再经同一随机源打乱，按 `evaluation.learned_metrics.discriminator.split_fractions`（默认 `[0.7, 0.15, 0.15]`
   ）依序切成训练/验证/测试；组数用最大余数法分配，保证三者之和等于总组数。
4. 因为整个组被分配到同一个子集，每个子集内真实:生成严格等于 `generation_ratio`；各子集之间无重叠，样本索引随机而非按时间先后选取。报告中的
   `discriminative.split` 记录了来源、策略、种子、比例和各子集组数，可用于复现核验。

配置示例（两份 `configs/*.yaml` 已默认写入）：

```yaml
evaluation:
  generation_ratio: [ 1, 3 ]
  subset_seed: 0
  learned_metrics:
    discriminator:
      split_fractions: [ 0.7, 0.15, 0.15 ]
```

## 评估 TSGCM 生成结果

从仓库根目录运行。将 `<run-dir>` 替换为含 `generation_meta.json` 的生成目录。格式支持 `generated_raw.npy`，或带原始归一化器
`scaler.joblib` 的 `generated_norm.npy`。数组布局为 `[N, C, T]`。

```powershell
python -m projects.evaluation --config projects/evaluation/configs/ironmaking.yaml --prepare
python -m projects.evaluation --config projects/evaluation/configs/ironmaking.yaml --run-dir <run-dir>
python -m projects.evaluation.evaluate_zscore --config projects/evaluation/configs/ironmaking.yaml --run-dir <run-dir>
```

- `--prepare` 将训练参考与清单写到 `runs/evaluation/`。可用 `--reference-root` 指定其他目录。
- `--run-dir` 写出 `eval_metrics_v2.json` 和 `eval_efficiency_v2.json`。
- `evaluate_zscore` 写出 `eval_metrics_zscore_v3.json`，支持 `--device cpu|cuda` 和 `--cpu-threads`。
- 可用 `--aggregate <run-dir> ... --aggregate-mode training|sampling --output <summary.json>` 汇总保真度均值和样本标准差。种子列表由
  `evaluation.training_seeds` 配置。

两个数据集配置保留 TSGCM 的窗口、时间切分和目标列设置。MiningProcess 的断点与 CSV 的 SHA-256 绑定，评价窗不会跨过断点。

## 评估 VCT-TimeSeries 生成结果

MS-VCT、iCT、TimeGAN、TimeVAE、Diffusion-TS 和 TransFusion 的 `infer.py` 默认执行完整评价，可用 `--no-evaluate`
跳过。在对应模型目录运行以下命令可重新评价已有窗口。

```powershell
python evaluate.py --config configs/ironmaking.yaml --generated-dir results/ironmaking
```

模型入口按模型配置的通道顺序、窗口和时间切分创建参考。它校验 `generation_metadata.json`，读取 `generated_original.npy`
，也支持通过生成时的均值和标准差从 `generated_normalized.npy` 恢复原量纲。三个 JSON 报告默认写入生成目录，可用 `--out-dir`
另存。`--no-discriminator` 会跳过 GRU 判别，保真度与软测量增广仍会计算。

可用模型的 `evaluate.py --aggregate <run-dir> ... --output <summary.json>` 汇总同一检查点的不同采样种子，并用
`evaluation.training_seeds` 指定种子列表。使用 `--aggregate-mode training` 时，训练种子和检查点指纹来自生成元数据。重新推理时会从带训练配置的检查点记录训练种子。
