# 原生 Candidate 初解热启动对照

本实验检验首轮学到的初解交给现有求解器后，能否提高同一总时限内的按时交付率。沿用首轮的 `self2.pt`，三个方法都调用 `vrp-1` 修订 `08dd04c6fad391b19ee1c13c87706a926a556b30` 的单线程默认 `Candidate` 搜索。

| 方法 | 原生搜索的起点 |
| --- | --- |
| 原生默认 | 从问题给出的原始方案开始。原生构造与后续算子照常执行。 |
| 规则初解热启动 | 常驻桥接用规则完成一次插入构造，独立验分后将当前最佳方案交给原生搜索。 |
| 学习初解热启动 | 同一桥接让首轮模型选择工单、资源和插入位置，独立验分后交给原生搜索。 |

两种热启动采用相同的可行动作、严格改善准则和执行保护。规则按验证集选定的顺序挑工单，再取原始评分最佳的插入位置。学习头为所有可选工单打分，同一候选顺序用于处理并列。桥接用 `native` 请求的 `from_incumbent` 选择同一 Rust 会话的最佳方案，问题和矩阵只加载一次。

## 口径

- 新生成 12 个验证实例、48 个测试实例和 4 个受保护实例。测试为 64 单、8 个资源，每例 3 个配对种子。生成根与首轮的训练、验证和测试互不重叠。总运力不足的实例保留在主分母。
- 在 12 个验证实例的 0.6 秒档对比 `random`、`scarce`、`due` 三种规则序。先按按时交付数选规则，再按原始评分的实例名次和构造开销消歧。获选规则用于两档留出测试。
- 计时从读取问题开始，包含投影、构造、推理、原生调用与独立复核。原生搜索只获得统一截止时间内的余量，预留 15 ms 完成复核与返回。构造动作轨迹和原生最佳事件在返回后归档。初步装载单独记录为冷启动。
- 按时交付要求全部工单分配、hard 为零、通过最新冻结版本的独立验分并按时返回。首次得到完整方案与返回时间均保存。配对比较先汇总每个实例的三个种子，原始分数用 Rust 词典序比较，交付率差的区间按实例重采样。
- 另跑 12 次受保护请求验证交接前后的锁定前缀。语义验证包含零搜索预算下的交接确认。统计适用范围为本轮合成冻结快照。

## 复跑

沿用[首轮环境与模型](first-training.md)。`--prior-run` 指向含 `config.json`、`split.json`、`selected.json` 和对应检查点的首轮研究运行目录。模型目录沿用首轮，亦可显式传入 `--model-dir`。

```bash
cargo build --locked --release --manifest-path bridge/Cargo.toml
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m vrp2 --config configs/research.json --run runs/warmstart-verify validate
python -m scripts.native_warmstart --config configs/native-warmstart.json \
  --prior-run runs/first-research --run runs/native-warmstart run
python -m scripts.native_warmstart --run runs/native-warmstart report
```

`frozen.json` 保存配置、代码、检查点与数据哈希。`rows/` 中每个请求保存原生起点评分、最后方案、首次达标与计时记录。`protected/`、`validation/` 和 `report/` 保存执行保护轨迹、规则选择和逐请求 CSV、汇总及质量曲线。
