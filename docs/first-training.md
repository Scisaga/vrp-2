# 复跑首轮学习式构造与搜索实验

本文复现已完成的首轮配置与当时的统计。开展新的研究实验时，使用[当前实验提示词](prompts/experiment.md)和[三项目标的评测口径](decision-model-evaluation.md)。

实验在合成冻结快照上比较共享插入策略、学习移除与规则参考，并保留 `vrp-1` 原生默认求解器。首次交付要求全部工单已派、hard 为零，并通过独立全量验分及执行边界检查。单列的受保护快照包含已有安排、固定归属、实际载荷和锁定前缀。完整班次和动态到单留给后续实验。

## 环境

- 在与 `vrp-2` 同级的 `vrp-1` 工作树使用 `08dd04c6fad391b19ee1c13c87706a926a556b30`。桥接作为单独的 Rust 程序编译。独立部署可从该修订的 Git 归档使用 `Cargo.toml`、`crates/vrp-core`、`crates/vrp-model`、`crates/vrp-proto` 和 `proto/`，并在归档根目录的 `.vrp1-revision` 写入完整修订。
- 使用 Python 3.12、Rust 1.91.1、PyTorch 2.9.1+cu128、Transformers 5.3.0。在本轮中保留 Transformers 的 PyTorch 混合因果实现。训练依赖和其他版本见 `requirements.txt` 及试验固化清单中的 `pip_freeze`。
- 使用 `Qwen/Qwen3.5-0.8B-Base` 修订 `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`。权重分片 SHA-256 为 `c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c`。模型只加载文本骨干的张量，直接用结构化嵌入与注意力掩码获取对象隐状态。[官方模型及权重](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) · [Transformers Qwen3.5 接口](https://huggingface.co/docs/transformers/model_doc/qwen3_5)

```bash
cargo build --locked --release --manifest-path bridge/Cargo.toml
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import snapshot_download
from vrp2.io import MODEL, MODEL_SHA256, REVISION

target = Path("models/qwen-base")
snapshot_download(MODEL, revision=REVISION, local_dir=target,
                  allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"])
with next(target.glob("*.safetensors")).open("rb") as weights:
    assert hashlib.file_digest(weights, "sha256").hexdigest() == MODEL_SHA256
(target / "revision").write_text(REVISION + "\n")
PY
```

## 命令

先把 `config` 设为 `configs/debug.json`、`run` 设为 `runs/debug`，完成生成、语义核验、训练和重放。然后使用 `configs/research.json` 与新的运行目录。下面的 `replay` 默认采用验证集第一组的固定评估预算，重载权重后比对动作、终局路线和分数。可通过 `--group` 和 `--seed` 指定实例与随机种子。

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
config=configs/research.json
run=runs/research
args=(--config "$config" --run "$run" --model-dir models/qwen-base)
python -m vrp2 "${args[@]}" generate --jobs 8
python -m vrp2 "${args[@]}" validate --model
python -m vrp2 "${args[@]}" train
python -m vrp2 "${args[@]}" replay
python -m vrp2 "${args[@]}" evaluate
python -m vrp2 "${args[@]}" evaluate --split protected
python -m vrp2 "${args[@]}" diagnose
python -m vrp2 "${args[@]}" report
```

重复同一配置和运行目录的命令会复用已写入的实例记录及完整检查点。训练从阶段内最近的检查点恢复，保留优化器、采样随机状态和记录。使用新目录可从当前代码完整复跑。

## 数据与动作

研究配置生成 96 个训练、16 个验证、32 个测试实例，每例 64 单、8 资源，另有 4 个 24 单受保护快照。32 单配置用于核对端到端实现。每个实例按种子固定，重排和分支都引用同一原始实例。测试涵盖聚集、紧窗、稀缺资质、混合和总载荷超过运力的场景。

生成器先取每车的一条参考路线，据此生成服务窗、班次及运力。聚集与普通位置分别在中心的约 800 米与 2,200 米范围内扰动，13% 的相邻工单采样共享地点。紧窗的采样上界为 340 秒，其他族为 700 至 1,200 秒。多余运力为每车 1 至 6 单位，运力不足族约为参考路线需求的半数。道路时距有方向，资源分配到两套矩阵，1.4% 的可选边置为不可达。可行族的参考路线通过 Rust oracle 验证，参考路线不进入策略观察。权重以每个输入声明为准，生成场景把迟到、班次超时置于 hard，并以 soft 计入距离。

机制比较共享同一套原语。每次选择未派工单后，由 Rust 枚举该单所有可改善的合法资源与位置。规则按随机顺序选工单并贪心选位置，学习头依次确定工单、资源和位置。移除允许工作解临时退步，数量选项为 2、4、8，按可移动数量截断和去重。每轮从最佳方案出发，共享插入头用于构造和修复。原生 `Candidate` 单线程对照保留原生候选邻域与局部改进。

每个采集实例最多六个检查点、每点四个候选，覆盖构造、移除、修复，以及按配置刷新过的上下文。分支恢复工作解、最佳解、随机状态、工单顺序、阶段和预算，使用配对种子执行同一个规则后续策略。终局绝对分数由 Rust `Score` 词典序排列，保留等优动作。监督暖启后执行两轮模型自产采集与更新，每条样本以 50% 概率从旧阶段采样。验证集用于选择同一个检查点供 B、C、D 使用。

冻结文本权重短暂暖启后，为全注意力的 `q_proj`、`v_proj` 和线性注意力的 `in_proj_qkv` 启用 rank 16 低秩权重。基础骨干以 BF16 运行，新增模块与低秩权重以 FP32 更新。偏好头预测同一后续策略和预算下的相对质量。在线请求重新编码各实例，构造开始、进入搜索及规定轮次刷新上下文，动作头持续读取当前状态。

## 产物

| 运行目录中的位置 | 内容 |
| --- | --- |
| `split.json` 和 `scenes/` | 数据划分、输入哈希、生成证明和每实例矩阵 |
| `labels/` | 初始及两轮自产轨迹、上下文引用、动作候选和终局反馈 |
| `checkpoints/` 和 `selected.json` | 全部新增权重、低秩适配、训练恢复状态及验证选择 |
| `training/`、`validation/` 和 `verification.json` | 逐步损失、梯度、权重变化、语义验证及时间预跑 |
| `evaluation/` 和 `replay/` | 配对请求、动作完整轨迹、原生最佳事件、重放与上下文诊断 |
| `report/` | 逐请求 CSV、完整 JSON 汇总、时间曲线及报告 |

在线时钟覆盖每次读取和投影输入、桥接、完整候选试评估、模型调用、搜索与最终复核。在线轮数不限，标签采集固定评估计数上限和轮次。在线曲线记录最佳方案随时间的变化，交付统计另外检查返回时限。

原生初解可用 `python -m scripts.first_training_native_initial --config "$config" --run "$run"` 补测。该命令编译引擎的隔离副本，在原生初始化插入循环结束时记录事件。产物位于 `report/native-initial.json` 和 `report/native-initial.md`，完整原生对照使用主评测记录。

使用 `python -m scripts.first_training_search_probe --config "$config" --run "$run" --model-dir models/qwen-base` 在验证集复查搜索阶段。该命令额外核对模型搜索快照恢复，并比较贪心移除与基于同一模型输出的无放回采样。结果位于 `evaluation/removal-probe/`。

使用 `python -m scripts.first_training_deadline_audit --config "$config" --run "$run"` 在规则组复查回收暂停与搜索截止时间的关系。计时诊断位于 `report/deadline-audit.json`。
