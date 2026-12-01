# Qwen 整班初解与搜索配置

一次 Qwen 前向给出整班的车辆偏好、准备优先级和整班表示。vrp-1 构造并核验初解以后，搜索头读取同一次前向的整班表示、初解未派数及三级评分，输出一个受约束的搜索计划。引擎按计划调度修复与搜索，继续使用原有评分、物理约束和版本核验。

## 搜索计划

| 配置 | 先执行的动作 | 修复预算上限 | 原生搜索 |
| --- | --- | ---: | --- |
| `rebuild_candidate` | 共享重建及换组 | 400 ms | Candidate |
| `preserve_candidate` | 最多 120 ms 尝试保留原路的联合修复和准备改序，随后可重建 | 480 ms | Candidate |
| `rebuild_alpha_k_opt` | 共享重建及换组 | 400 ms | AlphaKOpt，深度 4 |

配置有明确的执行时限。初解已可采用时直接进入原生搜索。局部修复仅采用经过引擎检查的改善。末段搜索使用统一截止时间的剩余预算，单线程执行。Qwen 运行在常驻 GPU 进程中，搜索计划在同一个在线时钟里计入整班编码、模型、构造、修复、搜索和最后 45 ms 的核验预留。 [搜索配置](../configs/dependency-whole-shift-search.json) · [在线执行](../vrp2/whole_shift.py)

## 训练和对照

在原整班实验的 18 个训练班次上，先生成 Qwen 初解，再对每份初解使用三个配置各运行一次 2 秒完整请求。保持父检查点和初解输出头固定，只训练一个线性搜索头。监督标签来自同一初解下各配置的截止评分，遵守 hard、medium、soft 的优先顺序。最优并列的配置共同获得监督信号。

在原实验的 6 个验证班次上，分别为规则起点与 Qwen 起点选择固定配置。先看按时可采用数，再看词典序评分。冻结搜索头与固定配置后才在 6 个新班次上运行，每班 840 单，使用 271、503、907 三个搜索种子。对照包含规则初解加固定配置、Qwen 初解加固定配置、Qwen 初解加模型选配置。中间两个 Qwen 路径的逐车初解用来校验起点是否相同。

主指标为 2 秒完整请求的可采用方案质量。每对另跑一次 1 秒的 Qwen 固定配置，用独立验分的可采用结果定义质量目标。2 秒请求的原生事件可定位首次达到相同或更高分数的时刻，最终返回的路线须独立核验并达到目标。其余配对保留全部等级的评分和可采用数。

## 留出结果

开发阶段完成 54 次训练请求、36 次验证请求。18 个训练班次都能区分配置，100 步训练的交叉熵从 1.192 降至 0.885。验证选择规则初解用 `rebuild_candidate`，Qwen 初解用 `preserve_candidate`。

| 2 秒完整请求 | 按时可采用 | 模型选配置相对此组的评分胜 / 平 / 负 |
| --- | ---: | ---: |
| 规则初解加固定配置 | 1/18 | 7 / 3 / 8 |
| Qwen 初解加固定配置 | 1/18 | 5 / 10 / 3 |
| Qwen 初解加模型选配置 | 1/18 | — |

两组 Qwen 的 18 对初解路线逐条一致。模型选了 3 次直接重建加 Candidate、8 次保留原路加 Candidate、7 次直接重建加 AlphaKOpt。10 次偏离固定配置，其中 5 次评分提高、3 次下降、2 次相等。所有提高都发生在部分派单请求上。规则组取得可采用方案的配对发生在重庆，两组 Qwen 取得可采用方案的配对发生在成都。

成都这对中，固定配置和模型选配置都用了 `preserve_candidate`，终点三项评分完全一致。唯一的 1 秒质量目标是 `[0, -8842, -328723]`，比交接方案更高。2 秒请求中，两组分别在 740.40 ms 和 740.03 ms 命中，最终经核验均达到该目标。事件时刻相差不到 1 ms，而且两组执行相同配置。这轮没有观察到模型选配置带来更早的可采用高质量结果。

模型选配置的整班表示适配与搜索头合计中位耗时 0.174 ms，共用一次 Qwen 前向。54 次主对照和 18 次参考请求均按时返回。以原冻结输入再对 72 份初解及 72 份返回方案独立验分，物理边界、评分和约束汇总全部一致。

## 容量、时间窗与可行分组

班次使用三城的有向 OSM 路网。每班的 120 个批组由生成器安排，每组含检验、准备、放行以及四单配送。放行和四单配送要用同一辆车。生成器先构造两份排班，再按它们的服务时间设定工单窗口，根据各资源的峰值负载及容量下限设定两维容量。因而这批样本能检验给定约束下的搜索，无法直接推断业务现场出现这种组合的频率。 [场景构造](../vrp2/dependency_scenes.py)

在原来 6 个留出班次上固定种子 271、冻结两套模型和三个搜索配置，单次总预算 2 秒。逐班重跑原始条件，并各自只改一个因素。扩容把所有资源的两维容量乘以 1.20 后向上取整。放宽时间窗允许每单提前 15 分钟开工，最晚开始及完工各延后 15 分钟，边界限制在当日。每个条件另有一份 1 秒参考请求。共 72 份初解和 72 份终局均已在本地重新验分。

| 同样的 6 个班次 | 规则初解加固定搜索，按时可采用 | Qwen 初解加固定搜索，按时可采用 | Qwen 初解加模型选搜索，按时可采用 | 两种 Qwen 都可采用时，模型选搜索的质量胜 / 平 / 负 |
| --- | ---: | ---: | ---: | ---: |
| 原约束 | 0/6 | 1/6 | 1/6 | 0 / 1 / 0 |
| 仅容量增加 20% | 4/6 | 5/6 | 5/6 | 1 / 2 / 2 |
| 仅放宽工单时间窗 | 4/6 | 3/6 | 3/6 | 0 / 2 / 1 |

相同预算下，两种放宽都增加了可以找到完整解的班次数。即使有五对完整解可供比较，模型选搜索也只有一胜。该实验使用一个配对种子，观察到的变化说明约束紧度影响这组求解器进入可行区域的难度，无法据此推定模型在任一类实际业务里的平均收益。

对训练标签的核验还发现，18 个训练班次有 36 份可行参考方案，同一班的两份参考在全部 2,160 个批组上都选了同一辆车。留出的 6 班各有两份可行且分数不同的参考方案。实际搜索找到的成都、重庆完整方案中，分别有 76/120、77/120 个批组，其同车搭配的其他批组与参考方案不同。这个比较忽略车辆编号。由此可确认整班有可行的替代分组，而当前车辆选择的监督信号没有展示这种选择。上述证书仅在离线核验时读取。 [训练标签](../vrp2/shift_policy.py) · [敏感性实验](../scripts/dependency_scene_sensitivity.py) · [独立复核](../scripts/verify_dispatch_replays.py)

## 复跑

复用原整班模型目录及检查点，每阶段使用不同班次版本。生成留出输入后，可将场景、拆分表单独传给冻结后的评测。可行证书只在生成阶段核验，不进入训练、验证或测试调用。 [父实验与环境](dependency-whole-shift-results.md)

```bash
cargo build --locked --release --manifest-path bridge/Cargo.toml
args=(--prior runs/dependency-whole-shift --run runs/dependency-whole-shift-search-repeat
      --fresh runs/dependency-whole-shift-search-repeat/fresh --model-dir models/qwen-base)
python -m scripts.dependency_whole_shift_search prepare "${args[@]}" --roads /path/to/roads
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
taskset -c 2 python -m scripts.dependency_whole_shift_search develop "${args[@]}"
taskset -c 2 python -m scripts.dependency_whole_shift_search evaluate "${args[@]}"
```

复用留出班次和已冻结的配置头可重跑单因素实验。独立复核在能读取训练、留出证书的机器上执行。

```bash
taskset -c 2 python -m scripts.dependency_scene_sensitivity \
  --prior runs/dependency-whole-shift --search runs/dependency-whole-shift-search \
  --run runs/dependency-scene-sensitivity --model-dir models/qwen-base
python -m scripts.verify_dispatch_replays cold --run runs/dependency-scene-sensitivity
```

运行目录 `runs/dependency-whole-shift-search` 保存代码和模型摘要、训练损失、独立核验的逐请求记录及测试汇总。引擎修订 `43d52e7bd58cbc7266bf8ee2b47816f27dcacff1`，父模型检查点为 `a5c338fb99d8cca217ecf266f9b033ec7db35637781c9b8a43e1ad7654f4c100`，搜索头检查点为 `b1783596f0e62c2306e0a86801f6259f8616932776f422114e5538f9c2a6c721`。本轮为冻结班次回放。 [训练与评测](../scripts/dependency_whole_shift_search.py) · [初解质量回放](dependency-whole-shift-convergence.md)
