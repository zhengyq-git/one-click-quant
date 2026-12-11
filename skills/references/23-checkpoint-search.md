# 从已有量化 checkpoint 继续极致量化

已有可加载的权重时，Agent 使用 `quant_agent.py search`。先固定原始教师、当前权重、设备、服务版本、TP、模板、请求集、采样参数、草稿开关和预算。原始教师可以是模型原生发布的量化格式。沿用用户授权的容器、服务和存储位置。

```bash
python3 "$QUANT_SKILL/scripts/quant_agent.py" search --spec "$WORK/search.json" --out "$WORK/search"
```

同一条命令可恢复。输出目录放在权重目录外。入口使用可信本地规格。下面的路径和预算是填写示例，阈值由用户目标、负载及实测噪声决定。

```json
{
  "checkpoint": "/models/accepted",
  "teacher_checkpoint": "/models/original",
  "teacher_reviews": "/eval/original/reviews.jsonl",
  "adapter": "/quant/skills/scripts/search_command_adapter.py",
  "commands": {
    "discover": ["/work/backend", "discover"],
    "inspect": ["/work/backend", "inspect"],
    "probe": ["/work/backend", "probe"],
    "build": ["/work/backend", "build"],
    "screen": ["/work/backend", "screen"],
    "validate": ["/work/backend", "validate"]
  },
  "context": {"teacher": "<checkpoint_id>", "device": "<设备和驱动>", "engine": "<版本、后端、草稿配置>", "tp": 4, "template": "<模板指纹>", "workload": "<数据、采样、轨迹与形状分布指纹>"},
  "budget": {"probes": 24, "builds": 4},
  "objective": "size",
  "min_gain": 1048576,
  "max_regression": {"kl": 0.005, "acceptance": 0.005, "accepted_per_verify": 0.01, "throughput": 0.5},
  "protected_keys": []
}
```

在 scripts 导入路径中用 `from search_quant import checkpoint_id`，对原始教师目录调用该函数填写 context.teacher。它用本机路径、分片 inode、长度和修改时间等识别不可变 checkpoint。跨机器复制需重新建立验收上下文。teacher_reviews 须来自此教师的同一评测协议。已有当前权重的验收材料可用 reference_evidence 指向 validate 返回结构的 JSON。登记权重及上下文都匹配时复用。主搜索比较当前最佳与候选，最终 pass@1 始终对照原始教师。

## 后端接入与模块发现

Agent 先查找当前引擎已有的加载、打包、探针及评测调用。命令适配器给各程序追加三个参数：请求 JSON 路径、规格 JSON 路径和任务工作目录。机器上没有现成适配器时，Agent 先在任务目录实现目标引擎的这些动作，并用一次最小真实请求核验权重映射、计时与后端 dispatch。用户只需给出模型、目标、负载和预算，无需手工列热点名称。有多套实现时分别登记；查表可登记逐行反量化与融合实现，线性层登记逐通道实现，探索融合前后均须核对真实形状。标准输出只写一个结果 JSON，诊断写标准错误。程序须对同一任务目录支持中断重试，build 产物写入独立目录。使用已有 round/service 或引擎原生工具时由适配器解析原始产物并保留日志。仓库不提供各模型各硬件的生产打包器。

对于可在 PyTorch 观察的执行路径，可以通过本地 Python 适配器提供 `load_workload(checkpoint, spec, work)`，依次返回 `(model, forward_callable, "main" 或 "draft", bindings)`。bindings 把运行时参数或 buffer 名映射到一个或多个物理权重键，包括融合投影、打包权重与 scale。执行代表性输入触发线性、查表和各类路由分支，自动记录消费权重的运算、输入形状、调用数、物理字节及共享关系。相同物理键只计一次。主、草稿分别采集。设备侧封装、分布式 fused MoE 等不可见分支用 trace 和加载器映射补充。可选的 describe(groups,tensors,spec,work) 返回增强后的发现结果；标准算子的实现表也可直接放 spec.implementations。外部引擎走 discover 接口，返回相同格式。

| 动作 | 请求及需要返回的证据 |
| --- | --- |
| discover | 返回 groups 和 implementations。每个物理键恰好属于一组。组含 keys、operation、impacts、status，可带 weighted_us、weight_bits、current_implementation。对照加载器区分 packed INT4、INT8 与 scale；仅看存储 dtype 无法区分打包位宽。已知路由专家标为 routed_expert。 |
| inspect | 针对未映射、未触发、缺实现或影响范围未知的组，补一段目标负载 trace、启用相应草稿分支或按调用点细分。返回更新后的完整 groups/implementations，或返回 reason 说明仍缺什么。保护与排除需记录依据。 |
| probe | 请求含 group、keys、implementation、baseline_id。用目标设备和代表性形状比较当前实现与候选。返回 supported、objective 和 cases，每项含 shape、weight、kernels、baseline 与 candidate 样本数组。按形状中位数和调用权重加权求和；单一已汇总负载可直接返回 baseline、candidate、kernels、shapes。不可用时返回 supported=false 及 reason。 |
| build | 用真实打包/加载器只改选定组并生成新的不可变权重目录，返回 checkpoint。原 checkpoint 和共享别名必须可用。 |
| screen | 返回配对 baseline_id、candidate_id、context、dispatch_ok 和 baseline/candidate 的指标字典。主路径需要固定教师轨迹 KL；草稿路径固定主模型和解码参数，测 acceptance、accepted_per_verify、无 profiler 的 throughput；涉及两者则全测。性能目标另含相应 latency 或 throughput。 |
| validate | 启动实际引擎确认 dispatch、长生成并测全量 HumanEval。返回 checkpoint_id、context、dispatch_ok、long_generation_ok、reviews（EvalScope pass@1 逐题 JSONL 绝对路径）。验证教师与候选的 164 个题目 ID 和元数据一致。 |

实现表每项含 id、operation、device、source_dtypes 和 weight_bits，路由专家还须填写 activation_bits。可分别注册逐通道线性、逐行查表、融合专家等实现。source_dtypes 应覆盖该组所有物理张量的存储类型。可识别的当前实现由 current_implementation 标记。先以运算、源格式和设备筛选，再用真实 shape 和实际 dispatch 验证布局、精度与可用性。保存各实现名称、基线内核、候选内核、耗时和失败原因。延迟比较建议覆盖 prefill、decode 和实际批量，记录激活量化、打包填充及反量化的开销。路由专家沿用固定全 W4A8 优先规则；混精实验需要用户指定或同协议全 W4A8 精度失败的记录。

## 决策与交付

- 初始权重必须先通过验收。每个暂时胜出的候选都重新做盘点；廉价 inspect/probe 共用 probes 预算，整模构建单列 builds 预算。以大小为目标时用实际 safetensors 全部张量载荷（含 scale）；延迟与吞吐目标在同一固定负载下复测。min_gain 使用字节、约定的延迟单位或 tok/s 的绝对差，须有严格正收益。
- 快筛只淘汰或暂时晋级。保留上一个正式通过的权重，直到候选组合通过长生成、实际后端和全量 HumanEval。极致模式允许相对原始教师最多下降 2 个百分点。最终失败时退回上一层候选，并在剩余预算内继续；逐级回退到已验收版。
- 只有候选耗尽、剩余已测收益低于目标，或相应预算耗尽才结束。当前权重通过 HumanEval 后仍会继续处理预算内的正收益候选和缺证据项。未触发又探测无果的组标记 unresolved，报告原因。预算先耗尽时要说明剩余候选，discovery_complete=false 表示该权重尚未盘点。
- result.json 给出可交付权重和停止原因。state.json 保存候选链、剩余预算所需计数、逐组状态与历史。tasks 下保存每步请求、结果和失败信息。恢复时核对规格、适配器、教师和起始权重身份。复制权重、修改规格或更换后端后使用新的输出目录。原始 trace、KL、生成结果与 benchmark 日志由各适配器保存在对应任务目录。
