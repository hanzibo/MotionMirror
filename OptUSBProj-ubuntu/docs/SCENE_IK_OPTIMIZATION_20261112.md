# CoppeliaSim IK 离线优化验证（2026-11-12）

本轮采用解析残差雅可比、残差/导数共享缓存，以及分层腕部求解中固定关节的前缀复用。
不改变目标、权重、关节限位、步长、分层次序、250 ms 过期判断或停止授权检查。
现有线程和最新输入单槽保持不变；本轮未实现独立 IK 进程，也未证明 GUI 不存在竞争。

## 配对测试范围

基线提交：`c1f24e67bd41cb907a312fa58a331afa28be0403` 的 `scene_robot_model.py`。
几何来自 `recordings/coppeliasim/20261011-213953-321770.jsonl` 首行配置。
用同一随机种子生成 24 组双臂目标，每个模式重复两轮、交替测试顺序，共 48 对。
不是新录制的动作回放；历史日志只提供真实机器人几何与限位。
计时包含双臂 IK，排除相机、SAM 推理、GUI、RPC 及日志写出。

| 模式 | 基线中位 / P95 | 新版中位 / P95 |
| --- | --- | --- |
| 分层 staged | 36.74 / 41.18 ms | 15.79 / 17.38 ms |
| 联合 joint | 35.96 / 43.39 ms | 10.59 / 12.40 ms |

两种模式的配对关节角最大差异均小于 0.000005°。
这些数据来自最终版本的单轮配对实验，不与中途各次优化的收益累加。
不能由此宣称真实流已不再卡顿。

复现（将日志路径换成有效场景日志，先设置项目 PYTHONPATH）：

```bash
PYTHONPATH=OptUSBProj-ubuntu /home/hzb/miniconda3/envs/OptUSBProj-yolo/bin/python \
  OptUSBProj-ubuntu/benchmarks/scene_ik_pair.py \
  --scene-log OptUSBProj-ubuntu/recordings/coppeliasim/20261011-213953-321770.jsonl
```

解析雅可比用中心差分校验，包含位置/方向、手掌/无手掌、骨段旋转以及分层/联合任务。
另有配对求解、限位与步长、混合姿态源和 UI 回归。本轮选定测试共 119 项通过。

## 下一次现场录制

连接仿真前勾选记录功能，保留静止、慢速翻掌及快速双臂动作。
新日志增加 `input_age_at_solve_ms` 和 `freshness_budget_at_solve_ms`。
结合已有 `ik_ms`、`side_ik_ms`、`snapshot_age_ms`、`latest_snapshot_age_ms`、
`rpc_ms`、`gui_interval_ms`，判断过期发生在哪一段。

观察年龄包含采集到求解开始的前端延迟，再加本轮 IK 耗时；它不是纯 IK 耗时。
若开始求解时已经很旧，进一步降低 IK 仍不足以消除卡顿。
等待新现场日志，再决定是否需要 GUI 解耦、独立进程或其他传递链路优化。
