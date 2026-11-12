# CoppeliaSim：SAM 到 IK 的逐帧时序记录

仍使用原来的录制入口：连接场景之前，勾选“记录角度、腕部目标速度 / 5、6 角速度 / 朝向误差及时序”，然后连接、启动跟随。建议连续运动并静止交替录制约 60 秒，停止发送并关闭配置窗口，以关闭日志。主界面及已预热 SAM 不必关闭。

日志目录：`OptUSBProj-ubuntu/recordings/coppeliasim/`。主 `.jsonl` 中成功发送行新增 `pipeline`；每次实际求解还会写一行 `event=solve_attempt`，包括 `outcome=ready_to_send` 或拒绝原因。这些求解记录不受界面诊断的 0.5 秒节流影响。`ready_to_send` 仅代表通过发送前检查，实际通信成功须看后面的成功发送行。

## 帧关联及时间口径

- `pipeline.session_id`、`job` 关联 SAM 会话内的一次预测；`source_frame_ns` / `captured_mono_ns` 关联原始输入。一次预测可被多个控制快照使用，不能按日志行数计视觉帧率。
- 所有 `*_mono_ns` 使用同机单调时钟。采集时间是已有采集链路定义的主机时间，不宣称是传感器曝光时间，也不用于跨电脑直接相减。
- `capture_timing` 内已有的主机采集/桥接时间及计数，会展平复制进 `pipeline`。缺失字段保持缺失，不以 0 或推算时间冒充实测。
- STL 起止时间仅在新帧/参考版本实际重建变换时更新；重复采样不刷新它。每次混合补偿、快照发布和 IK 则单独计时。控制的新鲜度仍取原采集时间，250 ms 保护不变。
- `input_skipped`、`result_skipped` 是 SAM worker 在准备该帧时的累计槽覆盖计数，不是网络丢包数；相邻结果作差可观察积压趋势。

## `pipeline.durations_ms` 可直接比较的项目

| 字段 | 区间 |
| --- | --- |
| `capture_to_submit_ms` | 主机采集到向 SAM 输入槽提交 |
| `input_wait_ms` | 最新输入槽提交到 SAM 取出准备 |
| `prepare_ms` | 去畸变、颜色转换及图像传输准备 |
| `worker_roundtrip_ms` | 命令写入完成到主进程收到结果 |
| `worker_read_ms` | 模型进程读取输入 |
| `worker_compute_and_post_ms` | 读取完成到开始导出，包含模型前后处理 |
| `worker_export_ms` | 提取姿态、写结果文件到发出结果 |
| `result_build_ms` | 收到结果到构建并发布观测 |
| `gui_delivery_ms` | 发布到 GUI 消费结果 |
| `stl_mapping_ms` | 实际 STL 变换构建 |
| `gui_to_stl_ms` | GUI 消费到 STL 构建完成 |
| `stl_to_snapshot_ms` | STL 构建完成到控制快照发布 |
| `hybrid_ms` | 手背 IMU 及前臂/上臂补偿计算 |
| `snapshot_to_ik_ms` | 快照发布到求解开始 |
| `capture_to_ik_ms` | 原始输入在求解开始时的总年龄 |

这些区间存在包含关系，不能全部相加。`inference_ms` 沿用上游报告的模型推理时间；没有从总时间倒推“真实推理开始”。`worker_compute_and_post_ms` 与它口径不同。新增模型进程内部边界仅在默认 raw 本地桥接模式启用；JPEG 对照模式仍有往返时间及推理时长，但没有这些内部边界。上游源码保持不变。

原 `timing.ik_ms`、`rpc_ms`、`snapshot_age_ms` 等继续保留。比较时分别统计每帧和每次求解的中位数、P95、最大值，并按过期的 `solve_attempt` 回查同一帧。阶段记录只保存小型时间戳/计数，不新增 RGB、深度或网格录制。

验证采用离线合成帧、模拟工作进程及运行时测试；真实相机和仿真的耗时分布需重新录制确认。

## 2026-11-12：事件驱动快照与控制调度

SAM / SAM+手背 IMU 跟随时，新视觉结果完成共享 STL 映射后，立即触发场景控制窗口采样。不要求预览窗口可见；必须已经明确启动跟随。原 50 ms 定时采样仍保留，用于视觉帧之间更新 IMU 补偿。纯 IMU 模式保持原采样方式。

最新快照槽新增条件变量通知。控制线程可以被快照更新、停止和授权变化唤醒，不增加历史队列；通知发生在等待之前也不会丢失。提前唤醒后，按上一轮 IK 耗时安排下一次求解，最多提前 40 ms；到时重新读取最新快照，避免过早计算后长时间等待。RPC 耗时过长则不再额外等待已错过的计算时点。

手臂写入的起始间隔仍不小于 50 ms。若本轮 IK 更快，剩余时间记录为 `timing.send_gate_wait_ms`；这段等待不计入 `ik_ms`。等待后再次核对停止、授权代次和原采集年龄，250 ms 超时仍拒绝发送。停止检查以不超过 10 ms 的分段等待进行；无法中断正在执行的同步 RPC。

日志配置新增 `scheduling` 标识。验证时保持同一 SAM 配置、显示选项及动作，比较新旧日志的 `stl_to_snapshot_ms`、`snapshot_to_ik_ms`、`capture_to_ik_ms`、发送间隔和过期次数。发送门限等待属于有意保留的频率约束；本轮没有修改仿真端 RPC。
