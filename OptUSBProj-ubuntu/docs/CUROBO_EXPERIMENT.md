# cuRobo 双臂离线接入与比较

日期：2026-11-17。实验分支：`codex/curobo-retarget`。

后续已完成 [SAM 与 cuRobo 同卡延迟验证](CUROBO_SHARED_GPU.md)：同卡驻留影响小，但实际并发产生 IK 尾延迟；该结果不能与下面的满速离线耗时混为一谈。

已实现：SAM 录制回放 → 固定预测缓存 → 现有 SAM→STL 映射 → 双臂目标 → CPU / cuRobo 配对比较。
目前没有修改 GUI 默认后端、CoppeliaSim 发送器或真机输出。这是离线实验接入，不能从下面的命令启动机器人。

## 实际使用的上游与环境

- NVIDIA cuRobo 官方源码提交：`824f063a55ecd0386c698347951e384f80dd7919`。使用该提交的 V2 公共 API：`InverseKinematics`、`InverseKinematicsCfg`、`GoalToolPose`、`ToolPoseCriteria`。旧版 `IKSolver.solve_single` 示例不能直接套用。
- 本机源码：`/home/hzb/Work/work_files/curobo`；实验解释器：`/home/hzb/Work/work_files/curobo/.venv/bin/python`。
- Python 3.11，Torch 2.7.1+cu126，Warp 1.19.0，NumPy 2.4.6，SciPy 1.17.1，RTX 4060 Laptop 8 GB。
- 使用 `uv venv --system-site-packages` 借用 `OptUSBProj-yolo` 的 Torch 和桌面依赖；新依赖只安装在实验 `.venv` 中。它依赖基础环境仍然存在，不是完全独立的可搬运环境。
- cuRobo 为 editable 安装，以 Git 提交号识别实现；浅克隆生成的 Python 包版本号不足以唯一识别源码。

本机安装步骤记录（环境已存在，无须重跑）：

```bash
uv venv --python /home/hzb/miniconda3/envs/OptUSBProj-yolo/bin/python \
  --system-site-packages /home/hzb/Work/work_files/curobo/.venv
uv pip install --python /home/hzb/Work/work_files/curobo/.venv/bin/python \
  -e '/home/hzb/Work/work_files/curobo[cu12]'
```

源码与 API 参考：[官方仓库](https://github.com/NVlabs/curobo/tree/824f063a55ecd0386c698347951e384f80dd7919)、[IK 配置](https://github.com/NVlabs/curobo/blob/824f063a55ecd0386c698347951e384f80dd7919/curobo/_src/solver/solver_ik_cfg.py)、[多工具目标约束](https://github.com/NVlabs/curobo/blob/824f063a55ecd0386c698347951e384f80dd7919/curobo/_src/cost/tool_pose_criteria.py)。本项目没有复制上游实现。

## 提供的录制能否使用

`双臂抬放__20261106-213857-423619` 约 20 秒，599 帧，实际约 30 FPS，RGB/深度文件齐全。没有保存 SAM 姿态或手背 IMU，因此：

- 可离线重新推理，比较纯视觉双臂目标的 IK 耗时、几何误差与关节连续性。
- 无法重现 SAM＋双手背 IMU 的手掌朝向，也不能验证混合补偿效果。
- 没有真人姿态真值；以下误差均指机器人 FK 相对于重定向目标的误差。

本轮每隔 3 帧取样，共 200 帧，覆盖整个动作，约 10 Hz。只读 RGB，按原相机内参去畸变，不读取深度。SAM 使用 Fast / body / 384 / FP16 TRT、YOLO TRT、三次身体中间预测、解码器/MHR/中间预测编译；实际启动配置和运行状态保存在缓存 manifest 中。

下垂参考取缓存第 0 帧，采用现有 `sam_visual_preview.reference/transforms`，启用旋转 One Euro `(0.5, 1.0, 1.0)`，使用原始采集时间，独立上臂/前臂长度比例，左右手掌固定 `z +90°`。第 0 帧被假定为下垂参考，未进行自动姿态真值验收。

## 机器人模型和求解接口

`optusbproj_ubuntu/curobo_experiment.py` 从左右现有名义 profile 自动导出双臂 URDF 和 cuRobo 配置，保留 PoE 的非零参考角偏置。没有另行手填 DH 参数。

每侧三个工具帧：

| 工具帧 | 目标 |
|---|---|
| upper | 肘位置＋上臂朝向 |
| forearm | 前臂朝向，位置不参与代价 |
| wrist | 腕位置＋手掌朝向 |

双臂共 12 轴在一次 GPU 求解中完成。当前使用 1 个种子、上一帧解 warm start、L-BFGS 80 次迭代、CUDA Graph。该版本默认 inner_iters=80，因此 CLI 要求迭代次数为 80 的正整数倍。

这是联合任务分配；没有实现现有 staged 方案“先臂段、再腕部”的严格隔离。位置/朝向的残差系数沿用 2.5/5、0.15/0.3 的量级，但 cuRobo 内部代价、旋转误差表示、正则项和收敛条件不同，不能宣称两者数学目标完全相同。

实验范围采用场景角 `[-π, π]`，不是用户真机 checkpoint 的协议角范围。碰撞检查关闭，导出的 URDF 无碰撞几何。IK 步长设为 `2π`，用来比较求解器本身；没有执行轨迹限速或 Ruckig。所有结果只写文件。

## 实测结果

三轮使用同一份固定 200 帧目标，每个后端独立从中立解开始，预热 5 次后按时间顺序回放。CPU 均在同一个实验环境中测试，BLAS/OMP 线程数为 1，没有同时运行 SAM 推理。

| 后端 | 双臂耗时中位，三轮范围 | P95，三轮范围 |
|---|---:|---:|
| 现有 CPU staged | 11.09 ms | 12.50～14.98 ms |
| 现有 CPU joint | 7.74～7.83 ms | 9.18～9.26 ms |
| cuRobo joint | 3.25～3.44 ms | 3.37～3.52 ms |

计时包括 Python 目标封装、目标上传、求解、CUDA 同步及结果返回 CPU；不包括相机、SAM、STL 映射、GUI、RPC、串口或轨迹规划。首次编译和预热约 53.5 秒，后续进程初始化和预热仍约数秒；没有把这些时间混入稳态耗时。

误差与连续性（首轮，后续两轮得到相同解）：

| 指标 | CPU staged | CPU joint | cuRobo joint |
|---|---:|---:|---:|
| 左腕位置 P95 | 0.59 mm | 1.22 mm | 2.40 mm |
| 右腕位置 P95 | 1.45 mm | 1.81 mm | 2.75 mm |
| 左肘位置 P95 | 4.62 mm | 4.89 mm | 5.46 mm |
| 右肘位置 P95 | 5.34 mm | 5.31 mm | 5.42 mm |
| 左掌朝向 P95 | 7.88° | 7.63° | 7.44° |
| 右掌朝向 P95 | 8.29° | 8.05° | 7.87° |
| 连续帧最大单轴步长 | 5.71° | 7.95° | 7.46° |

cuRobo 的速度收益约为 CPU joint 的 2.3 倍、CPU staged 的 3.3 倍，但部分位置精度略差。各方案第一帧都有约 80～86° 的获取目标步长，主要包含手掌固定转向；连续帧指标已排除它。原始 JSONL 同时保留该初始步长，不能直接将候选角发送给硬件。

cuRobo 200 帧均通过其**缩放后的内部成功判据**，12 轴候选均未越过实验范围。这不等于每个未缩放的朝向误差都小于默认阈值，也不是机器人安全验收。

模型核验：25 组 CPU URDF/PoE 随机姿态一致性测试通过；CUDA FK 对 64 组双臂姿态、384 个工具帧的最大位置差约 `6.22e-8 m`，最大旋转差约 `3.50e-7 rad`。

## 如何复现

在仓库根目录运行。每次使用新的空输出目录，工具拒绝覆盖和混合历史结果。

```bash
# 1. 使用已有缓存，不加载相机或 SAM，重跑配对比较
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2 \
  /home/hzb/Work/work_files/curobo/.venv/bin/python \
  OptUSBProj-ubuntu/tools/compare_curobo.py \
  OptUSBProj-ubuntu/recordings/curobo/20261117-sam-fp16-384 \
  OptUSBProj-ubuntu/recordings/curobo/my-new-comparison

# 2. 从另一段 Studio 原始录制生成预测缓存：会加载 GPU 模型，不打开相机
/home/hzb/miniconda3/envs/OptUSBProj-yolo/bin/python \
  OptUSBProj-ubuntu/tools/export_sam_sequence.py \
  /path/to/studio-sequence /path/to/new-empty-cache --stride 3
# 可加 --config /path/to/studio-profile.json 选择其他 SAM 启动方案。
```

`--reference-index` 可以更换缓存中的下垂参考帧；更换后必须重新比较全部后端。`--backends cpu_joint curobo` 可减少对照项。改变 seeds/iterations 需生成新目录；初次编译应限制编译线程数，避免占用大量内存。

预测缓存保留输入图像哈希、相机/索引哈希、原始 MHR127 旋转和关节位置、实际启动配置、计时；新导出还检查推理前后上游源码指纹不变。初始 200 帧缓存生成于指纹检查加入前，其 manifest 有实际配置和输入哈希，没有当时的源码指纹。

比较目录保存 `targets.npz`、每后端逐帧 JSONL、模型与 `report.json`；报告含目标哈希、实现哈希和 cuRobo 提交号。首轮报告生成于提交号/连续性统计补齐前，后两轮含完整指标。

本机文件：

- 预测：`recordings/curobo/20261117-sam-fp16-384/`
- 比较：`recordings/curobo/20261117-paired-80/`、`20261117-paired-repeat1/`、`20261117-paired-repeat2/`

录制、图像、逐帧预测和环境均不提交 Git。本文件保留汇总，避免历史录制清理后失去结论。

## 下一步接入顺序

1. 在同一张 GPU 上同时运行 SAM 与独立 cuRobo 进程，验证 P95/P99、显存、最新输入覆盖策略和结果年龄；当前离线测速没有证明二者互不争用。
2. 在 CoppeliaSim 中提供可选后端，保留 CPU 回退；用相同动作检查腕部、肘部、奇异位形和多解跳变。当前样本较温和，不能覆盖大幅轴向旋转和快速挥手。
3. 再接真机：沿用现有 checkpoint 范围、协议角转换、Ruckig、逐轴许可、接管与超时机制。保持 IK 候选/轨迹命令/物理位置的区别，不绕过现有保护。
4. 若进一步引入碰撞约束，先建立与场景一致的碰撞球、双臂/躯干几何，再独立验证；本轮没有接入 MotionGen、MPC 或碰撞规避。

本轮节省的是几毫秒 IK，不能把整个 SAM 视觉链路的延迟按三倍折算，也不能据此宣称已经达到某个真机闭环频率。
