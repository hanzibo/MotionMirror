# cuRobo 可选 GUI 后端

2026-11-17，`codex/curobo-retarget`。保留原 CPU 分层/联合求解作为默认；cuRobo 为实验可选项。

## 如何使用

修改代码后重新启动 WT901 主程序（运行中的旧进程不会热更新）。

- CoppeliaSim 窗口 → **运动映射、限速与求解参数** → **IK 求解方案** → `cuRobo GPU 联合 IK`。
- 任务选 **肘腕位置**，仍可选择统一/独立长度比例、骨段朝向权重、左右手掌朝向及固定转向。向量任务不支持，会明确拒绝，不会悄悄回退。
- 按原有步骤连接场景、启动跟随。首次后台加载和预热约 8～9 秒；界面会显示准备状态，准备时不发送目标。准备期间旧快照不延长有效期，结束后等待新输入。
- 真机窗口 → 仿真同源单/双臂模式 → **同源映射** → **任务分配** → `cuRobo GPU 联合`。会强制使用独立进程，即使调度对照框选择了线程。建议先断开串口，运行已有的 **30 秒目标记录（不发送）**。
- 真机的 checkpoint、关节输出勾选、上电姿态确认、停止姿态、接管/制动、速度/加速度、原输入新鲜度及物理输出许可继续由原控制框架管理。IK 成功不会授予运动许可。

本机 GPU Python 默认查找 `~/Work/work_files/curobo/.venv/bin/python`。其他安装位置可在启动主程序前设置：

```bash
export WT901_CUROBO_PYTHON=/absolute/path/to/curobo-python
```

使用当前已验证的 cuRobo V2 环境，不会给主 GUI 环境安装 Torch/cuRobo。缺环境、加载失败、超时、求解失败或越界均报错停止该链路，不自动换后端。GPU 子进程日志保存在 `/tmp/wt901-curobo-*.log`。

## 接入方式

`SceneSolver.task()` 是 CPU/cuRobo 共用的目标构造入口：保留同一 STL 中立位、坐标变换、长度映射、骨段旋转及掌面固定转向。cuRobo 通过 `curobo_runtime.py` 的本地子进程协议工作，不在 GUI 线程初始化 CUDA。

候选从场景/真机实际模型导出 URDF，使用当前模型关节限位。GPU 同时约束肘位置、腕位置、可选上/前臂朝向和掌面朝向，是**联合优化**，不是原 CPU 的臂段 1–4、腕部 5–6 分层算法。当前没有碰撞模型。

仿真适配器生成 `SolveResult`，仍由原 `SceneRuntime` 做新鲜度检查、发送节流、停止/授权检查和场景 RPC。候选逐轴按原步长限幅，并复核关节区间。没有改变模拟器启动/渲染配置。

真机继续使用 `SharedArmIK`/`BilateralIK` → `ProcessIK` → 原指令轨迹与串口发送。双臂共享一个 GPU 子进程，一次联合求解，输出仍按协议 **右六轴、左六轴** 排列，未启用侧保留 90° 占位。GPU 子进程不接触串口或模拟器。

以完整有效目标的内容去重，不只检查 SAM 帧号；因此混合源的高频手背旋转变化仍触发求解。重复目标复用候选，但限速步进和原时间戳检查继续进行。丢弃旧目标不会重置新鲜度。断开仿真连接关闭 GPU 子进程；终止真机 IK owner 时，Linux 父进程死亡信号同时清理 GPU 子进程。

`side_ms` 在 cuRobo 模式表示**共享调用总耗时**，左右字段不可相加；总 `ik_ms` 才是本轮墙钟耗时。真机进程诊断增加 `algorithm=curobo`。

## 当前验证与边界

- 原有场景相关 57 项、真机相关 186 项测试通过（不连接真实硬件）；另补目标去重、手背更新触发、零权重/禁用侧、限速、求解失败、越界及不支持任务的边界测试。
- 从主 GUI Python 调用实际 GPU 环境的 SceneSolver 验证通过；从真实 `ProcessIK` 入口运行同源单臂/双臂验证通过，返回有限且在配置内的命令角，关闭后 owner/GPU 子进程退出。
- 200 帧已有 SAM 缓存经新 GUI 求解适配器离线连续计算通过：冷启动首帧约 7584 ms；之后完整适配器调用中位约 7.90 ms、P95 8.29 ms、最大 8.73 ms。包含本轮目标构造、IPC、求解、回读/误差计算，不包含相机、SAM 推理、GUI 调度、模拟器 RPC 和物理执行；离线未按真实时间节奏播放，不能当作实时随动验收。
- 原生产 GUI 的实际随动只读测量正常，是旧 CPU 后端的证据；不能冒充新 cuRobo 的实时随动证据。
- 操作者确认 cuRobo 后端通过 CoppeliaSim 实时随动验证，并于 2026-11-18 确认真机验证通过。验收结果由操作者报告，本文的量化耗时来自上述离线记录。

离线复现（不启相机、不连接模拟器/串口）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/hzb/miniconda3/envs/OptUSBProj-yolo/bin/python \
  OptUSBProj-ubuntu/tools/validate_curobo_gui_backend.py \
  OptUSBProj-ubuntu/recordings/curobo/20261117-sam-fp16-384 \
  /path/to/new-report.json
```

本机本轮完整记录：`recordings/curobo/20261117-event-trigger/gui-adapter-validation.json`。
