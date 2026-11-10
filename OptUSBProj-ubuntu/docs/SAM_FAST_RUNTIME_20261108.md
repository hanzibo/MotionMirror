# Fast SAM 优化接入与 WT901 原始图像桥接测速

日期：2026-11-08。适用于本机 Studio 未提交工作区，不代表远程仓库已经包含这些实现。

## 接入方式

生产路径保持不变：Gemini RGB → 去畸变 → 单个原始 BGR 共享槽 → Studio Fast worker → MHR70/127 → STL → 机器人重定向。

没有改变标定、人体映射、IK、跟随超时或制动规则。本次没有启动相机、串口、ROS 或真实机器人。

- `optusbproj_ubuntu/sam3d_runtime_info.py`：只读取指定源码文件，记录 SHA256、Studio HEAD、四个优化环境开关；不会输出完整环境变量、网络口令或模型内容。未提交/未跟踪的适配器也参与源码指纹。
- `sam3d_worker.py`：加载前后核对指纹，保存 ready 状态；首帧及每 60 帧请求一次真实输入后的优化状态。状态快照不写进逐阶段计时字典。
- Studio `fast_worker.py`：增加可选 `runtime_status` 返回。旧客户端不请求时，流式返回保持原格式；旧/标准 worker 未提供状态时，下游保留空状态，不能据此声称已启用优化。
- 联合录制 `manifest.json` 和 X1 录制 `manifest.json` 增加 `sam_runtime_runs`；视觉结果 diagnostics 同时保留 `sam_runtime`。模型释放重载会产生新 run_id，各批次独立保存。

指纹是启动时的磁盘源码快照，不是所有第三方依赖/模型资源的完整归档。`sources_stable_during_load` 只核对加载前后指定文件是否一致。启动配置 config_id 不能替代实现指纹；编译和图重放是否实际启用，应结合真实帧返回状态判断。

## 本次同轮实验

结果目录：`recordings/sam_bridge_benchmark/20261108-fast-abba/`。

使用 Studio 已录制 Gemini 三个姿态的 `rgb_raw.png` 及各自彩色内参、畸变参数。经生产 `SAM3DWorker` 和原始图像桥接处理，图像先按生产逻辑去畸变。固定 Fast/body/384、骨干与检测 TensorRT、decoder/MHR/intermediate 编译开启、中间预测 3 次、One Euro 关闭。

顺序为 **四项关闭 → 四项开启 → 四项开启 → 四项关闭**。每轮独立启动进程、独占 Studio GPU lease，配置预热 10 次且覆盖 sample/camera 布局；另做 6 帧真实输入预热，随后计量 60 帧。共 240 个计量帧，两种状态各 120 帧。加载/编译/图捕获和额外预热均不计入下表。

| 阶段 | 全关中位数 | 全开中位数 | 全关 P95 | 全开 P95 |
|---|---:|---:|---:|---:|
| 完整推理 | 63.21 ms | 54.16 ms | 66.38 ms | 57.73 ms |
| Studio worker 完成 | 65.23 ms | 56.30 ms | 68.80 ms | 60.12 ms |
| WT901 回放提交至取到观测 | 69.11 ms | 59.97 ms | 73.79 ms | 64.78 ms |
| WT901 准备至发出请求 | 1.22 ms | 1.20 ms | 1.39 ms | 1.41 ms |

完整推理均值为 63.58 → 54.43 ms，同轮减少约 14.4%。两轮开启的推理中位数分别为 54.15、54.17 ms；两轮关闭分别为 62.97、63.34 ms。该收益是这次四项同时关闭/开启的测量结果，不与更早各轮收益累加。

`worker_ms` 从 worker 开始接收/处理输入计至准备发送流式结果，包含输出文件写入，尚未包含父进程读取和构造观测。回放往返包括 WT901 调度、去畸变、原始槽写入、JSON 命令、worker 推理与文件输出、父进程加载与构造观测以及约 1 ms 的测试取结果轮询。它使用人工生成的提交时间戳，**不包含真实相机曝光、采集、桥接等待或 GUI 显示，也不是实况观测年龄或机器人动作延迟**。

## 启用及数值核验

四轮指定源码哈希完全一致，加载前后无变化。开启轮真实帧状态显示：

- 编译状态 decoder/mhr/interm 均为 true。
- 反馈计算 3 次、命中 2 次。
- 中间 MHR70 路径适用，图已捕获。
- 最终完整预测图开启，图已捕获。
- body I/O 优化开启；`active=false` 表示本次调用已经退出，不代表关闭。

关闭轮四个 enabled 均为 false，两个图均未捕获。

三种不同输入均得到有效 MHR127 旋转/位置和 MHR70，捕获时间戳和视觉 epoch 未被刷新或替换；不同图像输出确实不同。各轮前三个计量帧的输出与首个关闭轮比较：旋转矩阵元素最大绝对差约 1.73e-6，关节位置分量最大差约 4.77e-7 m，MHR70 分量最大差约 5.36e-7 m。全部通过设定的数值容差。这只说明本次数据的数值一致性，不是人体真值精度验证，也不是连续实况动作验证。

`report.json` 保存聚合及逐轮结果；`verification.json` 是完成四轮后的补充核验；各轮目录保存源码指纹、真实帧状态、逐帧计时、诊断事件和姿态 NPZ。`benchmark_source.py` 是实际测速脚本快照，后续脚本增加了所有轮次的数值与源码一致性自动检查。

## 后续使用与复测

正常 GUI 用户执行一次“释放视觉模型 → 应用并预热”，即可加载新实现；暂停观测保留进程，不会重读源码。无需重新生成 TensorRT 引擎。

离线复测命令（输出目录必须全新，先释放其他 Studio 模型）：

```bash
cd /home/hzb/Work/WT901/OptUSBProj-ubuntu
/home/hzb/miniconda3/envs/OptUSBProj-fusion/bin/python sam3d_benchmark_bridge.py \
  --studio /home/hzb/Work/sam3d-body-deploy \
  --pose-set /home/hzb/Work/sam3d-body-deploy/outputs/rgbd-sets/recording-20261106-135615-851252 \
  --output /home/hzb/Work/WT901/OptUSBProj-ubuntu/recordings/sam_bridge_benchmark/NEW_UNIQUE_DIR \
  --runs 60 --warmups 6 --samples 3
```

下一步现场验证：使用同一启动配置正常打开纯 RGB 相机，录制一段含静止、缓慢动作和快速动作的实时数据，检查 inference、观测年龄、输入等待及 X1 输出。不能用本次离线往返替代此步骤。所有生成报告和真人样本留在忽略的 recordings 中，不纳入 Git。

验证：原始图像传输与真实子进程契约 5 项、指纹/旧协议兼容与运行批次 3 项、RGB-D/录制回放 9 项、纯 SAM 姿态至 IK/录制 6 项、X1 时延与超时保护 4 项，共 27 项通过；源码语法及 diff whitespace 检查通过。
