# SAM 实时图像数据管道优化

## 2026-11-08 实现

1. 缓存 OpenCV 去畸变映射，使用相同内参、畸变参数与线性插值。尺寸或参数变化时重建缓存。
2. 默认以原始 BGR uint8 图像共享文件传输，优先放在 `/dev/shm`。JSON 管道仅发送布局，不再传 JPEG/Base64。
3. 保持一个请求在途；收到结果或明确错误后才能覆盖图像槽。接收端读取为独立数组；错误、停止和进程退出时清理映射和私有目录。
4. Orbbec 采集桥接线程直接调用推理工作线程的 `submit()`，不等待 GUI 的 20 ms 定时器。该调用只更新最新输入槽，不做推理或操作 Qt 控件。界面暂停观测、释放模型或报错时解除连接；GUI 不重复提交同一帧。
5. 保留原有最新输入覆盖机制、帧时间戳、观测有效性、超时与控制保护。

Studio 源码没有修改。WT901 的 `sam3d_bridge_entry.py` 使用 Studio 自己的 `studio_paths.path()` 和 `environment()` 选择原有解释器与运行环境，仅适配 `stream_protocol.read_image`；Fast/标准版原工作进程的配置检查、GPU 互斥、模型加载和结果输出继续执行。

## 图像质量与兼容

- 模型、输入分辨率、人物检测及模型后处理配置保持原值。
- 新传输保留原始像素，去掉旧流程中的 JPEG 有损压缩。因此输入不与旧 JPEG 解码后的图像逐像素相同；没有以降低图像质量换取性能。预测数值仍可能随输入变化，实际检测/姿态效果需要实时验证。
- 使用录制会话 `20261107-232506-0b2599` 的真实相机标定参数与 10 张图像检查去畸变：27,648,000 个通道值完全一致。
- 如需对比旧传输，在启动整个 GUI 前设置 `WT901_SAM_TRANSPORT=jpeg`。该模式仍使用缓存去畸变与采集直达输入；默认 `raw`。
- 共享内存不可用时使用系统临时目录；该回退的性能未单独实测。

## 离线基准

命令（在 OptUSBProj-ubuntu 目录执行）：

```bash
/home/hzb/miniconda3/envs/OptUSBProj-fusion/bin/python tools/benchmark_sam_transport.py \
  --session recordings/20261107-232506-0b2599 --samples 200 \
  --output /tmp/sam-transport-benchmark.json
```

从该会话均匀选择 10 张 1280×720 图像轮流处理。每种模式预热 10 次，再统计 200 次；真实子进程解码/读取并返回确认。测试不加载模型，不启动相机或机器人。

| 模式 | 准备中位数 | 准备+传输往返中位数 | 准备+传输往返 P95 |
| --- | ---: | ---: | ---: |
| 原去畸变 + JPEG/Base64 | 7.67 ms | 12.86 ms | 14.18 ms |
| 缓存去畸变 + JPEG/Base64 | 3.59 ms | 8.83 ms | 9.93 ms |
| 缓存去畸变 + 原始图像共享槽 | 1.04 ms | 1.69 ms | 3.22 ms |

离线数据管道中位数减少约 11.16 ms（约 87%）。这些数字不包括模型推理、相机采集、GPU 竞争、等待在途任务和结果网格导出；不能直接等价成端到端观测龄期降幅。采集直达输入的收益需实时日志验证。

## 后续实测

重新启动程序以加载新版代码，选择原先相同的 SAM 启动方案，保持相机输出频率与操作一致，录制一段联合数据或 X1 会话。

比较 `sam_transport` 中：

- `transport`：应为 `raw`。
- `captured_mono_ns → input_submitted_mono_ns`：相机帧到推理输入。
- `input_submitted_mono_ns → prepare_mono_ns`：最新输入等待在途请求完成。
- `prepare_mono_ns → undistorted_mono_ns → encoded_mono_ns`：去畸变与写共享槽。
- `submitted_mono_ns → result_mono_ns`，并与 `inference_ms`、`worker_ms` 对照。
- `published_mono_ns → gui_consumed_mono_ns` 与完整观测龄期的中位数/P95。

旧字段 `gui_submitted_mono_ns` 为兼容既有分析继续保留，值等于 `input_submitted_mono_ns`；新版默认已由采集线程提交，不再表示 GUI 线程执行了提交。`encoded_mono_ns` 在 raw 模式表示写入共享槽完成。

上述传输优化阶段没有更改模型核心推理、深度对齐或模型网格输出。后续的可选 RGB-only 采集见下文。

## 输入等待与采集桥接复查

在 `20261108-172759-315b1a` 的 1586 对连续任务中：

| 指标 | 中位数 | P95 |
| --- | ---: | ---: |
| 相机收到帧到采集桥接完成 | 11.162 ms | 19.338 ms |
| 桥接完成到提交输入 | 0.598 ms | 4.045 ms |
| 输入提交到开始处理 | 22.363 ms | 60.605 ms |
| 输入等待中与上一任务尚未发布结果重叠的部分 | 22.299 ms | 60.550 ms |
| 输入及上一结果都已就绪后到开始处理 | 0.046 ms | 0.073 ms |

上一任务未完成时无法在单在途模型上立即开始下一帧。当前记录显示该等待主要来自采样与推理的相对时序，没有显示持续队列积压或显著的工作线程唤醒延迟。这不是对 GIL 占用的直接剖析，也不能用相减的分位数估算各阶段总和。

新录制会在 `sam_transport.capture_timing` 中保留以下单调时钟边界：

1. `host_received_mono_ns → align_started_mono_ns`：收到帧到开始对齐。
2. `align_started_mono_ns → align_finished_mono_ns`：SDK 软件深度对齐。
3. `align_finished_mono_ns → color_decoded_mono_ns`：提取并解码彩色图。
4. `color_decoded_mono_ns → depth_converted_mono_ns`：提取深度与浮点转换。
5. `depth_converted_mono_ns → capture_slot_written_mono_ns`：布局初始化（首帧）与共享槽写入。
6. `capture_slot_written_mono_ns → capture_send_started_mono_ns`：有效深度比例与元信息。
7. `capture_send_started_mono_ns → host_event_parsed_mono_ns`：JSON 通知、调度及解析。
8. `host_event_parsed_mono_ns → host_bridge_mono_ns`：接收端复制数组等处理。

同时写入 `input_wait_ms`、`input_wait_previous_job_ms`、`input_wait_after_ready_ms`。首任务以及上一任务无效时，不输出后两项拆分，以免误认等待起点。计时改变不涉及相机配置或数据内容。

下一步按这些计时判断是否需要将纯 SAM 的 RGB 推理输入与深度处理拆成独立通道。保持 RGB 像素、内参和帧关联的前提下，该结构能避免 SAM 等待它不使用的深度对齐；收益尚未实测。RGB-D 纠偏、标定、配准预览和录制仍需保留深度处理。

本轮未重写 C++/Rust。Orbbec Python 接口已经调用原生 SDK；应先定位原生处理、拷贝和线程调度各自耗时。改语言不会消除采样时序或在途推理等待。若确认需要合并原生操作和缓冲区生命周期，C++ 采集桥更容易直接使用现有 SDK；Rust 可用于独立通信服务，但需要处理 SDK FFI。语言本身不保证更低的端到端延迟。


## 可选仅 RGB 采集（2026-11-08）

在“视觉观测”页新增 **Gemini 采集模式**：默认 RGB-D；纯 SAM 可选择“仅 RGB（SAM；不启动深度流）”。更改前先停止相机和录制，切换后重新启动相机并启用三维观测。停止相机仅暂停 SAM 输入，已加载的 SAM 模型仍保留，无需重新预热；切换相机采集会使既有视觉标定失效，需重新采集参考。模型未加载时仍可单独预览/录制 RGB。

仅 RGB 路径：

- 只启用默认彩色 stream profile，不启用深度流、帧同步、完整 RGB-D 帧组要求或 AlignFilter。
- 保留彩色原分辨率、解码方式、该彩色 profile 的内参与畸变参数，以及主机接收和设备/system/global 时间戳。
- 不创建、转换、复制、统计或录制深度数组；跨进程槽从 RGB/原始深度/配准深度三数组变为一个 RGB 数组。
- `CameraObservation.calibration` / `.timing` 在 RGB 和 RGB-D 下均可读取；`.rgbd` 在仅 RGB 时为 `None`。SAM 去畸变、共享内存传输、MHR 输出、STL 与机器人仿真重定向保持原链路。
- 联合录制在每帧 `camera` 字段保存内参文件引用和时间信息；RGB-D 原 `rgbd` 字段继续保留。新回放器同时兼容既有录制和仅 RGB 录制，后者不生成 depth 目录或深度 NPY。
- 二维关键点＋深度估计、配准深度预览和左掌面深度几何实验需要 RGB-D；仅 RGB 模式会阻止不兼容的观测启动，并提示切换。

`sam_transport.capture_mode` 记录 `rgb` / `rgbd`，便于在 X1 日志比较。仅 RGB 的 `capture_timing` 不伪造 `align_*`、`depth_converted_*` 时间字段；可用 `host_received → color_decoded → capture_slot_written → capture_send_started → host_event_parsed → host_bridge` 分段比较。接收时间仍是主机取到帧的时刻，不是曝光时刻；关闭帧同步后，主机接收前的等待也可能改变。

验证包含模拟 SDK（只启用彩色、无深度访问/配准/帧同步）、一/三数组采集桥、仅 RGB 录制回放、SAM 模拟子进程推理通信，以及 GUI 模式与兼容性限制。没有开启物理相机、GPU 模型或机器人；真实 RGB-only profile 可用性、视觉效果和端到端延迟收益仍需实测。建议保持 SAM 启动配置、动作、输出上限相同，分别录制 RGB-D / 仅 RGB，比较完整观测龄期与各阶段中位数/P95，而不是把跳过阶段的分位数直接相加。
