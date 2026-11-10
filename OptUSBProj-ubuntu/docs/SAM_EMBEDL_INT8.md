# WT901 使用 Embedl INT8 骨干

## 启动

在“视觉观测 → SAM 启动配置／应用并预热”中选择：

- **实验：Fast INT8 384 身体（Embedl）**：384、Fast 身体、INT8 TensorRT 骨干。
- **Fast INT8 512 身体（Embedl）**：512、Fast 身体、INT8 TensorRT 骨干。
- **Fast384 实时（FP16）**：默认方案，作为同分辨率对照。
- 原 Fast512 和 Standard512 方案继续保留。

也可自行选择“骨干精度”。INT8 仅允许 Fast 身体模式，自动开启并锁定骨干 TensorRT；切换到 Standard 或 full 时恢复 FP16。界面允许导入上游合法的 INT8 512 身体方案。

“导入方案／导出方案”保留 `backbone_precision` 和 Studio 的其他配置字段。旧方案缺失精度时使用 FP16；每次启动前都经过 Studio 当前校验器，重新生成规范化配置、启动脚本路径和配置签名。

引擎路径由 Studio 的 `studio_paths.py` / 本机路径配置管理，WT901 不另存一份引擎路径。Studio 源目录默认仍为 `~/Work/sam3d-body-deploy`。

## 数据与诊断

相机 RGB 共享内存传输、MHR 输出、STL 重定向及机器人 IK 保持原有协议。内部 INT8 混合精度不要求将图像传输或姿态输出改为 INT8。

模型预热后状态文字显示骨干精度。已有录制中的 `sam_runtime` 保存：

- `actual_config.backbone_precision`：实际规范化启动配置。
- `ready_status.backbone` / `frame_status.backbone`：上游报告的精度、输入输出尺寸、引擎路径和调用次数（INT8）。
- `backbone_engine`：预热完成时引擎绝对路径、文件大小及修改时间。这是文件元数据，不是内容 SHA256。
- `implementation.files.embedl_backbone.py`：源文件 SHA256，纳入实现指纹。

原 FP16 上游状态没有引擎路径时，`backbone_engine` 为 null。模型、引擎和本机路径配置不写入 Git。

## 验证顺序

1. 使用相同图像、相机内参和反馈次数，在全部优化开启条件下分别运行 FP16 384 与 INT8 384；建议 FP16 → INT8 → INT8 → FP16 配对顺序。
2. 核对实际精度、骨干调用次数和实现指纹后，再比较预热后推理时间、骨架位置及旋转差异。量化存在数值差异，不使用 FP16 数值一致性断言。
3. Gemini 实时流下分别录制同类动作，比较持续输出频率、观测年龄、静止抖动、遮挡恢复及快速动作。
4. 先使用 STL / 机器人仿真预览观察输出，再验证已有真机流程。

注意：现有 `sam3d_benchmark_bridge.py` 比较的是优化开关 off/on，并不是 FP16/INT8 精度配对工具；不要把它的既有收益与上游量化收益相加。

384 引擎沿用原量化尺度，未重新校准。上游静态图测试耗时不等于实时相机频率，模型间数值差异也不等于真实人体误差。本次接入的自动检查不加载模型、不启动相机或机器人；实时重建效果仍需录制验证。
