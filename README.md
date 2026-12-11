<div align="center">
  <img src="OptUSBProj-ubuntu/assets/motionmirror.svg" width="96" height="96" alt="动映桌面应用图标">
  <h1>动映 · MotionMirror</h1>
  <p><strong>用摄像头与可穿戴 IMU 捕捉人体动作，实时驱动虚拟角色和机器人仿真。</strong></p>
  <p>
    <a href="#快速启动">快速启动</a> ·
    <a href="#姿态来源">姿态来源</a> ·
    <a href="#动作重定向">动作重定向</a> ·
    <a href="#文档与开发">文档与开发</a>
  </p>
  <img src="docs/readme-media/workbench.webp" width="1120" alt="动映工作台，左侧为 STL 人体预览，右侧为设备与动捕操作区">
</div>

动映是面向 Ubuntu 的人体动捕工作台。你可以用 WT901WIFI、摄像头或两者组合获取姿态，在同一界面完成设备绑定、穿戴与相机标定、实时预览、录制和回放，再将动作映射到 STL 人体、VRM 角色或机械臂。

## 姿态来源

| 模式 | 如何生成姿态 | 适合的任务 |
| --- | --- | --- |
| **IMU** | 按身体部位绑定 WT901WIFI，使用厂商姿态或电脑端陀螺＋重力、Mahony、Madgwick、VQF 等后端 | 设备调试、穿戴动作预览、无相机采集 |
| **纯视觉** | 通过上游 Studio 的 SAM 3D Body、InstantHMR 或 FAB worker 获取骨骼，转换为动映的部位姿态 | 无穿戴人体预览、VRM 动捕、机器人仿真 |
| **视觉与 IMU 融合** | 两条可选链路。以 IMU 为主时，用二维关键点和配准深度构成三维骨段，辅助修正双臂航向。以视觉为主时，用视觉估计臂段、以手背 IMU 补充手掌朝向 | 双臂航向纠偏、需要手掌朝向的随动 |

```mermaid
flowchart LR
    I["WT901WIFI · UDP"] --> C["设备绑定与参考标定"]
    V["相机 · RGB / RGB-D"] --> B["视觉骨骼或深度骨段"]
    C --> P["选择姿态来源"]
    B --> P
    P --> H["STL / VRM 人体预览"]
    P --> R["逆运动学 → 机器人仿真"]
    P --> L["录制与回放"]
```

视觉推理由独立的 **SAM 3D Body Studio** 工作进程提供。动映负责消费姿态、管理标定、预览和重定向。纯视觉所需模型权重与推理环境须另行准备。六轴 IMU 可借重力纠正倾斜，长期航向仍可能漂移。

## 穿戴标定

绑带安装角会影响传感器到模型的轴映射。可先用手动轴映射确认方向，再通过引导动作拟合连续安装旋转。双臂联合流程也可在同一轮动作中采集穿戴和相机标定数据，分部位验收后应用。

| 仅手动轴映射 | 应用穿戴标定 |
| :---: | :---: |
| <img src="docs/readme-media/wear-before.webp" width="450" alt="穿戴标定前，STL 人体双臂的抬举方向存在偏差"> | <img src="docs/readme-media/wear-after.webp" width="450" alt="应用穿戴标定后，STL 人体双臂更接近前举"> |

[穿戴标定](OptUSBProj-ubuntu/docs/WEARING_CALIBRATION.md) · [穿戴与相机联合标定](OptUSBProj-ubuntu/docs/COMBINED_ARM_CAMERA_CALIBRATION.md)

## 动作重定向

- **虚拟角色**通过 STL 检查各部位姿态，或将动作映射到自定义 VRM 角色和场景。
- **机器人仿真**包括 X1 双臂 RViz 预览、五指双臂机器人 CoppeliaSim 预览，以及 RoArm-M3 单臂桌面任务 RViz 预览。

<p align="center">
  <img src="docs/readme-media/coppeliasim.webp" width="880" alt="CoppeliaSim 中的五指双臂机器人做双臂抬举随动">
  <br><sub>五指双臂机器人 · CoppeliaSim 随动预览</sub>
</p>

仓库另含默认不发送指令的[实验性真机入口](docs/REAL_ROBOT_SHARED_TELEOP.md)。上图展示仿真中的运动学随动。首次验证请先在人体模型和仿真中完成。

## 快速启动

```bash
git clone https://github.com/hanzibo/MotionMirror.git
cd MotionMirror
```

在 Ubuntu 上按[依赖分层](docs/REPOSITORY_GUIDE.md#依赖分层)准备桌面和视觉环境，按 [Gemini 336L 采集说明](OptUSBProj-ubuntu/docs/RGBD_STAGE_A.md)准备独立相机 SDK。已有 `OptUSBProj-yolo` 和 `orbbec336l` 环境时，从仓库根目录启动主界面：

```bash
conda run --no-capture-output -n OptUSBProj-yolo python -u OptUSBProj-ubuntu/fusion_run.py \
  --camera-source orbbec --rgbd-fps 30 --rgbd-warmup 2
```

1. 在「IMU 设备」分配已联网的设备，或在「视觉观测」启动相机、选择模型并预热。
2. 在「标定管理」完成对应流程，再到「动捕预览」选择姿态来源、采集参考并确认动作方向。
3. 在「机器人」打开所需仿真，或在「录制诊断」保存本次实验。

只想检查 IMU 联网、参数和收包间隔，可以使用[双手手腕控制台](docs/WRIST_CONSOLE.md)。电脑端不同工具默认共用 UDP `1399`，实时运行时请只开一个接收程序。Jetson / ARM 部署参见[板端入口](jetson_teleop/README.md)。

## 文档与开发

| 想了解什么 | 去哪里看 |
| --- | --- |
| 主程序及完整启动选项 | [Ubuntu 应用指南](OptUSBProj-ubuntu/README.md) |
| IMU、相机与视觉 worker | [IMU 后端](OptUSBProj-ubuntu/docs/IMU_BACKENDS.md) · [前置相机](OptUSBProj-ubuntu/docs/WEBCAM_SAM.md) · [SAM 推理配置](OptUSBProj-ubuntu/docs/SAM_FAST_RUNTIME_20261108.md) · [只读 IMU IPC](docs/IMU_IPC.md) |
| 两种融合链路 | [RGB-D 双臂航向纠偏](OptUSBProj-ubuntu/docs/RGBD_LIVE_FUSION.md) · [视觉＋手背 IMU](OptUSBProj-ubuntu/docs/SAM_HAND_IMU.md) |
| 角色与机器人 | [VRM](OptUSBProj-ubuntu/README.md#vrm-网页动捕预览) · [X1 RViz](urdf-model/docs/IMU双臂实时预览.md) · [CoppeliaSim](docs/COPPELIASIM_LIVE_RETARGET.md) · [RoArm-M3](OptUSBProj-ubuntu/README.md#roarm-m3-单臂随动仿真) |
| 仓库结构与测试 | [开发与测试入口](docs/REPOSITORY_GUIDE.md) · [数据链路总览](docs/PROJECT_PIPELINE_OVERVIEW.html) |

原创代码和文档采用 [MIT 许可证](LICENSE)，模型和依赖的许可范围见[第三方材料说明](THIRD_PARTY_NOTICES.md)。设备配置、标定文件和实验录制保存在本地。
