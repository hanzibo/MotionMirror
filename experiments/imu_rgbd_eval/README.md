# IMU + RGB-D 骨段纠偏 AprilTag 验证实验手册

本目录用于验证 WT901 四传感器上肢 **IMU + RGB-D 可靠度门控航向纠偏** 方案，同时直接服务于课程研究报告（[IMU_RGBD_Research_Proposal.pdf](../英语作业/IMU_RGBD_Research_Proposal.pdf)）的数据采集、因果对照分析与论文出图。

## 1. 硬件与默认标签配置

- 4 枚 `tag36h11` 打印标签，黑框外沿 **80 × 80 mm**（不含白边），刚性粘贴于 4 个 WT901 IMU 表面。
- 默认部位映射（可在 GUI 前端“AprilTag 融合验证实验”窗口中随时修改并保存）：
  - 左上臂 (`left_upper_arm`): **ID 23**
  - 右上臂 (`right_upper_arm`): **ID 20**
  - 左前臂 (`left_forearm`): **ID 22**
  - 右前臂 (`right_forearm`): **ID 21**
- 推荐相机距离（Orbbec Gemini 336L, `1280×720`）：**1.2–1.6 m**（单标签边长约 30–40 px，同时完整覆盖双臂展开）。

## 2. 标准操作流程（GUI 一站式完成）

1. **启动动映 Studio**，连接 4 个 WT901 IMU 与 Orbbec Gemini 336L（RGB-D 模式 + 2D 关键点视觉观测）。
2. 在右侧“标定”页点击 **「AprilTag 融合验证实验（手眼标定 / 5分钟定点评估）」**：
   - **页签 1（标签配置与实时可见性）**：核对 ID `23/20/22/21` 与尺寸 `80.0 mm`，勾选“开启实时 4-Tag 可见性监测”，确认 4 枚标签能稳定出现绿灯。
   - **页签 2（Stage 0 独立硬件手眼标定）**：只需做一次（不撕标签即长期复用）。手持或佩戴 IMU+Tag 面向相机，在 15 秒内缓慢做两个不共线方向的小幅转动（±30° 俯仰 + 左右摆动/滚转，无遮挡），自动解算精确连续刚体矩阵 $R_{ST}$ 并保存至 `hardware/tag_imu_extrinsics.json`。
3. **双臂一体标定（穿戴 + 相机）**：
   - 运行原有「双臂一体标定 · 穿戴＋相机（一次动作）」；在 `neutral` 静止窗口会自动附带只读 AprilTag 中立位基准及 $Q_{\text{tag}}$ vs $Q_{\text{fusion}}$ 一致性体检，绝不干扰原有穿戴/融合拟合。
   - 勾选合格部位应用，并切换为 `GYRO_RGBD`。
4. **页签 3（5 分钟定点校验录制）**：
   - 填写数据集（`dev` / `eval`）、受试者（`P01`）、会话（`session_01`）、试次（`trial_01`），保持勾选 **轻量录制**（跳过逐帧 `.npy` 深度图、JPEG 92，5 分钟约 600 MB 不丢帧）。
   - 点击「开始 5 分钟定点校验录制」，按大字提示在 `0 / 1 / 2 / 3 / 4 / 5 min` 各进入 6–8 秒 **4-Tag 清晰可见定点校验姿势**（CP0–CP5），中间自然穿插无遮挡运动、计划遮挡（15 s）+ 解除恢复（15 s）与近竖直保持。
5. **一键离线四路对照与出图**：
   - 录制完成后点击「一键运行离线四路对比 + 出图」，或命令行执行：

```bash
/home/hzb/miniconda3/envs/OptUSBProj-yolo/bin/python \
  experiments/imu_rgbd_eval/offline_eval.py \
  experiments/imu_rgbd_eval/data/dev/P01/session_01/trial_01 \
  --output experiments/imu_rgbd_eval/data/analysis/P01_trial_01 \
  --extrinsics experiments/imu_rgbd_eval/hardware/tag_imu_extrinsics.json \
  --ablations

/home/hzb/miniconda3/envs/OptUSBProj-yolo/bin/python \
  experiments/imu_rgbd_eval/plot_report.py \
  experiments/imu_rgbd_eval/data/analysis/P01_trial_01/eval_summary.json
```

多受试者汇总与受试者级 95% Bootstrap 置信区间：

```bash
/home/hzb/miniconda3/envs/OptUSBProj-yolo/bin/python \
  experiments/imu_rgbd_eval/offline_eval.py \
  --aggregate experiments/imu_rgbd_eval/data/analysis/P*/eval_summary.json \
  --output experiments/imu_rgbd_eval/data/analysis/aggregate_bootstrap.json
```

## 3. 目录规整约定

- `experiments/imu_rgbd_eval/data/` 已加入 `.gitignore`，仅存本地大体积录制与分析产物，不污染 Git。
- `dev/` 与 `eval/` 严格隔离：调参与流程演练仅使用 `dev/`，正式统计仅聚合 `eval/`。
