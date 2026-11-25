# 上游开发交接 · InstantHMR 可选 MHR127 骨骼输出

## 目标

请在 `/home/hzb/Work/sam3d-body-deploy` 的 InstantHMR 常驻工作进程中增加**按请求启用的 MHR127 位姿输出**。WT901 将沿用现有 SAM 接入架构，用这份输出驱动 STL、VRM，并单独验证 InstantHMR 与手背 IMU 的融合。第一轮交付只需要上游协议和验收样例，下游适配由 WT901 负责。

当前 `studio/body/instant_worker.py` 已接受 `image` 和 `stream` 请求，默认保存网格、MHR70 关键点及相机平移。InstantHMR SDK 的 `HMRPrediction` 已包含 `mhr_params (204,)`，其 `training/mhr_body.py` 中的 `MHRBody.skeleton()` 已计算 127 个节点的全局位置、四元数和缩放。建议复用这里的正向运动学，导出同一帧预测的骨骼位姿。腕、肘和肩位置只能给出骨段方向，前臂长轴旋转需要保留 MHR 预测的姿态信息。

## 请求和输出

建议沿用现有 JSONL 协议，新增布尔字段 `include_mhr127`，缺省为 `false`，对 `image` 和 `stream` 均生效。字段名可以按 Studio 惯例调整，请在交付时写明最终接口。

```json
{"type":"stream","job":"wt901-000042","jpeg":"<Base64 JPEG>","output":"/tmp/instant-preview","include_mhr127":true}
```

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `pred_joint_coords` | `(127, 3)` | MHR 关节节点位置，单位米。建议与现有 `pred_keypoints_3d` 使用相同的坐标约定，保留独立的相机平移。 |
| `pred_global_rots` | `(127, 3, 3)` | 同一帧 MHR 全局关节旋转矩阵，按原生 rig 节点顺序输出。 |
| `pred_cam_t` | `(3,)` | 现有相机平移。请声明其坐标系、单位，以及用于相机投影时应在何处应用。 |
| `pred_keypoints_2d`、`pred_keypoints_3d` | `(70, 2)`、`(70, 3)` | 保持现有语义和索引。请说明二维点对应的图像尺寸及像素坐标。 |

- 骨骼数组可直接追加到同帧 `person_00.npz`，并保留原有网格和关键点。建议在 `ready` 声明该能力，在 `result.report` 声明骨骼格式版本。默认调用继续按现有协议工作。骨骼已请求但生成失败时，返回该 `job` 的 `error`。
- 在文件写完后再发出对应 `job` 的 `result`。无人时继续返回同一 `job` 的 `empty`，下游只消费对应本次 `result` 的文件。
- 建议单独记录骨骼计算和文件写入耗时，说明是否包含在现有 `hmr_ms` 或 `worker_ms` 内。实时首版可以复用现有 JPEG 和 NPZ 协议。共享内存、仅骨骼模式及跳过蒙皮可以在测到瓶颈后再做。

## 动作重定向需要的坐标契约

1. 提供 127 节点的名称、索引、父节点和 rig 版本，至少明确肩、上臂、前臂、手腕及两侧记名。请提供可核对的参考姿态，或给出生成参考姿态的方法。MHR70 是独立的地标集合。
2. 现有 `_to_camera_axes()` 会把原生 MHR 位置从厘米换算为米，并翻转 Y/Z。导出旋转时请说明矩阵如何作用于向量、列向量所代表的局部轴、关节局部轴是否也换基，以及位置和旋转如何共同表示一个关节坐标架。建议附一个左或右前臂的例子，包含转换公式及 XYZ 轴方向，便于 WT901 与 SAM 输出逐项对照。
3. 注明 `pred_cam_t` 是否已计入导出的关节位置，并记录有效焦距、主点、输入宽高及坐标是否对应原始或去畸变 RGB。下游据此叠加骨架并做自己的相机标定。
4. 保留模型本帧的预测结果。如果启用了任何上游姿态滤波，请回报实际配置。当前 worker 只输出最高置信度人体，请保留检测框与分数，并明确该分数的语义。跨帧人物身份保持可由下游另行验证。

## 交付与验收

- 给出使用 Studio 环境的完整启动命令、可复制的 `image` 和 `stream` 请求、一个带骨骼的样例 NPZ 及字段说明。优先验证已部署的 Medium 288 / fit 2 / TensorRT。
- 验证旧请求、骨骼请求和无人帧。检查数组形状、有限值，并确认旋转近似满足 `RᵀR = I`、`det(R) = +1`。给出与 SDK 内部 FK 输出的一致性检查。
- 附自然下垂、屈肘及前臂绕长轴旋转的少量帧，或提供可复现的等价 FK 样例。分别检查左右节点、骨段方向和局部轴；标明实拍样例或合成样例。
- 同一运行配置下记录关闭与开启骨骼输出的逐帧耗时，至少报告中位数和 P95。说明样本数、预热方式和计时边界。

参考入口 · 上游 `docs/HANDOFF_INSTANTHMR.md`、`studio/body/instant_worker.py`、`third_party/InstantHMR/instanthmr/inference.py`、`third_party/InstantHMR/training/mhr_body.py`。下游 `OptUSBProj-ubuntu/optusbproj_ubuntu/sam3d_observation.py` 已消费 `pred_joint_coords` 和 `pred_global_rots`。
