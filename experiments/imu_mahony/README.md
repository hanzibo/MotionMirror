# Mahony 六轴离线倾斜对比

不安装新依赖；使用现有 wt901 环境的 NumPy。可选 VQF 若已安装，会生成独立标注的均匀重采样补充结果，不与逐包主比较混用。

```bash
cd /home/hzb/Work/WT901
/home/hzb/miniconda3/envs/wt901/bin/python experiments/imu_mahony/compare.py '<录制目录>'
/home/hzb/miniconda3/envs/wt901/bin/python -m unittest discover -s tests -p test_mahony_imu.py
```

输出 `<录制目录>/mahony_comparison/summary.json`、`timeseries.csv`、`comparison.svg`。

另含 `gui_mahony`（Kp=1、Ki=0）与可选 `gui_vqf`，复用实际 GUI 后端，
对超过 200ms 的缺口保持姿态并跳过未知区间；VQF 使用因果等间隔网格适配。
它们与原始无缺口门控 Mahony 扫描及 `supplementary_vqf_uniform` 的全局重采样结果不同，不能混为同一策略。
GUI 使用与依赖见 `OptUSBProj-ubuntu/docs/IMU_BACKENDS.md`。

Mahony 按 2008 年显式互补观测器实现，采用与现有算法一致的初始传感器参考系、相邻测量角速度平均及 SO(3) 指数映射，使用旧零偏进行本步姿态更新，随后显式更新积分零偏。该离散实现不逐位等同于 AHRS 库的四元数 Euler 更新。角速度为零时仍持续反馈；没有运动门控或静止零偏预拟合。

主结果按可信设备时间逐包重放，不插值缺失包；缺口内运动无法恢复。偏离现有算法的动态倾斜只能视为分歧，不能视为误差。静止末段加速度平均值仅是准静态重力参考，不是外部精度真值。抖动 RMS 包含末段尚未收敛的缓慢变化。

参数扫描是探索性试验，不是独立验证；不能以同一录制挑出参数再宣称普遍最优。脚本中的 update 耗时是单轮离线记录，仅供量级参考，非严格实时基准。

## Madgwick 同输入比较

`compare.py` 也运行与 GUI 相同的 `MadgwickBackend(beta=0.1)`，标识为 `gui_madgwick`；β=0.033/0.05 是额外探索组。均按实际设备 dt 更新，超过 200ms 保持；输出仍在 `mahony_comparison/` 以兼容旧结果路径。结束静止残差和动态算法间差异都不是动态真值。公式来源及 GUI 用法见 `OptUSBProj-ubuntu/docs/IMU_BACKENDS.md`。
