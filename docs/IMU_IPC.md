# Studio 本机 IMU 发布端

先关闭占用 UDP 1399 的 WT901 GUI 或录制程序。将设备绑定到实际佩戴部位，从 WT901 仓库根目录执行下列命令，并替换示例 ID。

```bash
/home/hzb/miniconda3/envs/OptUSBProj-yolo/bin/python -m wt901.imu_ipc \
  --slot l_wrist=WT5500000001 --slot r_wrist=WT5500000002 \
  --slot l_ankle=WT5500000003 --slot r_ankle=WT5500000004 \
  --record "$PWD/imu-$(date +%Y%m%d-%H%M%S).jsonl"
```

双腕测试只填写两条腕部绑定。双腕加双踝测试填写全部四条。Studio 负责相机、融合和逐帧关联记录。按 Ctrl+C 结束发布并关闭录包文件。

`--record` 可选，路径须指向已有目录中的新文件。发布端在同一个 UDP 监听器上将每条有效样本同时写入 JSONL 并广播，无客户端时也照常录制。文件内容与 IPC 消息逐字节一致，可用 `session_epoch` 和 `seq` 对照 Studio 的帧记录。文件缓冲约每 250 ms 刷新，正常退出时关闭前刷新；磁盘写入错误会终止发布并报告错误。

## `wt901_imu_ipc.v1`

客户端使用 `AF_UNIX` / `SOCK_STREAM` 连接 `${XDG_RUNTIME_DIR:-/run/user/<uid>}/wt901/imu-v1.sock`。发布端可用 `--socket` 覆盖路径。连接后直接读取 UTF-8，每行一个 JSON 对象，以 LF 结尾。一行可能分多次读取。断线时丢弃未完成行并重新连接。重连从后续样本开始。

| 字段 | 定义 |
| --- | --- |
| `schema_version` | 固定为 `wt901_imu_ipc.v1` |
| `slot`、`device_id` | 槽位名及 WT901 设备 ID。槽位为 `l_wrist`、`r_wrist`、`l_ankle`、`r_ankle` |
| `session_epoch`、`device_epoch` | 进程会话和设备时钟段的不透明字符串。检测到设备时钟重置时更新该设备的 epoch |
| `seq` | 会话内全槽位共享序号，从 1 开始。用于诊断发布链路，传感器发端丢包需另测 |
| `valid`、`source` | 已发布样本为 `true`，来源固定为 `vendor_rpy_zyx`。订阅端按每槽样本年龄判定过期 |
| `host_mono_ns` | UDP 在用户空间读出时的单调时钟纳秒整数，可与同一主机的相机接收时间比较 |
| `dev_ts_s`、`sample_mono_ns` | 设备段内经过午夜展开的相对秒数。v1 的主机采样时刻估算字段为 `null` |
| `R_ref_from_sensor` | 行优先 9 个浮点数，旋转顺序为 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`。参考系 +Z 向上，航向采用固件基准 |
| `omega_body_rads`、`acc_body_ms2`、`mag_uT` | 机体系 XYZ，单位为 rad/s、m/s²、µT。加速度保留静止重力分量 |

订阅端保持只读。连接上的输入、断开或积压超限会关闭该客户端。只有已绑定的新样本进入数据流，槽位断流通过样本年龄反映。设备时间戳落后 200 ms 以内按乱序或重复丢弃，大幅回退或超出主机间隔的明显前跳会开启新的设备时钟段。
