# 微课/录课修音

**当前标准 v1.0.0** — 见 [VERSION](VERSION)、[CHANGELOG](CHANGELOG.md)、[修音标准](docs/修音标准.md)。
操作手册（含踩过的坑）在 [.claude/skills/autotune/SKILL.md](.claude/skills/autotune/SKILL.md)。

## 正式流程

```
取左声道 → 语句段噪声门 → 全频段平坦 +8.9 dB → 限幅 -1 dBFS → 口误剪辑 → 192k MP3 / MP4
```

| 环节 | 参数 |
|---|---|
| 声源 | 左声道（不用左右混音：高频会反相抵消） |
| 判语音 | 10ms RMS ≥ -46 dB；句内 <200ms 空隙桥接不关门 |
| 起止 | 吸附到能量谷底，12ms 淡入 / 40ms 淡出；段外数字静音 |
| 增益 | +8.9 dB 平坦，无 EQ、无压缩 |
| 限幅 | -1 dBFS（`--clean`） |
| 口误剪辑 | 重说半句、整句重说、结巴重复字；剪点必须落在 ≥30 dB 的静音里 |

```powershell
# 纯音频：修音 + 删口误
.\.venv\Scripts\python.exe src\edit_video.py 录音.m4a -o 录音_修音.mp3 --audio-only --list 剪辑清单.txt

# 视频：修音 + 删口误，剪点对齐视频帧，音画同步自检
.\.venv\Scripts\python.exe src\edit_video.py 课程.mp4 -o 课程_修音.mp4 --list 剪辑清单.txt

# 只修音不剪时长（视频音轨请用这条，剪时长会音画不同步）
.\.venv\Scripts\python.exe src\standard.py 输入.wav -o 输出.wav --clean

# 先看会删哪里
.\.venv\Scripts\python.exe src\edit_video.py 课程.mp4 -o x.mp4 --dry-run
```

模块：

```
src/standard.py    修音链（左声道 / 语句段门限 / 平坦增益 / 限幅）
src/edit.py        口误检测：转写、重说识别、DTW 复核、剪点吸附与拼接
src/edit_video.py  音视频一体化：帧对齐剪点、分开编码、音画时长自检
docs/修音标准.md    标准说明与实测数据
tests/             DSP 单元测试、端到端测试
```

---

以下为早期完整流水线（降噪 / 去齿音 / 响度规整，**非当前标准**），保留备查。

## 环境状态

| 组件 | 版本 / 位置 |
|---|---|
| Python | 3.11.9（`py -3.11`） |
| 虚拟环境 | `.venv` |
| PyTorch | 2.6.0 + cu124（RTX 4080 16GB） |
| 语音增强 | `clearvoice` 0.1.2（PyPI 官方包），模型 `MossFormer2_SE_48K` |
| 语音识别 | `faster-whisper` 1.2.1 + large-v3 权重 |
| VAD | `silero-vad` 6.3 |
| ffmpeg | `third_party/ffmpeg/bin`（由 `src/config.py` 自动注入 PATH） |
| 模型缓存 | `models/cache`（HF / torch / modelscope 全部重定向到 E 盘） |

## 路径要求

项目目录必须保持**纯 ASCII**：`torch.jit`、`hf-xet` 等底层实现走窄字符 API，
遇到中文路径会报 `errno 2`（文件明明存在却打不开）。目录已由 `修音2.0`
改为 `autotune 2.0`，空格不影响这些库，但不要改回中文目录名。

## 国内网络说明

直连 `download.pytorch.org` 和 `huggingface.co` 不稳定，本环境已固化以下镜像：

- PyPI → `mirrors.aliyun.com`（写入 `.venv/pip.ini`，激活即生效）
- PyTorch wheel → `mirrors.aliyun.com/pytorch-wheels/cu124`
- HuggingFace → `hf-mirror.com`（`src/config.py` 里 `HF_ENDPOINT`）
- 大文件下载 → `tools/fetch_parallel.py`（多线程分块 + 断点续传，单线程 0.9MB/s → 3MB/s）

## 常用命令

```powershell
# 激活环境
.\.venv\Scripts\Activate.ps1

# 环境自检（只读）
.\.venv\Scripts\python.exe src\verify_env.py

# 自检 + 真实 GPU 推理
.\.venv\Scripts\python.exe src\verify_env.py --deep
```

## 修音

```powershell
# 默认高质量档：全部环节
.\.venv\Scripts\python.exe src\pipeline.py 课程.mp4 -o 课程_修音.mp4

# 快速档（跳过降噪），适合先看效果
.\.venv\Scripts\python.exe src\pipeline.py 课程.mp4 -o 课程_修音.mp4 --preset fast

# 纯音频 + 输出字幕和报告
.\.venv\Scripts\python.exe src\pipeline.py 录音.wav -o 录音_修音.wav --srt 字幕.srt --report 报告.json

# 跳过某些环节 / 只跑指定环节
.\.venv\Scripts\python.exe src\pipeline.py 课程.mp4 -o out.mp4 --skip breath denoise
.\.venv\Scripts\python.exe src\pipeline.py 课程.mp4 -o out.mp4 --only eq level gain limit
```

流水线顺序**固定**，参数只控制开关：

```
抽轨 → 去瞬态 → 降噪 → 气口 → 去齿音 → EQ → 音量均衡 → 响度补偿 → 限幅 → 响度归一化 → 回封装
```

| 环节 | 实现 | 要点 |
|---|---|---|
| 去瞬态 | `declick.py` | 高通后峰值/局部中位数，短于 40ms 才算咔哒；线性插值修复 |
| 降噪 | `denoise.py` | MossFormer2_SE_48K，立体声按通道处理保持声像 |
| 气口 | `breath.py` + `asr.py` | Whisper 词间空隙 + 能量 + 频谱质心三重判据；**降增益不删时间** |
| 去齿音 | `deess.py` | 只在 5.5–9kHz 频带做功，低中频原样通过 |
| EQ | `dynamics.highpass` | 80Hz 四阶零相位高通 |
| 音量均衡 | `dynamics.level` | 自动增益骑乘，只压衰减、限制提升以免抬底噪 |
| 响度补偿 | `pipeline.stage_gain` | 限幅前统一推到目标响度，为峰值留余量 |
| 限幅 | `dynamics.limit` | 5ms 前瞻 + 保持，末端硬削保证不越界 |
| 响度归一化 | `loudness.py` | 两遍法；线性模式受限时自动回退动态模式 |
| 回封装 | `audio_io.mux` | `-c:v copy`，视频流绝不重编码 |

设计约束：**每个环节都严格保持长度**，因此画面与口型始终对齐。
`pipeline` 结束前还会做一次长度自检并强制对齐。

### 性能参考（RTX 4080）

| 素材 | 耗时 |
|---|---|
| 8 秒测试片 | 约 7 秒（其中降噪 5 秒） |
| 45 分钟录课 | 约 40–70 秒（降噪为主） |

DSP 各环节合计不到 1 秒，瓶颈完全在神经网络。

## 测试

```powershell
# DSP 单元测试（合成信号，秒级）
.\.venv\Scripts\python.exe tests\test_dsp.py

# 端到端：合成视频 → 完整流水线 → 校验时长/响度/视频流
.\.venv\Scripts\python.exe tests\test_integration.py
```


## 目录

```
src/          pipeline 代码
  config.py     路径、镜像、全部可调参数
  pipeline.py   编排器与命令行
  audio_io.py   抽轨 / 读写 wav / 回封装
  declick.py    去瞬态（口水音、咔哒）
  denoise.py    降噪（clearvoice）
  breath.py     气口检测与增益自动化
  deess.py      去齿音
  dynamics.py   EQ / 音量均衡 / 限幅
  loudness.py   响度归一化
  asr.py        词级时间戳与字幕
tests/        单元测试 + 端到端测试
tools/        fetch_parallel.py 下载器
third_party/  ffmpeg（bin 由 config 自动注入 PATH）
checkpoints/  clearvoice 模型权重（MossFormer2_SE_48K）
models/       whisper-large-v3 本地权重 + HF 缓存
wheels/       本地 wheel 备份（torch / torchaudio）
output/       处理结果
```
