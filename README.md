# Wan2.2 IT2V 5B 训练框架

## 这次我要你做什么

为 Wan2.2 TI2V/IT2V 5B 搭一个独立训练框架，只训练 Wan2.2 5B 单模型，不引入 OVI 双塔结构。框架参考：

- 当前只读 Wan2.2 目录里的 `WanTI2V`、`WanModel`、`Wan2_2_VAE`、`T5EncoderModel`。
- 旧项目 `uniTIAV/posttrain/debug.sh` 与 `zz_trainmm.sh` 的单机、多机启动方式。
- VideoX-Fun 的 Wan2.2 训练流程：metadata 数据、bucket、flow matching 目标、I2V/TI2V 首帧条件、warmup、checkpoint。
- 当前默认配置对齐 `/mnt/data/nlp/user/qiaoqian/uniTIAV/posttrain/debug.sh` 和 `/mnt/data/nlp/user/qiaoqian/uniTIAV/configs/debug.yaml`。

## 工作规则

- 默认先阅读相关代码和文档，再开始修改。
- 修改前先说明影响范围。
- 只做和当前任务相关的最小改动。
- 提交前必须运行最小验证。
- 说明用中文，代码、命令、文件名保持英文。
- 不要修改无关文件。
- 一些无关的临时文件最后可以删掉。

## 设计

这个项目有意保持为 Wan2.2 原始代码外的一层轻量训练封装。Wan2.2 的 Python 源码已内置在本项目的 `src/wan/` 下，因此训练不再依赖外部 Wan2.2 仓库路径；后续模型结构相关改动可以直接在 `src/wan/` 中完成。

主要扩展点：

- `data.bucket_policy`：将仅按帧数分桶改成按分辨率或 token 长度分桶。
- `data.metadata_keys`：映射未来新增的 metadata 字段，不需要修改 trainer。
- `trainer.mode`：默认是 `i2v`，并在 trainer 内保留 `t2v` 和 `mixed_ti2v` 钩子。
- `model.trainable_modules`：默认全量微调，后续可用基于子串匹配的模块选择方式做部分训练。

`training.mode: i2v` 遵循当前 Wan2.2 `WanTI2V.i2v` 逻辑：视频 latent 的第一帧保持干净，对应的 timestep token 置零。`training.mode: mixed_ti2v` 是 VideoX-Fun 风格的 50/50 文本条件与图像条件混合钩子，供后续使用。

在 `i2v` / `it2v` 模式下，首个 latent frame 作为干净视觉条件，不参与 denoising velocity loss；采样时 Wan2.2 也会在每一步后把该条件帧重置为干净 latent。

架构图：

![Wan2.2 IT2V 5B 训练框架架构图](figures/wan22_it2v_architecture.svg)

当前 metadata 用下面的命令检查过：

```bash
head -1 /mnt/data/nlp/user/qiaoqian/dataset/uni/metadata_wan_fps24_v3.jsonl
```

其中包含 `video`、`ovi_general_prompt_emb`、`n_frames`、`width` 和 `height`。本项目会有意忽略音频相关字段，例如 `mel_3dvae_token_fps24`。

一条实际 JSONL 数据样本如下：

```json
{"video": "videos_fps24/ktZkTX_kE8g_0.mp4", "ovi_general_prompt_emb": "ovi_general_prompt_emb/ktZkTX_kE8g_0.safetensors", "mel_3dvae_token_fps24": "mel_3dvae_token_fps24/ktZkTX_kE8g_0.pt", "fps": 24.0, "n_frames": 97, "width": 512, "height": 512}
```

训练当前会使用 `video` 读取视频、使用 `ovi_general_prompt_emb` 读取文本条件 embedding，并用 `n_frames`、`width`、`height` 做 bucket 分组。这里的相对路径会按 metadata 文件所在目录解析；`mel_3dvae_token_fps24` 和 `fps` 当前不会进入 Wan2.2 IT2V 训练。

默认 bucket 策略是 `frame_resolution`：它使用 uniTIAV 风格、与 VAE 对齐的帧数 bucket，并参考 VideoX-Fun 的宽高比 bucket 路径加入 metadata 的宽高比和面积键。如果只想使用严格的帧数 bucket，可以设置 `data.bucket_policy.type: frame`。

## 目录结构

```text
configs/wan22_it2v_5b.yaml       # 可编辑的训练配置
inference_data/                  # 推理冒烟测试的最小 prompt 和参考图
scripts/batch_infer_wan_i2v.py   # 本项目内置的 Wan2.2 批量推理入口
scripts/train_single_node.sh      # 单机 torchrun 示例
scripts/train_multinode.sh        # 多机 torchrun 模板
src/wan_it2v_train/
  train.py                        # CLI 入口
  data/                           # metadata、视频加载、bucket sampler
  models/                         # Wan2.2 组件加载器
  trainers/                       # flow-matching 训练循环
src/wan/                          # 内置 Wan2.2 Python 源码
```

## 快速开始

### 1. 推理冒烟测试

先运行推理冒烟测试。它使用当前 Wan2.2 的批量推理入口，并采用与 `scripts/run_random_inference_batch.sh` 相同的 5B 选项：

```bash
bash scripts/infer_smoke_ti2v.sh
```

冒烟测试默认写入 `/tmp/wan22_it2v_infer_smoke_official`。最近一次本地验证产出如下：

- `manifest.jsonl`：一条 `status: done` 记录。
- `ref_01/job_00001_p001_ref_01_s1234.mp4`：5 帧，768x1152。

### 2. 训练冒烟测试

启动完整任务前，先运行一个真实训练 step：

```bash
bash scripts/train_smoke_single_step.sh
```

该命令会使用真实的 Wan2.2 TI2V 5B checkpoint、真实的 uniTIAV metadata、真实的视频解码、VAE 编码、prompt embedding 加载、DiT 前向/反向计算，以及一个 optimizer step。它会将默认配置覆盖为：

- `data.max_num_frames=5`
- `training.max_steps=1`
- `training.save_steps=0`
- `training.save_final=false`
- `training.save_epoch_end=false`
- `distributed.fsdp=false`
- `training.output_dir=/tmp/wan22_it2v_train_smoke`

最近一次本地验证完成了一个 step，结果如下：

- dataset samples：`7425`
- bucket：`((5, 100, 1), 7425)`
- loss：`0.0906`
- 冒烟测试禁用了 checkpoint 写入

### 3. 完整训练

先编辑 `configs/wan22_it2v_5b.yaml`：

- `model.checkpoint_dir`：`Wan2.2-TI2V-5B` 权重路径。
- `data.metadata_paths`：JSONL/JSON metadata 文件。
- `training.output_dir`：checkpoint 和日志输出路径。
- `training.save_final` / `training.save_epoch_end`：正常训练时保持开启；只有在不应写入完整 5B checkpoint 的冒烟测试中才关闭。

单机：

```bash
bash scripts/train_single_node.sh configs/wan22_it2v_5b.yaml
```

多机：

```bash
bash scripts/train_multinode.sh configs/wan22_it2v_5b.yaml
```

### 4. VS Code Debug

启动训练时打开 debugpy 等待 attach：

```bash
bash scripts/train_smoke_single_step.sh configs/wan22_it2v_5b.yaml --set debug=true
```

或者直接用训练入口：

```bash
PYTHONPATH=src python -m wan_it2v_train.train \
  --config configs/wan22_it2v_5b.yaml \
  --set debug=true \
  --set data.debug_no_media=true \
  --set training.max_steps=1 \
  --set distributed.fsdp=false
```

看到 `Waiting for debugger attach on localhost:10638` 后，在 VS Code 里选择 `Attach Wan2.2 IT2V train (debugpy 10638)`。

### 5. SwanLab 可视化训练

训练过程支持可选写入 SwanLab。默认配置里 `swanlab.enabled: false`，所以未安装或未登录 SwanLab 时不会影响正常训练。

安装并登录：

```bash
python -m pip install swanlab
swanlab login
```

开启云端记录：

```bash
bash scripts/train_single_node.sh configs/wan22_it2v_5b.yaml \
  --set swanlab.enabled=true \
  --set swanlab.mode=cloud \
  --set swanlab.project=wan22-it2v-train
```

如果只想本地记录，可以把 `swanlab.mode` 改成 `local` 或 `offline`。`swanlab.logdir` 为空时，日志会写到 `training.output_dir/swanlab`。

如果训练从 checkpoint 续训，并且希望 SwanLab 图表也接到同一个实验，需要同时指定模型 checkpoint 和 SwanLab 实验 ID：

```bash
bash scripts/train_single_node.sh configs/wan22_it2v_5b.yaml \
  --set training.resume_checkpoint=/path/to/checkpoints/model-step-00001000.pth \
  --set swanlab.enabled=true \
  --set swanlab.resume=allow \
  --set swanlab.id=<swanlab-experiment-id>
```

当前只在主进程 rank 0 记录指标，避免多卡重复写入。记录项包括：

- `train/loss`
- `train/loss_video`
- `train/lr`
- `train/epoch`
- `train/global_step`

metadata 默认支持这些别名：

- 视频路径：`video`、`file_path`、`path`
- prompt 文本：`text`、`prompt`、`caption`
- prompt embedding：`prompt_emb`、`text_emb`、`ovi_general_prompt_emb`
- 参考图像：`image`、`ref_image`、`start_image`
- 帧数：`n_frames`、`num_frames`、`frames`
- 宽/高：`width`、`height`、`video_width`、`video_height`

第一版默认会优先从 metadata 加载 prompt embedding；如果不可用，并且 `text.condition_source` 为 `text` 或 `auto`，trainer 会在线使用 Wan T5。

## 已验证命令

当前版本已用以下命令验证：

```bash
bash -n scripts/infer_smoke_ti2v.sh
bash -n scripts/train_smoke_single_step.sh
bash -n scripts/train_single_node.sh
bash -n scripts/train_multinode.sh
PYTHONPYCACHEPREFIX=/tmp/wan22_it2v_pycache python -m compileall src scripts tests
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
  python -m pytest -q -p no:cacheprovider tests/test_config_and_data.py
bash scripts/train_smoke_single_step.sh
```
