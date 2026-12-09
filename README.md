# 自回归语音预测 / Autoregressive Speech Prediction

[简体中文](#zh-cn) · [English](#english)

<a id="zh-cn"></a>

## 简体中文

本项目比较 **EnCodec** 和 **FACodec** 在相同时间跨度下的自回归语音预测表现。两条路线使用相同的训练语音裁剪和更新预算。每个切点提供 **1 秒观测语音**，模型生成后续 **200 毫秒**，再将十段预测拼接为 **2 秒**进行评分。正式测试覆盖 **223 条配对语音**。两套 Transformer 的平均 STOI 和宽带 PESQ 均低于各自的重复末帧基线。

- [主结果表](stage5-results/main_results.csv)包括模型预测、重复末帧和真实 token 重建。
- [论文表 4 对照](stage5-results/paper_table4_comparison.csv)并列展示本项目与 Wang 等人的结果。论文按单帧预测，项目采用 200 毫秒预测，两套分数应结合协议差异解读。
- [逐语句配对差值](stage5-results/paired_differences.csv)记录同一批样本上各方法的差值。三项指标为 STOI、宽带 PESQ 和 DNSMOS P.835 OVRL。

### 复现步骤

1. **准备数据和权重。** 从课程发放渠道取得语音压缩包，按 [数据与权重](#data-assets)核对 SHA-256。解压后应有 `si_tr_s`、`si_dt_05` 和 `si_et_05` 三个目录。EnCodec、FACodec 和 DNSMOS 权重按表中路径获取。课程档案与原始 WSJCAM0 发行版的等价性尚未核实。
2. **配置环境。** 训练和编解码使用 Windows、Python 3.12、PyTorch / TorchAudio 2.6.0+cu124。评分使用 Python 3.9 CPU 环境及固定版本的 pystoi、PESQ 和 ONNX Runtime。安装命令和 CUDA 自检见 [运行环境](#environments)。
3. **重新训练。** 先生成数据清单，再按 [训练命令](#training)新建运行目录并生成固定裁剪计划。两条路线各用 12,776 条语句训练两轮，共 6,388 步。检查点保存模型和优化器状态，同一运行目录可续跑。
4. **验证和测试。** 按 [验证与评分](#evaluation)先跑验证，再锁定解码策略、评分窗口和测试切点。重新运行时，基于渲染预算选取的测试子集可能随硬件吞吐量变化。
5. **复算正式主表。** 按 [小样本验证与主表复算](#audit)解压归档结果后运行 `verify_results.py`，可从 1,338 行逐语句评分重算 6 行主结果。运行小样本流程需要外置数据和权重，单独复算主表只需要仓库内的评分归档。

### 外部来源与 AI 使用

方法参考 Wang、Yang 和 Wang 的论文，并使用 Meta EnCodec、Amphion FACodec 和 Microsoft DNS Challenge 发布的实现或权重。OpenAI Codex 协助编程、实验、分析和文档起草。来源和版本见 [英文来源说明](#sources)。

<a id="english"></a>

## English


A matched EnCodec and FACodec comparison on 223 test utterances. Both models predict 200 ms from one second of observed speech. Neither model improved mean STOI or PESQ over the repeat-last-frame baseline. See [main results](stage5-results/main_results.csv) and [paper comparison](stage5-results/paper_table4_comparison.csv).



Run the PowerShell commands from the project root, where this README is located. The reference run uses Windows, an RTX 3060 Laptop GPU, CUDA 12.4, and 16 kHz mono evaluation audio. The submission includes the formal plan, locked protocol, saved scores, derived tables, and numerical error-case evidence. Obtain the course data and pretrained codec and metric weights separately.

<a id="data-assets"></a>

### 1. Data and pretrained assets

Download the course archive from the link in the assignment PDF through Blackboard or the course distribution channel. Verify the archive before extracting it.

```powershell
Get-FileHash final_proj_wsj0.zip -Algorithm SHA256
Expand-Archive -LiteralPath final_proj_wsj0.zip -DestinationPath final_proj_wsj0
```

The archive used here has SHA-256 `4667f75441fb4e942d7586a6b1a9f8080af884ed9595de94a6f6381d46106807`. The expected data root is `final_proj_wsj0/wsj0`, containing `si_tr_s`, `si_dt_05`, and `si_et_05`. The archive's validation duration and some corpus metadata differ from the description in Wang et al. The report identifies the actual course archive and its observed split counts.

| Asset | Expected path or filename | Upstream source |
|---|---|---|
| EnCodec code | `encodec-main/encodec-main/encodec/` | [Meta EnCodec](https://github.com/facebookresearch/encodec) |
| FACodec V1 code | `Amphion/models/codec/ns3_codec/` | [Amphion codec implementation](https://github.com/open-mmlab/Amphion/tree/main/models/codec/ns3_codec) |
| EnCodec weight | `weights/encodec_24khz-d7cc33bc.th` | [Meta checkpoint](https://dl.fbaipublicfiles.com/encodec/v0/encodec_24khz-d7cc33bc.th) |
| FACodec encoder and decoder | `weights/ns3_facodec_encoder.bin`, `weights/ns3_facodec_decoder.bin` | [Amphion NaturalSpeech 3 checkpoint files](https://huggingface.co/Amphion/naturalspeech3_facodec/tree/main) |
| DNSMOS P.835 | `weights/sig_bak_ovr.onnx` | [Microsoft DNS Challenge weights](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS/DNSMOS) |

Use the project-bundled source snapshots when available. The Amphion snapshot defers the V2-only `melspec` import until the V2 constructor so that the V1 runtime can load without V2's optional dependencies. The EnCodec checkpoint is the 24 kHz mono model at 6 kb/s. Use a matching V1 encoder and decoder for FACodec. The implementation only needs the regular P.835 ONNX model for `SIG`, `BAK`, and `OVRL`.

Verify downloaded weights with `Get-FileHash weights/* -Algorithm SHA256`. The formal run used these SHA-256 values.

```text
d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf  encodec_24khz-d7cc33bc.th
c8fa7b8d79ccd915e6c3b19cd3c9d5f4cba3fbeb794a2e598d7e31db8efee47e  ns3_facodec_encoder.bin
4b8f2c9a691385c1a61542585116f52263a029758dcb4a3a955ff2c190afd536  ns3_facodec_decoder.bin
269fbebdb513aa23cddfbb593542ecc540284a91849ac50516870e1ac78f6edd  sig_bak_ovr.onnx
```

<a id="environments"></a>

### 2. Environments

### CUDA model and codec environment

Use 64-bit Python 3.12. Create the environment if it is absent. The versions below match the formal run.

```powershell
py -3.12 -m venv .venv-cu124
$gpu = '.\.venv-cu124\Scripts\python.exe'
& $gpu -m pip install torch==2.6.0+cu124 torchaudio==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
& $gpu -m pip install numpy==2.3.5 einops==0.8.1 librosa==0.11.0
& $gpu -m pip check
& $gpu -c "import torch, torchaudio; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.__version__, torchaudio.__version__); print(torch.arange(8,device='cuda').square().sum().item())"
```

The official wheel procedure is documented in the [PyTorch version guide](https://docs.pytorch.org/get-started/previous-versions/). On the original computer, `stage4_gpu_download.py` resumed the large Windows wheel download and verified the official SHA-256 digests.

### CPU metric environment

The recorded scoring interpreter is Anaconda Python 3.9 with NumPy 1.21.5 and SciPy 1.9.1. Install the three pinned metric dependencies if they are absent. For a fresh Python 3.9 environment, install the NumPy and SciPy versions as well.

```powershell
$metricsRoot = 'D:\anaconda' # Change to the root of your Python 3.9 environment.
$metric = Join-Path $metricsRoot 'python.exe'
$env:PATH = "$metricsRoot;$metricsRoot\Library\bin;$metricsRoot\Scripts;$env:PATH"
& $metric -m pip install --target .stage2-py39 pystoi==0.4.1 onnxruntime==1.19.2
$env:PYTHONPATH = (Resolve-Path .stage2-py39).Path
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
```

Install `pesq==0.0.4` into the same environment. On Windows the recorded run used the [Conda-Forge Python 3.9 build](https://conda.anaconda.org/conda-forge/win-64/pesq-0.0.4-py39h4b0a98a_5.conda) with SHA-256 `6396eae3937308aa3f24329a9a82313dd54c2772a19a7e75be8566970cb4f310`. If a local C compiler is installed, `& $metric -m pip install --target .stage2-py39 pesq==0.0.4` is another installation route. To use the recorded binary, unpack its inner `pkg-*.tar.zst` and copy the packaged `Lib/site-packages` contents.

```powershell
New-Item -ItemType Directory -Force .stage2-conda/pesq, .stage2-py39 | Out-Null
# Place the verified .conda package in .stage2-conda first.
$package = '.stage2-conda/pesq-0.0.4-py39h4b0a98a_5.conda'
$inner = tar -tf $package | Where-Object { $_ -like 'pkg-*' }
tar -xf $package -C .stage2-conda $inner
tar -xf ".stage2-conda/$inner" -C .stage2-conda/pesq
Copy-Item .stage2-conda/pesq/Lib/site-packages/* .stage2-py39 -Recurse -Force
& $metric -c "import numpy,scipy,pystoi,pesq,onnxruntime; print(numpy.__version__,scipy.__version__,onnxruntime.__version__)"
```

<a id="training"></a>

### 3. Manifests and fresh training

Generate the manifests from the extracted course archive. The verified split counts are 12,776 train, 1,206 validation, and 651 test. A fresh run reuses the archived audio/crop plan and configuration so both codecs process the same waveforms.

```powershell
& $gpu stage2_data.py --data final_proj_wsj0/wsj0 --output manifests
$run = 'stage4-replay'
New-Item -ItemType Directory -Force $run | Out-Null
foreach ($file in 'settings.json','validation-plan.json') {
    Copy-Item -LiteralPath "stage4-final/$file" -Destination $run
}
& $gpu -c "from pathlib import Path; from stage4_train import audio_plan, write_json; write_json(Path('stage4-replay/audio-plan.json'), audio_plan(Path('manifests'), 12776, 96))"
foreach ($codec in 'encodec','facodec') {
    & $gpu stage4_train.py train --run $run --codec $codec --device cuda --stop-after 1597
    if ($LASTEXITCODE) { throw "Training failed for $codec" }
    & $gpu stage4_train.py train --run $run --codec $codec --device cuda
    if ($LASTEXITCODE) { throw "Resume failed for $codec" }
}
```

Each run creates a token cache, per-step `train.jsonl`, four model snapshots, and an atomically updated `latest.pt` containing model and optimizer states. Restart the second command with the same plan, settings, and run directory to resume from the latest committed step.

<a id="evaluation"></a>

### 4. Validation, inference, and scoring

On a new run, render and score validation before locking test. The validation scorer chooses a shared decoding strategy and scoring duration. The test renderer then uses the protocol's exact cut samples. The fresh budget-derived subset can vary with hardware timing. Use the archived protocol and archived matching checkpoints for the exact published 223-utterance test.

```powershell
foreach ($codec in 'encodec','facodec') {
    & $gpu stage4_render.py validation --run $run --codec $codec --device cuda --codec-device cuda
    if ($LASTEXITCODE) { throw "Validation rendering failed for $codec" }
}
& $metric stage4_score.py validation --run $run --workers 6
if ($LASTEXITCODE) { throw 'Validation scoring failed' }
& $gpu stage4_render.py lock-test --run $run
if ($LASTEXITCODE) { throw 'Test protocol lock failed' }
foreach ($codec in 'encodec','facodec') {
    & $gpu stage4_render.py test --run $run --codec $codec --device cuda --codec-device cuda
    if ($LASTEXITCODE) { throw "Test rendering failed for $codec" }
}
& $metric stage4_score.py test --run $run --workers 6
```

The WAVs for each utterance contain the reference, Transformer, repeat-last-frame, and true-token reconstruction. Scoring writes paired summaries and per-utterance audio hashes to `test-scores.json`. With access to the original workspace, the same test render commands with `--run stage4-final` accept existing renders and regenerate missing WAVs from the matching checkpoints. The repository includes the locked test protocol and score logs for audit. A fresh end-to-end run builds its own checkpoints and locks its test set using measured timing.

<a id="audit"></a>

### 5. Clean-directory smoke test and formal table audit

Expand the compressed archives before formal table verification. From the repository root, run:

```powershell
& $gpu -c "import gzip; from pathlib import Path; [(p.with_suffix('')).write_bytes(gzip.decompress(p.read_bytes())) for d in ('stage4-final','stage5-results') for p in Path(d).glob('*.gz')]"
```

After extracting the ZIP to a new directory, set `$data` to the external `wsj0` root and `$weights` to the directory of verified pretrained files. The smoke run trains on two short crops and evaluates two held-out utterances per codec, including the two controls. Pass the actual paths of the configured Python interpreters from Section 2. The smoke model runs on CPU even when invoked from the CUDA environment.

```powershell
$data = 'C:\path\to\final_proj_wsj0\wsj0'
$weights = 'C:\path\to\weights'
& $gpu stage2_data.py --data $data --output manifests
if ($LASTEXITCODE) { throw 'Manifest generation failed' }
foreach ($codec in 'encodec','facodec') {
    & $gpu stage3_run.py --codec $codec --data $data --weights $weights --output "clean-smoke/$codec"
    if ($LASTEXITCODE) { throw "Smoke run failed for $codec" }
}
& $metric stage3_score.py --run clean-smoke --weights $weights
if ($LASTEXITCODE) { throw 'Smoke scoring failed' }
& $gpu verify_results.py
```

`verify_results.py` recomputes the formal six-row table from the saved per-utterance JSON and checks the protocol and log digests. It requires neither model weights nor audio. The expected main result is 223 utterances per codec and method and 1,338 detailed rows.

The original workspace can regenerate every analysis artifact with `& $metric stage5_analyze.py`. That analysis also reads the full archived validation and test WAV sets. The ZIP includes the saved tables and numerical error evidence.

<a id="sources"></a>

### Sources and AI assistance

- Model and evaluation reference: [Wang, Yang, and Wang, 2026](https://doi.org/10.1016/j.csl.2025.101892), especially Section 5.2 and Table 4. The report identifies differences in forecast horizon, scoring, and archive provenance.
- Code and checkpoints: Meta EnCodec, Amphion NaturalSpeech 3 FACodec, and Microsoft DNS Challenge, linked above. The metric implementations are [pystoi](https://pypi.org/project/pystoi/0.4.1/), [pesq](https://pypi.org/project/pesq/0.0.4/), and the [Microsoft DNSMOS scorer and ONNX weights](https://github.com/microsoft/DNS-Challenge/blob/master/DNSMOS/dnsmos_local.py). Bibliographic references appear in the report.
- OpenAI Codex assisted with reading the assignment and reference paper, planning, Python coding and debugging, CPU and CUDA setup, running and verifying experiments, analysis, drafting the report and README, and the submission audit. Codex also drafted the design remarks at the student's request using the completed experiments. Project scores come from saved runs. Published values are attributed to Table 4.
