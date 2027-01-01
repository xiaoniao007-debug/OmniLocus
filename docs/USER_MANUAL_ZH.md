# OmniLocus 用户使用手册 (v1.0.0)

**OmniLocus**（MIT 许可证）是一款面向原核生物基因组及宏基因组组装基因组（MAGs）的统一、高通量 C++20/OpenMP 功能基因座检测引擎。该引擎基于单一的两阶段 SIMD/GPU 加速 profile HMM 扫描内核（`libhmmer`/`libeasel`），结合基于必要集的严格无损两阶段剪枝与 `.olhmm` 二进制缓存，原生支持 antiSMASH、gutSMASH、DefenseFinder 与 MacSyFinder 规则语法。

---

## 目录

1. [系统概述与支持的 7 大功能基因系统](#1-系统概述与支持的-7-大功能基因系统)
2. [安装与编译指南](#2-安装与编译指南)
3. [模型与数据库配置](#3-模型与数据库配置)
4. [完整命令行参数参考表](#4-完整命令行参数参考表)
5. [端到端实用工作流示例](#5-端到端实用工作流示例)
6. [输出文件与数据结构规范](#6-输出文件与数据结构规范)
7. [性能调优、硬件配置建议与故障排查](#7-性能调优硬件配置建议与故障排查)

---

## 1. 系统概述与支持的 7 大功能基因系统

### 1.1 核心架构概览

OmniLocus 将 7 类原核生物功能基因座检测系统整合至单一可执行文件中，运行流程包含四个阶段：

1. **多格式输入与 ORF 预测**：支持单文件或目录级批量输入，兼容核酸 FASTA（`.fna`、`.fa`、`.fasta`，支持 `.gz` 压缩）、GenBank（`.gbk`、`.gbff`，支持 `.gz`）以及预计算蛋白质 FASTA（`.faa`，支持 `.gz`）。当输入为未配对蛋白文件的核酸 FASTA 时，程序自动按 contig 并行调用 Prodigal 预测 ORF。
2. **基于必要集的严格无损两阶段剪枝**：启动时自动解析各系统规则语法，将 HMM 模型划分为**锚点模型集（一级必要集）**与**延迟模型集（二级集合）**。对于不含锚点命中信号的 contig，直接跳过二级模型扫描，在不改变任何规则判定结果的前提下显著减少计算量。
3. **两阶段 SIMD / 可选 CUDA 预过滤 + 精确 HMMER3 验证**：第一阶段执行多架构向量化 MSV 预过滤（x86-64 AVX-512、AVX2、SSE2；ARM64 NEON；通用标量回退；以及可选 NVIDIA CUDA GPU 后端）；通过预过滤的候选序列对进入精确的 `libhmmer` Viterbi、Forward 与结构域包络打分。
4. **原生规则判定与标准化输出**：原生执行 antiSMASH/gutSMASH 布尔簇规则（含 antiSMASH 动态规则）及 MacSyFinder/DefenseFinder XML 系统模型，输出标准 TSV、GFF3、JSONL、GenBank 区域文件以及兼容上游工具的表格文件。

### 1.2 内置支持的 7 大功能基因系统

| 系统 ID | 功能领域 | 规则语法 | 默认模式（`--strictness`） | 默认覆盖度 | 默认 i-Evalue | 规则 / 模型数 | HMM 数量 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `antismash` | 次级代谢生物合成基因簇（antiSMASH 8） | antiSMASH | `relaxed` | — | — | 97 条规则 | 363 |
| `gutsmash` | 肠道初级代谢基因簇（gutSMASH） | gutSMASH | `relaxed` | — | — | 74 条规则 | 369 |
| `defensefinder` | 抗噬菌体防御系统（DefenseFinder 主库） | DefenseFinder | `DefenseFinder` | `0.4` | `0.001` | 486 个模型 | 1,040 |
| `defensefinder_rm` | 限制-修饰防御系统（DefenseFinder RM） | DefenseFinder | `RM` | `0.4` | `0.001` | 24 个模型 | 120 |
| `txsscan` | 细菌分泌系统 T1SS–T9SS（TXSScan diderm） | MacSyFinder | `bacteria/diderm` | `0.5` | `0.001` | 17 个模型 | 181 |
| `conjscan` | 接合转移 / T4SS 动员系统（CONJScan） | MacSyFinder | `Chromosome` | `0.5` | `0.001` | 17 个模型 | 125 |
| `casfinder` | CRISPR-Cas 适应性免疫系统（CasFinder） | MacSyFinder | `all` | `0.5` | `0.001` | 44 个模型 | 525 |

**快捷系统别名**（通过 `--systems` 指定）：
- `all`：`antismash,gutsmash,defensefinder,defensefinder_rm,txsscan,conjscan,casfinder`
- `defense`：`defensefinder,defensefinder_rm,casfinder`
- `metabolism`：`antismash,gutsmash`

**自定义 MacSyFinder 模型支持**：任何符合标准目录结构（包含 `definitions/` XML 定义与 `profiles/` `.hmm` 文件）的第三方或自建 MacSyFinder 模型包，均可通过 `--custom-macsy <dir>` 动态注册并运行（参见 [工作流 5.7](#57-扩展自定义-hmmer-规则的三种方式)）。

---

## 2. 安装与编译指南

### 2.1 编译与运行依赖

- **C++20 编译器**：支持 OpenMP 的 GCC（`g++ >= 11`）或 Clang（`clang++ >= 14`）。
- **CMake**：`cmake >= 3.16`。
- **zlib 开发库**：Ubuntu/Debian 安装 `zlib1g-dev`，RHEL/CentOS 安装 `zlib-devel`，macOS 使用系统 SDK。
- **HMMER3（`libhmmer` + `libeasel`）**：头文件（`hmmer.h`、`easel.h`）与库文件（`libhmmer`、`libeasel`），支持三种定位方式：
  1. `-DHMMER_PREFIX=/path/to/hmmer_install`（HMMER3 源码编译安装前缀）；
  2. `-DPYHMMER_LIBS_DIR=/path/to/pyhmmer.libs`（若当前 `python3` 环境已安装 `pyhmmer`，CMake 将自动探测）；
  3. 系统、Homebrew 或 Conda 默认库搜索路径。
- **Prodigal**（可选运行依赖）：仅在直接扫描核酸 FASTA 且未提供 `--proteins` / `--proteins-dir` 时需要。

### 2.2 Linux x86-64 编译（AVX-512 / AVX2 / SSE2）

OmniLocus 在运行时通过 `--simd auto` 自动检测主机指令集并分派至 AVX-512、AVX2、SSE2 或标量 MSV 内核。

```bash
# 1. 安装基础编译工具（以 Ubuntu/Debian 为例）
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake g++ zlib1g-dev prodigal

# 2. 若未使用 pyhmmer，可从源码编译 HMMER 3.4 静态库
curl -fsSL https://eddylab.org/software/hmmer/hmmer-3.4.tar.gz -o hmmer-3.4.tar.gz
tar -xzf hmmer-3.4.tar.gz && cd hmmer-3.4
./configure --prefix=/opt/hmmer && make -j"$(nproc)" && sudo make install
sudo mkdir -p /opt/hmmer/include/hmmer /opt/hmmer/include/easel /opt/hmmer/lib
sudo cp src/*.h /opt/hmmer/include/hmmer/
sudo cp easel/*.h /opt/hmmer/include/easel/
sudo cp src/libhmmer.a easel/libeasel.a /opt/hmmer/lib/
cd ..

# 3. 配置并编译 OmniLocus
cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DHMMER_PREFIX=/opt/hmmer
cmake --build build -j"$(nproc)"

# 4. 运行 10 项 CTest 单元测试套件验证
ctest --test-dir build --output-on-failure

# 5. 可选：安装至 /usr/local/bin/omnilocus
sudo cmake --install build
```

> **提示**：若当前 Conda 或 Python 环境中已安装 `pyhmmer`，可省略 `-DHMMER_PREFIX=/opt/hmmer`，`CMakeLists.txt` 会自动检测 `pyhmmer.libs`。

### 2.3 macOS Apple Silicon 编译（ARM64 NEON）

在 Apple Silicon（M1/M2/M3/M4）上，OmniLocus 自动启用 16 路 ARM64 NEON MSV 预过滤内核，并在 Clang 下自动附加 `-Wno-register` 以兼容 Easel 的 `esl_neon.h`。请先通过 Homebrew 安装 `libomp`：

```bash
brew install cmake libomp prodigal

cmake -B build -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include" \
  -DOpenMP_CXX_LIB_NAMES="omp" \
  -DOpenMP_omp_LIBRARY="/opt/homebrew/opt/libomp/lib/libomp.dylib" \
  -DHMMER_PREFIX=/path/to/hmmer_install
cmake --build build -j"$(sysctl -n hw.ncpu)"
ctest --test-dir build --output-on-failure
```

### 2.4 可选 NVIDIA CUDA GPU 编译（Linux x86-64）

若主机配备 NVIDIA GPU 并已安装 CUDA Toolkit（`nvcc`），可在 CMake 配置时开启 `-DENABLE_CUDA=ON`（该选项将自动定义编译宏 `OMNILOCUS_ENABLE_CUDA=1` 并编译 `src/prefilter_cuda.cu`）：

```bash
cmake -B build_cuda -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_CUDA=ON \
  -DHMMER_PREFIX=/opt/hmmer
cmake --build build_cuda -j"$(nproc)"
ctest --test-dir build_cuda --output-on-failure
```

### 2.5 Docker 容器化部署

仓库根目录提供了可复现的多阶段 Ubuntu 22.04 `Dockerfile`（内置 HMMER 3.4 静态库编译、OmniLocus 编译、10 项单元测试验证及 Prodigal 运行环境）：

```bash
# 构建镜像
docker build -t omnilocus:1.0.0 .

# 查看帮助信息
docker run --rm omnilocus:1.0.0 --help

# 挂载本地数据目录与模型目录运行
docker run --rm \
  -v "$PWD:/work" \
  -v "$HOME/.local/share/omnilocus/models:/models:ro" \
  -e OMNILOCUS_MODELS=/models \
  omnilocus:1.0.0 -i /work/genome.fna.gz -o /work/out --systems defensefinder -t 8
```

### 2.6 运行 10 项 CTest 单元测试套件

执行 `ctest --test-dir build --output-on-failure` 将依次运行以下 10 个测试套件并校验全部通过：

| 测试套件名称 | 验证范围 |
| :--- | :--- |
| `test_simd_msv` | 当前向量指令集 SIMD MSV 内核与标量参考实现的一致性 |
| `test_rule_engine` | antiSMASH/gutSMASH 规则判定、阈值过滤与基因簇合并逻辑 |
| `test_io_and_regression` | FASTA/GenBank/FAA 读取、gzip 解压及输出格式回归测试 |
| `test_macsyfinder` | MacSyFinder/DefenseFinder XML 解析、可替换基因与系统组装 |
| `test_cli_config` | 命令行参数解析、系统别名展开与分系统覆盖规则 |
| `test_edge_io_cli` | 异常输入文件、缺失路径、非法数值区间等边界错误处理 |
| `test_edge_scanner` | 空 contig、短序列及两级扫描器边界条件 |
| `test_edge_rules` | 环状基因组跨原点基因座、退化规则及重叠边界处理 |
| `test_backend_config` | 计算后端（`cpu`、`cuda`、`auto`）及 GPU 参数合法性校验 |
| `test_features` | 流式批处理分块、`.olhmm` 缓存、自定义 MacSyFinder 与区域注释 |

---

## 3. 模型与数据库配置

OmniLocus 基于 **MIT 许可证**以独立计算引擎形式分发，**不二次打包分发** antiSMASH、gutSMASH、DefenseFinder 或 MacSyFinder 的第三方规则与 HMM 模型库。请按对应上游协议获取官方模型，并通过环境变量、默认目录布局或 `--data-<sys>` 参数指定路径。

### 3.1 使用模型配置辅助脚本

```bash
# 查看各上游模型的官方获取与配置说明
bash scripts/setup_models.sh --help

# 自动获取 gutSMASH 规则与 MacSyFinder 模型包（TXSScan、CONJScan、CasFinder、DefenseFinder）
bash scripts/setup_models.sh --models-dir ~/.local/share/omnilocus/models \
  --install-gutsmash --install-macsy

# 输出可直接写入 ~/.bashrc 或 ~/.zshrc 的环境变量配置
bash scripts/setup_models.sh --models-dir ~/.local/share/omnilocus/models --print-env
```

### 3.2 默认目录布局与环境变量

OmniLocus 默认在 `$OMNILOCUS_MODELS`（缺省为 `~/.local/share/omnilocus/models`）下查找各系统模型：

```text
~/.local/share/omnilocus/models/
├── antismash/
│   └── hmm_detection/          # antiSMASH 8 规则与 HMM（或通过 $OMNILOCUS_DB 指定）
├── gutsmash/
│   └── gut_hmm_detection/      # gutSMASH 规则与 HMM
├── defense-finder-models/      # DefenseFinder 与 RM（或通过 $OMNILOCUS_DEFENSEFINDER_MODELS 指定）
└── macsy/
    ├── TXSScan/                # definitions/ + profiles/
    ├── CONJScan/               # definitions/ + profiles/
    └── CasFinder/              # definitions/ + profiles/
```

支持的环境变量一览：

| 环境变量 | 用途说明 | 默认值 |
| :--- | :--- | :--- |
| `OMNILOCUS_MODELS` | 所有模型包的根目录 | `~/.local/share/omnilocus/models` |
| `OMNILOCUS_DB` | `antismash` 模型目录（`hmm_detection`） | `$OMNILOCUS_MODELS/antismash/hmm_detection` |
| `OMNILOCUS_DEFENSEFINDER_MODELS` | `defensefinder` 与 `defensefinder_rm` 模型目录 | `$OMNILOCUS_MODELS/defense-finder-models` |
| `OMNILOCUS_PRODIGAL` | `prodigal` 可执行文件路径 | `prodigal`（从 `PATH` 查找） |
| `OMNILOCUS_SMCOGS_DB` | smCOGs `.hmm` 数据库路径 | *（未设置，按需用 `--smcogs-db` 指定）* |
| `OMNILOCUS_RESFAM_DB` | ResFams `.hmm` 数据库路径 | *（未设置，按需用 `--resfam-db` 指定）* |
| `OMNILOCUS_CACHE` | `.olhmm` 二进制 HMM 缓存目录 | `~/.cache/omnilocus` |

**模型路径优先级**：
`--data-<sys> <dir>` > `--data <dir>`（仅单系统模式） > 环境变量（`OMNILOCUS_DB` / `OMNILOCUS_DEFENSEFINDER_MODELS` / `OMNILOCUS_MODELS`） > `~/.local/share/omnilocus/models`。

随时运行以下命令检查各系统模型就绪状态（`READY` 或 `MISSING`）：

```bash
omnilocus --list-systems
```

### 3.3 二进制 `.olhmm` 缓存机制

每次运行若重新解析文本格式的 HMMER3 模型库会引入启动开销。OmniLocus 首次加载后会自动将各系统的 HMM 索引序列化为二进制 `.olhmm` 缓存文件，默认保存在 `~/.cache/omnilocus`（可通过 `--cache-dir <dir>` 或 `$OMNILOCUS_CACHE` 修改）。

- 后续运行将直接命中二进制缓存（标准输出显示 `HMMLoad(CACHE)`，`run_metadata.json` 中 `"cache_hit": true`）。
- 在只读文件系统或临时排查场景下，可通过 `--no-cache` 禁用缓存。
- 在高性能计算（HPC）集群中，建议将 `--cache-dir` 指向节点本地高速临时盘（如 `/tmp/omnilocus_cache`）或可写共享缓存目录。

---

## 4. 完整命令行参数参考表

下表所列全部参数均逐一核对自 `src/main.cpp` 与 `src/system_registry.cpp`（OmniLocus v1.0.0），无虚构或遗漏参数。

### 4.1 系统选择与查询

| 参数 | 取值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `-h`, `--help` | — | — | 打印命令行帮助信息并以退出码 `0` 退出。 |
| `--list-systems` | — | — | 列出所有已注册系统（包含通过 `--custom-macsy` 注册的自定义包）、默认模式及模型就绪状态（`READY`/`MISSING`），随后退出。 |
| `--systems` | `<list>` | `antismash` | 逗号分隔的系统 ID（`antismash`、`gutsmash`、`defensefinder`、`defensefinder_rm`、`txsscan`、`conjscan`、`casfinder`）或别名（`all`、`defense`、`metabolism`），自动去重。 |
| `--system` | `<id>` | `antismash` | `--systems <id>` 的同义参数；同时兼容旧版 `macsyfinder` 写法（映射至 `txsscan`，默认覆盖度 `0.5`，可配合 `--data` 与 `--strictness` 使用）。 |

### 4.2 输入、流式批处理与输出目录

| 参数 | 取值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `-i`, `--input` | `<file>` | *（无）* | 单个输入基因组，支持核酸 FASTA（`.fna`/`.fa`/`.fasta`，明文或 `.gz`）或 GenBank（`.gbk`/`.gbff`，明文或 `.gz`）。 |
| `--proteins` | `<file.faa>` | *（无）* | 单个预计算 Prodigal 或 GenBank 蛋白质 FASTA（`.faa`，明文或 `.gz`）；可单独使用或与 `-i` 配对。 |
| `--input-dir` | `<dir>` | *（无）* | 批处理模式输入目录，包含若干 FASTA/GenBank 文件（明文或 `.gz`）。不可与 `-i`/`--proteins` 混用。 |
| `--proteins-dir` | `<dir>` | *（无）* | 批处理模式蛋白质目录，包含 `*.faa[.gz]` 文件；可单独运行（纯蛋白批处理）或与 `--input-dir` 按文件名主干自动配对。 |
| `--batch-chunk-size` | `<N>` | `32` | 批处理流式分块大小（范围 `0`–`1000000`；`0` 表示一次性载入全部基因组）。每块处理完毕后立即释放内存，使峰值内存保持 $O(1)$ 常数级。 |
| `-o`, `--output-dir` | `<dir>` | *（必填）* | 输出目录（不存在时自动创建，并校验可写权限）。写入 `run_metadata.json` 及各系统检测结果。 |

### 4.3 计算后端、线程与序列处理

| 参数 | 取值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `-t`, `--cpus` | `<N>` | `8` | OpenMP CPU 线程数（正整数 `> 0`）。 |
| `--simd` | `<level>` | `auto` | 指定 SIMD 预过滤指令集：`auto`、`avx512`、`avx2`、`sse2`、`neon` 或 `scalar`。 |
| `--backend` | `<mode>` | `cpu` | 计算后端：`cpu`、`cuda` 或 `auto`。在 `auto` 模式下，预估 CDS 数 `< 20,000` 时直接走 CPU SIMD 以避免 GPU 传输开销；更大规模时若编译并检测到可用 GPU 则启用 CUDA，否则平滑回退至 CPU SIMD。 |
| `--gpu-id` | `<N>` | `0` | 使用 `--backend cuda` 或 `--backend auto` 时的 CUDA 设备编号（`>= 0`）。 |
| `--gpu-mem-mb` | `<M>` | `2048` | GPU 显存预算，单位 MB（范围 `64`–`262144`）。 |
| `--no-gpu-viterbi` | — | *（开启）* | 关闭 GPU 上的第二阶段 Viterbi 预过滤（仅在 GPU 上运行 MSV 预过滤）。 |
| `--prodigal` | `<path>` | `prodigal` | 指定 `prodigal` 可执行文件路径（覆盖 `$OMNILOCUS_PRODIGAL`）。 |
| `--minlength` | `<bp>` | `1000` | 核酸 FASTA/GenBank 输入的最小 contig 长度阈值（`>= 0` bp）。默认跳过短于 `1,000` bp 的 contig（与 antiSMASH 默认 `1 kb` 阈值一致）；对于高度碎片化的 MAGs，若需在 `< 1 kb` 短 contig 上与官方 MacSyFinder/DefenseFinder 行为完全对齐，可显式设置 `--minlength 0`。 |
| `--circular` | — | `false` | 将所有输入 contig 视为环状复制子（启用跨原点基因簇检测）。 |

### 4.4 分系统阈值、模型路径与自定义 MacSyFinder

| 参数 | 取值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--models-root` | `<dir>` | `~/.local/share/omnilocus/models` | 覆盖默认模型根目录（覆盖 `$OMNILOCUS_MODELS`）。 |
| `--data` | `<dir>` | *（系统默认）* | 覆盖模型/规则目录（仅在单系统模式下生效）。 |
| `--data-<sys>` | `<dir>` | *（系统默认）* | 覆盖指定系统 `<sys>` 的模型/规则目录（例如 `--data-antismash`、`--data-casfinder`）。 |
| `--strictness` | `<mode>` | *（系统默认）* | 全局严格度设置（antiSMASH/gutSMASH 支持 `relaxed`、`strict`、`loose`）或 MacSyFinder/DefenseFinder 子目录过滤（单系统模式）。 |
| `--strictness-<sys>` | `<mode>` | *（系统默认）* | 覆盖指定系统 `<sys>` 的严格度或子目录过滤（例如 `--strictness-txsscan bacteria/monoderm`、`--strictness-antismash strict`）。 |
| `--coverage` | `<float>` | *（系统默认）* | MacSyFinder/DefenseFinder 全局最小 HMM 覆盖度（范围 `[0.0, 1.0]`）。 |
| `--coverage-<sys>` | `<float>` | *（系统默认）* | 覆盖指定系统 `<sys>` 的最小 HMM 覆盖度（范围 `[0.0, 1.0]`）。 |
| `--i-evalue` | `<float>` | `0.001` | MacSyFinder/DefenseFinder 结构域最大独立 E-value（`>= 0.0`）。 |
| `--no-cut-ga` | — | `false` | 在 MacSyFinder/DefenseFinder 模式下禁用 `--cut_ga` 阈值（回退为 `-E 0.1`）。 |
| `--custom-macsy` | `<dir>` | *（无）* | 动态注册并运行自定义 MacSyFinder 模型目录（需包含 `definitions/` 与 `profiles/`）。 |
| `--custom-macsy-name` | `<id>` | `custom_macsy` | 为 `--custom-macsy` 指定系统 ID（不可与 7 个内置系统 ID 重名）。 |
| `--custom-macsy-subdir` | `<s>` | `all` | 指定 `--custom-macsy` 下 `definitions/` 的子目录过滤（默认 `all` 加载全部 XML）。 |

### 4.5 区域功能注释、缓存与输出格式

| 参数 | 取值 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `--annotate-smcogs` | — | `false` | 使用 smCOGs 对检出区域内的 CDS 进行功能注释（写入 `region_annotations.tsv`；默认关闭且零开销）。 |
| `--annotate-resfam` | — | `false` | 使用 ResFams 对检出区域内的 CDS 进行抗性基因注释（写入 `region_annotations.tsv`；默认关闭且零开销）。 |
| `--smcogs-db` | `<file.hmm>` | `$OMNILOCUS_SMCOGS_DB` | smCOGs HMM 数据库文件路径。 |
| `--resfam-db` | `<file.hmm>` | `$OMNILOCUS_RESFAM_DB` | ResFams HMM 数据库文件路径。 |
| `--cache-dir` | `<dir>` | `~/.cache/omnilocus` | 二进制 `.olhmm` 缓存目录（覆盖 `$OMNILOCUS_CACHE`）。 |
| `--no-cache` | — | `false` | 禁用 `.olhmm` 二进制缓存读写。 |
| `--no-pruning` | — | `false` | 禁用两阶段锚点剪枝，在阶段 1 全量扫描所有活跃 HMM（用于消融与复现对比）。 |
| `--formats` | `<list>` | `tsv,gff3,jsonl` | 逗号分隔的输出格式列表，支持 `tsv`、`gff3`（或 `gff`）、`jsonl`（或 `json`）、`gbk`（或 `genbank`）、`defensefinder`（或 `df`）、`macsyfinder`（或 `msf`）。 |
| `--export-gbk` | — | `false` | 额外导出兼容 antiSMASH 的 `<contig>.regionNNN.gbk` 文件（需提供核酸输入；纯蛋白模式下自动跳过）。 |

---

## 5. 端到端实用工作流示例

### 5.1 单个细菌基因组次级代谢 BGC 扫描

对单个压缩细菌基因组执行 antiSMASH 8 BGC 检测，同时导出 GenBank 区域文件与 smCOGs 注释：

```bash
omnilocus \
  -i ./genomes/streptomyces_coelicolor.fna.gz \
  -o ./results/scoe_bgc \
  --systems antismash \
  --strictness relaxed \
  --export-gbk \
  --annotate-smcogs \
  --smcogs-db /path/to/smcogs.hmm \
  -t 8
```

### 5.2 选择性多系统联合运行（防御系统与 CRISPR-Cas）

单次扫描同时运行 `defensefinder` 与 `casfinder`，并导出兼容 DefenseFinder 与 MacSyFinder 的表格：

```bash
omnilocus \
  -i ./genomes/escherichia_coli.gbff.gz \
  -o ./results/ecoli_defense \
  --systems defensefinder,casfinder \
  --formats tsv,gff3,jsonl,defensefinder,macsyfinder \
  -t 8
```

如需同时运行全部三类防御相关系统（`defensefinder`、`defensefinder_rm`、`casfinder`），可直接使用别名 `--systems defense`。

### 5.3 1,000–10,000 基因组大规模流式批处理（常数 $O(1)$ 内存）

在批处理模式下，OmniLocus 仅在启动时加载一次全部所选系统的 HMM 索引，随后以 `--batch-chunk-size 32` 按块流式处理基因组并在每块结束后立即释放 DNA/蛋白内存：

```bash
omnilocus \
  --input-dir ./cohort_10k_genomes \
  -o ./results/cohort_10k_all7 \
  --systems all \
  --batch-chunk-size 32 \
  --cache-dir /tmp/omnilocus_cache \
  --formats tsv,jsonl \
  -t 16
```

全部基因组的检出汇总将写入 `./results/cohort_10k_all7/batch_summary.tsv`，各基因组结果存放在对应子目录中，顶层目录生成全局 `run_metadata.json`。

### 5.4 碎片化 MAGs 与预计算 Prodigal `.faa.gz` 蛋白质扫描

对于已提前运行过 Prodigal（例如 `prodigal -p meta`）的大规模 MAG 数据集，可直接输入 `.faa.gz` 蛋白质目录以跳过 ORF 预测阶段：

```bash
# 纯蛋白批处理模式（适合已预计算蛋白组的 MAG 队列）
omnilocus \
  --proteins-dir ./mags_prodigal_faa \
  -o ./results/mags_all7 \
  --systems all \
  --batch-chunk-size 64 \
  -t 16

# 核酸与预计算蛋白配对模式（跳过 Prodigal，同时支持 --export-gbk 导出序列）
omnilocus \
  --input-dir ./mags_fna \
  --proteins-dir ./mags_prodigal_faa \
  -o ./results/mags_with_gbk \
  --systems antismash,gutsmash \
  --minlength 1000 \
  --export-gbk \
  -t 16
```

### 5.5 Apple Silicon 笔记本运行（macOS ARM64 NEON）

在 Apple Silicon（M1/M2/M3/M4）上，`--simd auto` 自动启用 ARM64 NEON 内核。建议将线程数设为性能核数量（例如 M1 Pro / M2 Pro / M3 Pro 使用 8 线程）：

```bash
omnilocus \
  --proteins-dir ./my_genomes_faa \
  -o ./results/mac_run \
  --systems all \
  --simd neon \
  --batch-chunk-size 16 \
  -t 8
```

### 5.6 可选 CUDA GPU 加速运行（Linux x86-64 + NVIDIA GPU）

使用 `-DENABLE_CUDA=ON` 编译后，对于大规模蛋白批次（`>= 20,000` 个 CDS），推荐使用 `--backend auto` 或显式指定 `--backend cuda`：

```bash
# 自动后端选择（>= 20,000 CDS 时使用 GPU，较小规模时走 CPU SIMD）
omnilocus \
  --proteins-dir ./large_cohort_faa \
  -o ./results/cuda_auto \
  --systems all \
  --backend auto \
  --gpu-id 0 \
  --gpu-mem-mb 4096 \
  -t 16

# 显式 CUDA 模式并仅在 GPU 执行 MSV 预过滤（关闭 GPU Viterbi）
omnilocus \
  --proteins-dir ./large_cohort_faa \
  -o ./results/cuda_msv \
  --systems defensefinder \
  --backend cuda \
  --gpu-id 0 \
  --no-gpu-viterbi \
  -t 16
```

### 5.7 扩展自定义 HMMER 规则的三种方式

OmniLocus 支持按需扩展自定义功能基因座规则，提供从零代码模型包到 C++ 自定义规则方言的三种途径。

#### 方式一：零代码集成自定义 MacSyFinder XML 与 HMM 模型（`--custom-macsy`）

按标准 MacSyFinder 模型包结构组织本地目录：

```text
my_custom_pack/
├── definitions/
│   └── my_system.xml
└── profiles/
    ├── GeneA.hmm
    └── GeneB.hmm
```

验证模型包识别状态后，即可单独运行或与内置系统联合运行：

```bash
# 1. 验证自定义模型包状态显示为 READY
omnilocus \
  --custom-macsy ./my_custom_pack \
  --custom-macsy-name my_operon \
  --list-systems

# 2. 与 antiSMASH、DefenseFinder 联合运行
omnilocus \
  --proteins ./genomes/sample.faa.gz \
  -o ./results/custom_and_builtin \
  --systems antismash,defensefinder \
  --custom-macsy ./my_custom_pack \
  --custom-macsy-name my_operon \
  --custom-macsy-subdir all \
  --coverage-my_operon 0.5 \
  --formats tsv,gff3,macsyfinder \
  -t 8
```

#### 方式二：新增或修改 antiSMASH / gutSMASH `.txt` 规则与 `.hmm` 模型（`--data-antismash` / `--data-gutsmash`）

无需重新编译即可扩展布尔簇检测规则：

1. 将官方 `hmm_detection/`（antiSMASH）或 `gut_hmm_detection/`（gutSMASH）目录复制至本地工作目录（例如 `./my_antismash_rules/`）。
2. 将自定义 `.hmm` 模型追加至 HMM 库（或放置于同级模型目录），并在 `hmmdetails.txt` 中登记对应的特征名称与比特分阈值。
3. 在 `cluster_rules/` 下新增或修改规则文本文件（如 `cluster_rules/my_cluster.txt`），使用标准 antiSMASH 规则语法（`CATEGORY`、`CUTOFF`、`NEIGHBOURHOOD`、`CONDITIONS`）。
4. 通过 `--data-antismash` 或 `--data-gutsmash` 指向修改后的目录运行：

```bash
omnilocus \
  -i ./genomes/sample.fna.gz \
  -o ./results/custom_bgc \
  --systems antismash \
  --data-antismash ./my_antismash_rules \
  --strictness relaxed \
  -t 8
```

#### 方式三：在 C++ 中实现新的 `IRuleLoader` 规则方言

若需支持 antiSMASH 与 MacSyFinder XML 之外的自定义规则语法，可继承 `include/omnilocus/rule_engine.hpp` 中的 `omnilocus::IRuleLoader` 抽象类并填充 `RuleDatabase`（包含 `rules`、`sigs`、`hmm_to_sigs`、`hmm_db_path` 与 `default_thresholds`）：

```cpp
#include "omnilocus/rule_engine.hpp"

class MyCustomRuleLoader final : public omnilocus::IRuleLoader {
public:
    bool load(const std::string& data_dir,
              const std::string& strictness,
              double cutoff_mult,
              double neigh_mult,
              omnilocus::RuleDatabase& out_db) const override {
        // 解析 data_dir 中的自定义规则，并填充 out_db.rules、
        // out_db.sigs、out_db.hmm_to_sigs 与 out_db.hmm_db_path。
        return true;
    }
};
```

将其传入 `RuleEngine::load(loader, data_dir, strictness)`（或在 `src/system_registry.cpp` 中注册新的 `SystemProfile`），即可自动复用基于必要集的严格无损两阶段剪枝、SIMD/CUDA 预过滤、`.olhmm` 缓存与全部标准化输出模块。

---

## 6. 输出文件与数据结构规范

### 6.1 输出目录结构

- **单基因组、单系统**：结果文件直接写入 `-o <out_dir>/`，同时生成 `run_metadata.json`。
- **单基因组、多系统**：生成 `<out_dir>/all_systems_summary.tsv`、`<out_dir>/run_metadata.json` 以及分系统子目录 `<out_dir>/<system_id>/`。
- **批处理、单系统**：生成 `<out_dir>/batch_summary.tsv`、`<out_dir>/run_metadata.json` 以及分基因组子目录 `<out_dir>/<genome_id>/`。
- **批处理、多系统**：生成 `<out_dir>/batch_summary.tsv`、`<out_dir>/run_metadata.json` 以及 `<out_dir>/<genome_id>/<system_id>/`。

### 6.2 `run_metadata.json`

每次运行结束后在 `<out_dir>/run_metadata.json` 记录完整运行元数据与分阶段耗时：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `version` | string | OmniLocus 版本号（如 `"1.0.0"`）。 |
| `mode` | string | 运行模式：`"SINGLE"` 或 `"BATCH"`。 |
| `backend_requested` | string | 用户请求的 `--backend` 值（`"cpu"`、`"cuda"` 或 `"auto"`）。 |
| `backend_active` | string | 实际执行的计算后端名称。 |
| `simd_active` | string | 实际启用的 CPU SIMD 预过滤内核名称。 |
| `threads` | integer | OpenMP 线程数（`-t`）。 |
| `cache_enabled` | boolean | 是否启用了 `.olhmm` 二进制缓存。 |
| `cache_dir` | string | 缓存目录路径（启用 `--no-cache` 时为空字符串）。 |
| `annotations` | object | 区域注释开关：`{"smcogs": bool, "resfam": bool}`。 |
| `num_genomes` | integer | 处理的基因组总数。 |
| `total_cds` | integer | 处理的 CDS 总数。 |
| `total_detected` | integer | 全部系统检出的基因座总数。 |
| `orf_time_s` | number | ORF 读取或 Prodigal 预测总耗时（秒）。 |
| `total_time_s` | number | 端到端总墙钟耗时（秒）。 |
| `systems` | array | 分系统统计数组，包含 `id`、`rules`、`total_hmms`、`tier1_hmms`、`total_cds`、`tier2_pairs`、`tier2_pct`、`detected`、`cache_hit`、`hmm_load_s`、`tier1_s`、`tier2_s`、`rules_s`、`write_s`、`annot_s`、`sys_total_s`。 |

### 6.3 汇总表（`batch_summary.tsv` 与 `all_systems_summary.tsv`）

- **`batch_summary.tsv`**（批处理模式）：`genome`、`system`、`contig`、`region_id`、`start`、`end`、`length`、`products`
- **`all_systems_summary.tsv`**（单基因组多系统模式）：`system`、`contig`、`region_id`、`start`、`end`、`length`、`products`

### 6.4 分系统 `regions.tsv`

默认输出格式（`tsv`）。坐标采用 0-based 半开区间（`[start, end)`）；对于环状 contig 上跨越原点的基因座，`length` 自动按跨原点真实长度计算。

| 列名 | 说明 |
| :--- | :--- |
| `contig` | Contig 或复制子名称。 |
| `region_id` | 该 contig 内 1-based 基因座编号（`region1`、`region2` 等）。 |
| `start` | 0-based 起始坐标（bp）。 |
| `end` | 0-based 结束坐标（不含，bp）。 |
| `length` | 区域长度（bp）。 |
| `products` | 逗号分隔的产物或系统类型标签列表。 |

### 6.5 分系统 `regions.gff3`

默认输出格式（`gff3`）。标准 9 列 GFF3 格式（头部为 `##gff-version 3`），使用 1-based 闭区间坐标（`start + 1` 至 `end`；跨原点环状区域终止坐标为 `contig_len + end`）：

```text
##gff-version 3
contig_1	omnilocus	region	12001	48500	.	+	.	ID=contig_1_region1;product=NRPS,T1PKS
```

### 6.6 分系统 `regions.jsonl`

默认输出格式（`jsonl`）。每行对应一个检出基因座的 JSON 对象：

```json
{"contig":"contig_1","region_id":"region1","start":12000,"end":48500,"products":["NRPS","T1PKS"]}
```

### 6.7 GenBank 区域文件（`<contig>.regionNNN.gbk`）

通过 `--export-gbk` 或 `--formats ...,gbk` 启用（需要核酸输入）。每个检出区域输出为独立的 GenBank 文件，包含：
- `LOCUS`、`DEFINITION`（附原始 `[start:end]` 坐标）与 `ACCESSION`；
- `region` 特征（`1..rlen`），包含 `/product="..."`、`/orig_start=`、`/orig_end=` 及可选 `/crosses_origin=true`；
- 区域内全部重叠 `CDS` 特征（含 `/locus_tag` 与 `/translation`）；
- `ORIGIN` 核酸序列（环状跨原点区域自动拼接）。

### 6.8 兼容 DefenseFinder 的 `defense_finder_systems.tsv`

通过 `--formats ...,defensefinder`（或 `df`）启用，字段定义如下：

| 列名 | 说明 |
| :--- | :--- |
| `sys_id` | 唯一系统编号（`<contig>_<subtype>_<index>`）。 |
| `type` | `subtype` 中首个 `_` 之前的系统家族前缀。 |
| `subtype` | 主检出产物/亚型名称。 |
| `activity` | 活性分类（`Defense`）。 |
| `sys_beg` | 区域内首个重叠 CDS 编号（无则为 `-`）。 |
| `sys_end` | 区域内末尾重叠 CDS 编号（无则为 `-`）。 |
| `protein_in_syst` | 逗号分隔的区域内 CDS 编号列表。 |
| `genes_count` | 区域内重叠 CDS 数量。 |
| `name_of_profiles_in_sys` | 逗号分隔的检出产物/模型名称列表。 |

### 6.9 兼容 MacSyFinder 的 `best_solution.tsv`

通过 `--formats ...,macsyfinder`（或 `msf`）启用。首行为 `# omnilocus MacSyFinder-compatible output`，随后为 MacSyFinder v2 标准的 22 列字段：

`replicon`、`hit_id`、`gene_name`、`hit_pos`、`model_fqn`、`sys_id`、`sys_loci`、`locus_num`、`sys_wholeness`、`sys_score`、`sys_occ`、`hit_gene_ref`、`hit_status`、`hit_seq_len`、`hit_i_eval`、`hit_score`、`hit_profile_cov`、`hit_seq_cov`、`hit_begin_match`、`hit_end_match`、`counterpart`、`used_in`。

### 6.10 可选区域注释表 `region_annotations.tsv`

启用 `--annotate-smcogs` 和/或 `--annotate-resfam` 时生成，记录每个检出区域内 CDS 在对应数据库中的最高分命中：

| 列名 | 说明 |
| :--- | :--- |
| `contig` | Contig 名称。 |
| `region_id` | 区域编号（`region1` 等）。 |
| `cds_id` | CDS 编号。 |
| `cds_start`, `cds_end`, `strand` | CDS 基因组起止坐标与链方向（`+` 或 `-`）。 |
| `db` | 注释数据库来源（`smcogs` 或 `resfam`）。 |
| `hmm_name`, `hmm_acc` | 命中的 HMM 名称与登录号（无则为 `-`）。 |
| `bitscore`, `evalue` | 序列 Forward 比特分与 E-value。 |
| `description` | 功能描述文本（无则为 `-`）。 |

---

## 7. 性能调优、硬件配置建议与故障排查

### 7.1 CPU 线程数推荐区间

- **单基因组扫描**：使用 `4` 至 `8` 线程即可充分并行化 Prodigal 与 HMM 扫描，避免过高线程带来的 OpenMP 调度开销。
- **大规模多基因组批处理（x86-64 服务器）**：推荐 `16` 至 `32` 线程。在双路 NUMA 服务器上超过 `32` 线程后，内存带宽与磁盘 I/O 往往成为主要瓶颈；若节点核心数超过 64 核，建议将样本分片并在各 NUMA 节点分别启动独立进程。
- **Apple Silicon 笔记本**：将 `-t` 设为性能核数量（例如 M1 Pro / M2 Pro / M3 Pro 设为 `8` 线程），避免能效核拖慢同步屏障。

### 7.2 CPU SIMD 与 CUDA GPU 选型建议

| 任务规模与硬件环境 | 推荐后端设置 | 原因说明 |
| :--- | :--- | :--- |
| 单基因组或中小批量（`< 20,000` 个 CDS） | `--backend cpu`（默认） | 避免 PCIe 数据拷贝与 CUDA 初始化开销，CPU AVX-512/AVX2/NEON 可在数秒内完成。 |
| 大规模蛋白批处理（`>= 20,000` 个 CDS）且具备 NVIDIA GPU | `--backend auto` 或 `--backend cuda` | GPU 吞吐优势在大型序列-模型矩阵中得以摊薄；`--backend auto` 在无 GPU 时自动回退至 CPU。 |
| 无 NVIDIA GPU 或编译时 `ENABLE_CUDA=OFF` | `--backend cpu` 或 `--backend auto` | 显式指定 `--backend cuda` 会在启动校验阶段直接报错并退出（退出码 `1`）。 |

### 7.3 使用 `--batch-chunk-size` 控制内存占用

流式批处理每次仅在内存中保留 `N` 个基因组的核酸与蛋白序列，而所有系统的 HMM 索引仅加载一次并跨块复用。
- **默认值（`--batch-chunk-size 32`）**：使峰值常驻内存（Peak RSS）随样本量保持 $O(1)$ 常数级（即使在 1,000–10,000 基因组规模下通常也可控制在约 1–2 GB 以内）。
- **内存受限的笔记本或容器（8–16 GB 内存）**：可按需下调至 `--batch-chunk-size 8` 或 `16`。
- **高内存服务器处理碎片化 MAGs**：设为 `32` 至 `64` 可在 I/O 效率与内存占用间取得平衡。
- **禁用分块（`--batch-chunk-size 0`）**：一次性载入全部基因组，仅建议用于小样本集。

### 7.4 短 Contig 过滤与确定性 MWIS 求解上限

- **最小 contig 长度过滤（`--minlength 1000`）**：核酸 FASTA 与 GenBank 输入默认忽略 `< 1,000` bp 的短 contig（与 antiSMASH 一致）。在包含大量 `< 1 kb` 短片段的碎片化 MAGs 上运行 MacSyFinder 或 DefenseFinder 系统时，传入 `--minlength 0`（或使用预计算 `--proteins` / `--proteins-dir`）可保留超短 contig 并与官方 MacSyFinder 行为对齐。
- **MacSyFinder/DefenseFinder 确定性 MWIS 回退上限**：为防止在高度密集的重复基因岛上出现指数级组合爆炸，`src/macsyfinder_loader.cpp` 内置三项确定性安全上限（触发时均会向 `stderr` 输出 `WARNING`）：
  - `MAX_EXACT_MWIS_K = 24`：重叠候选系统连通分量大小不超过 `24` 时采用精确分支定界最大权独立集（MWIS）求解；超过 `24` 时自动回退为确定性贪心策略。
  - `MAX_DFS_NODES = 200,000`：精确 MWIS 分支定界搜索节点预算上限为 `200,000`，达到上限时确定性返回当前最优解。
  - `nrc <= 12`：对于 `multi_loci` 模型，常规基因簇子集枚举在簇数不超过 `12` 时穷举全部子集（$2^{12} = 4,096$）；超过 `12` 时确定性回退为合并评估全部基因簇。

### 7.5 常见报错信息与退出码

OmniLocus 遵循标准 POSIX 退出码规范：
- **`0`**：运行成功（包括 `--help` 与 `--list-systems`）。
- **`1`**：参数解析、文件 I/O、模型加载、后端初始化或运行时错误（详细错误信息以 `ERROR:` 前缀输出至 `stderr`）。

| 常见报错信息 | 常见原因 | 解决方法 |
| :--- | :--- | :--- |
| `Must specify -o <out_dir> and either -i/--proteins (single) or --input-dir/--proteins-dir (batch).` | 缺少必填输出目录或输入源参数。 | 补充 `-o <dir>` 及单样本或批处理输入参数。 |
| `Cannot mix single-genome (-i/--proteins) with batch (--input-dir/--proteins-dir) options.` | 同时传入了单样本参数与批处理目录参数。 | 二选一使用，不可混用。 |
| `Unknown system '<name>'. Run --list-systems to see available systems.` | `--systems` 拼写错误或未注册该系统名。 | 运行 `omnilocus --list-systems` 核对准确的系统 ID。 |
| `Failed to load rules for '<sys>' from <dir>` / `Failed to load MacSyFinder models for '<sys>' from <dir>` | 对应模型库缺失或路径配置有误。 | 运行 `bash scripts/setup_models.sh --help`，检查 `OMNILOCUS_MODELS`/`OMNILOCUS_DB` 或使用 `--data-<sys> <dir>`。 |
| `CUDA backend requested (...), but this OmniLocus binary was compiled without CUDA support (ENABLE_CUDA=OFF).` | 在未开启 CUDA 编译的二进制文件上显式指定了 `--backend cuda`。 | 在配备 CUDA 的主机上使用 `-DENABLE_CUDA=ON` 重新编译，或改用 `--backend cpu` / `--backend auto`。 |
| `Custom MacSyFinder name '<id>' conflicts with a built-in system ID` | `--custom-macsy-name` 与 7 个内置系统 ID 冲突。 | 更换不重复的自定义系统名称。 |
| `Output directory is not writable: <dir>` | 输出目录无写入权限或容器卷为只读挂载。 | 更换可写输出路径，或检查 Docker `-v` 挂载权限。 |
| `WARNING: No contigs >= <N> bp found in <file>; producing 0-region output.` | 输入基因组中所有 contig 均短于 `--minlength` 阈值。 | 若需扫描较短宏基因组 contig，可适当降低 `--minlength`（如 `--minlength 500`）。 |
