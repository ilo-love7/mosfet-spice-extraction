# MOSFET I-V 仿真与 SPICE 参数提取

<p align="center">
  <a href="./README.md">English</a> · <b>简体中文</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/ngspice-46-1f6feb" alt="ngspice">
  <img src="https://img.shields.io/badge/model-Level--1%20Shichman--Hodges-2a9d8f" alt="model">
  <img src="https://img.shields.io/badge/validated-R%C2%B2%20%3E%200.999-4a8c5c" alt="accuracy">
  <img src="https://img.shields.io/badge/license-MIT-8a8f96" alt="license">
</p>

一个闭环研究：从带噪声的 I-V 数据里提取出来的 MOSFET 参数，到底能信几分。
流程是**仿真 → 加测量噪声 → 提取 V_th / K_P / λ → 与已知真值比对**，
并且顺带证明一件事：拟合得好，不等于模型对。

---

## 目录

- [为什么做这个](#为什么做这个)
- [做了什么](#做了什么)
- [安装](#安装)
- [快速开始](#快速开始)
- [结果](#结果)
- [仓库结构](#仓库结构)
- [局限](#局限)
- [参与贡献](#参与贡献)
- [许可证](#许可证)

---

## 为什么做这个

任何一条紧凑模型提取流程都会吐出参数。但很少有流程能告诉你这些参数离真值有多远——
因为在真实流片里，真值本来就不知道。

这个项目把环路闭上：先给器件设定**已知**参数，用 ngspice 仿真，
再把结果劣化成真实测量的样子，然后让提取器去恢复那些它从未被告知的值。
误差是被**测出来的**，不是被假设的。

真正有意思的不是"提取器能用"，而是**当模型形式本身不对时会发生什么**：
拟合依然漂亮（R² > 0.999），而 K_P 已经偏了 20 % 以上。

## 做了什么

- **以批处理模式驱动 ngspice**，Python 侧零依赖。结果向量通过 `wrdata` 文件取回，
  不依赖 stdout 解析，也不绑定某个特定的 ngspice 构建。
- **三套测试台**：输出特性曲线族、转移特性、CMOS 反相器（直流扫描 + 瞬态）。
- **真实感的测量劣化**：1.5 % 乘性噪声、0.4 µA 直流偏置、0.3 µA 噪声底、12 bit 量化。
- **四阶段参数提取**：线性区拟合取 V_th 与 β → 饱和区斜率取 λ →
  对全部曲线做联合 `least_squares`（soft-L1 损失）→ 串阻扩展，把 R_D + R_S 作为一个集总参数拟合。
- **量化模型形式误差**：在带 10 Ω 源漏电阻的器件上重做整套提取，
  而这正是 Level-1 模型无法表达的东西。
- **120 次容差蒙特卡洛**：把参数散布传播到反相器的 V_M 与传输延迟上。

## 安装

```bash
git clone https://github.com/ilo-love7/mosfet-spice-extraction.git
cd mosfet-spice-extraction
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

还需要把 **ngspice** 可执行文件放进 `PATH`：

| 平台 | 做法 |
|---|---|
| Windows | 下载 `ngspice-46-win64`，把其 `bin` 目录加入 `PATH` |
| Linux | `sudo apt install ngspice` |
| macOS | `brew install ngspice` |

封装层优先找 `ngspice_con.exe`（控制台版），找不到再退回 `ngspice`。
Windows 上这两个都是 GUI 子系统程序，所以封装层用 `CREATE_NO_WINDOW` 启动它们——
**不会闪出任何控制台窗口**，跑蒙特卡洛时也一样。

## 快速开始

```bash
python src/run_all.py
```

预期输出（节选；完整日志包含 9 张图和 120 次蒙特卡洛）：

```
[1/6] Tier 1: ideal device, W/L = 100
  V_th  = 0.6519 V   (+0.29 % vs 0.6500)
  K_P   = 100.36 uA/V^2  (+0.36 % vs 100.00)
  lambda= 0.0194 1/V     (-3.02 % vs 0.0200)
  pooled R^2 = 0.999674   MAPE = 1.23 %

[2/6] Tier 2: +10 ohm R_D + R_S
  V_th  = 0.5366 V   (-17.44 %)
  K_P   = 78.55 uA/V^2  (-21.45 %)
  pooled R^2 = 0.999362   <- still looks perfect

[3/6] Extended fit with lumped R_s
  R_s   = 7.37 ohm (true 10.0)   R^2 = 0.999483

[4/6] CMOS inverter metrics
  V_M = 1.5943 V   gain = 67.61   t_PD = 3.91 ps

[5/6] Monte Carlo, n = 120
  V_M  CV = 0.94 %   t_PHL CV = 9.75 %   t_PLH CV = 3.15 %

[6/6] wrote reports/report.md, figures/*.png
```

## 结果

### 参数恢复

| 层级 | 参数 | 真值 | 提取值 | 误差 |
|---|---|---|---|---|
| Tier 1 理想器件 | V_th (V) | 0.6500 | 0.6519 | **+0.29 %** |
| Tier 1 理想器件 | K_P (µA/V²) | 100.00 | 100.36 | **+0.36 %** |
| Tier 1 理想器件 | λ (1/V) | 0.0200 | 0.0194 | **−3.02 %** |
| Tier 2 +10 Ω | V_th (V) | 0.6500 | 0.5366 | −17.44 % |
| Tier 2 +10 Ω | K_P (µA/V²) | 100.00 | 78.55 | −21.45 % |
| Tier 2 +10 Ω | λ (1/V) | 0.0200 | 0.0194 | −3.21 % |

### 拟合优度

| 层级 | RMSE (mA) | MAPE (%) | R² |
|---|---|---|---|
| Tier 1 理想器件 | 0.234 | 1.23 | 0.999674 |
| Tier 2 +10 Ω | 0.278 | 3.02 | 0.999362 |

### 核心结论

加上 10 Ω 串阻——Level-1 模型无法表达的物理——会让 K_P 偏 **−21.45 %**，
而 R² 只在第四位小数上掉了下去。拟合**看起来没错，但它就是错的**。
多引入一个集总参数后，拟合得到 R_s = 7.37 Ω（真值 10 Ω），
偏差被拉回到几个百分点以内。这正是"在采信提取参数之前，先把紧凑模型升一级"的论据。

### CMOS 反相器行为

| 指标 | Tier 1 | Tier 2 |
|---|---|---|
| 翻转阈值 V_M (V) | 1.5943 | 1.6088 |
| 峰值直流增益 | 67.61 | 73.94 |
| V_IL / V_IH (V) | 1.320 / 1.840 | 1.340 / 1.860 |
| NM_L / NM_H (V) | 1.320 / 1.460 | 1.340 / 1.440 |
| t_PHL (ps) | 2.97 | 3.34 |
| t_PLH (ps) | 4.85 | 4.69 |
| t_PD (ps) | 3.91 | 4.01 |

### 容差蒙特卡洛（n = 120）

| 量 | 均值 | σ | 变异系数 | 5–95 % 区间 |
|---|---|---|---|---|
| V_M (V) | 1.5941 | 0.0150 | 0.94 % | 1.571 – 1.619 |
| t_PHL (ps) | 2.9907 | 0.2917 | 9.75 % | 2.563 – 3.508 |
| t_PLH (ps) | 4.8505 | 0.1530 | 3.15 % | 4.599 – 5.093 |

传输延迟对参数散布的敏感度约为翻转阈值的 **10 倍**——
V_th 有 3 % 的容差，就会带来 9.75 % 的延迟散布。

### 图

| | |
|---|---|
| ![输出特性族：测量与拟合](./figures/fig01_output_family.png) | ![由 √I_D 外推提取阈值](./figures/fig03_vth_extraction.png) |
| 输出特性曲线族：带噪"测量值"与 Level-1 拟合 | 由 √I_D 外推提取阈值 |
| ![参数恢复：Tier 1 与 Tier 2](./figures/fig09_model_form_error.png) | ![CMOS 反相器传输特性](./figures/fig06_inverter_vtc.png) |
| **核心结论**：未建模串阻导致的参数偏差 | CMOS 反相器传输特性与翻转阈值 |

完整 9 张图见 [`figures/`](./figures)。

## 仓库结构

```
src/
  ngspice_runner.py   零依赖批处理驱动（静默启动、wrdata 解析）
  device.py           MosfetSpec、模型卡、三套测试台
  model.py            Level-1 物理与四阶段提取
  characterize.py     曲线集、测量噪声模型、数据帧导出
  plots.py            9 张图
  run_all.py          编排、反相器指标、蒙特卡洛、报告生成
netlists/             生成的 .cir 文件（每次运行重建）
figures/              生成的 .png 文件
reports/              report.md 与 results.json
```

## 局限

- **只做 Level-1。** 没有短沟道效应、没有亚阈值斜率、没有栅泄漏。
  提取目标是 Shichman-Hodges 模型，不是 BSIM。
- **串阻扩展是集总的。** 一个 R_s 同时吸收了 R_D 和 R_S；
  要分离二者需要第二种测量几何（例如改变 L）。
- **噪声是合成的。** 1.5 % / 0.4 µA / 12 bit 是代表性模型，不是实测数据。
  真实数据还有漂移与回滞，本研究未覆盖。
- **蒙特卡洛只跑 120 次**，为的是把运行时间压在一分钟左右。
  报告里的变异系数本身还带着几个百分点的采样误差。

## 参与贡献

欢迎提 issue 和 PR。请保留这个仓库最有价值的性质：
**报告里的每一个数字都必须能由 `python src/run_all.py` 重新生成**。
如果你改了模型或噪声模型，报告必须跟着变——不接受手工改数。

## 许可证

MIT，见 [LICENSE](./LICENSE)。
