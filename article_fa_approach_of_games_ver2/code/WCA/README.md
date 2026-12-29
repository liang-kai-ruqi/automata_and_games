# WCA 包（带权计数器自动机）说明

仿照 `FA` 包与 `OCA` 包实现的 `WCA` 包，位于 `WCA/__init__.py`。识别**盲单计数器语言**
（blind one-counter language）：计数器取值于整数 ℤ、带任意整数权重、运行中不测计数器
（仅末态按符号验收），用于刻画"交换/计数"语言——典型即 budget-race 游戏的结局。

## 模型

- 转换：`(状态, 符号) -> {(下一状态, 权重)}`，权重 ∈ ℤ（可依赖当前状态）。
- 计数器初值 0，运行中**盲**（不测），读完按**符号集合**验收：
  `COND_ZERO`(=0, P) / `COND_POS`(>0, L) / `COND_NEG`(<0, R) / `COND_ANY`(任意)。

## 与 OCA 的区别

| | OCA | WCA |
|---|---|---|
| 计数器 | ℕ，不能为负 | ℤ，可为负 |
| 步长 | ±1 单位步 | 任意整数权重 f |
| 测试 | 运行中测零 | **盲**（仅末态符号） |
| 敏感 | 顺序（认 {aⁿbⁿ}） | 交换/计数（认 {2#a=#b}） |

二者**不可比**。WCA 语言类 = 半线性（Parikh）语言，**全可判定**（Presburger）且对
并/交/补封闭；OCL 的包含/等价不可判定、对交补不封闭。

## budget-race 构造

budget-race 结局 = `sign(Σ f(h)·n_h)`。预算 f(h) 是"终极线性周期"函数
`f(h)=⌊(a·h+b)/d⌋`（h≥h0，h0 为预周期）。在字母表 {o, x} 上（词形
`x o^{h1} x o^{h2} x … o^{hn} x`）构造：

| 函数 | 说明 |
|---|---|
| `from_linear_floor(a, b, d, condition)` | 纯线性周期 f(h)=⌊(a·h+b)/d⌋（h0=1） |
| `from_budget(f, condition)` | 从预算表 f 自动检测 (h0,a,b,d) 并构造 |
| `detect_linear_floor_preperiod(f)` | 检测 (h0,a,b,d) |

构造原理：计数器累加**分子** `a·#o + Σ(b−r_i)`，r_i=(a·h_i+b) mod d，该值 = `d·Σ f(h_i)`，
故符号/零与预算一致（d>0）。有限状态记 r（o-块长度 mod d），'o' 加 a、'x' 加 b−r。

## 已实现的运算

| 运算 | 说明 |
|---|---|
| `accepts(w, cond=None)` | 成员 |
| `outcome(w)` | 确定性：返回 'L'/'R'/'P'/'N' |
| `weight(w)` | 确定性：读词后的唯一计数（d·budget） |
| `from_fa(fa)` | FA → WCA 嵌入（权重 0） |
| `intersect_fa(fa)` | WCA ∩ FA（正则交）→ 仍 WCA |
| `union` / `concatenate` / `kleene_star` | 并 / 拼接 / 星号（封闭） |
| `complement` | 补集（**仅确定性 WCA**） |
| `is_empty` / `is_finite` | 空性 / 有限性（状态图近似，见下） |

## 说明：判定问题

WCA 的**精确**空性/包含/等价需半线性（Presburger）可达性，本包为保持轻量实现了
**状态图近似**：

- `is_empty`：无可达终态 ⟹ 空（**充分**条件；可达终态但计数永不满足条件时可能误报非空）；
- `is_finite`：useful 子图有向环 ⟹ 无限（**充分**条件；对 =0 条件，环净权重非零时可能误报无限）。

对 budget-race 构造（空局面计数为 0，含"oox"块构成的净权重 0 环）这两个近似都是准确的。

## 演示

`python test_wca.py`：对 0.2:0.1（f=h−2）、0.1:0.04（f=−⌊(h−2)/4⌋）、
0.1:0.01（f(1)=1,f(2)=−1,f(h≥3)=0）逐一构造 WCA，并与真实游戏结局逐局面比对（ALL OK）。
