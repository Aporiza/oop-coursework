# AICPU 算子优化系统的面向对象重构

## 课堂讲解

### 这个项目做什么

> 一段计算程序可以有多种写法。比如算两个矩阵的乘积，可以直接按行列算，也可以每次处理一小块。我们希望找到运行更快的写法，同时保证算出来的结果相同。这个项目先按一种改法生成新的代码，再编译、核对结果并记录运行表现。

用“矩阵乘改成每次算一小块”举例就够了。原代码有两个地方不好改。第一，六种改法都写在一个代码生成函数里，加一种就得改这个函数。第二，两个实验入口各自写了一遍编译和校验的顺序，调整顺序时要同时核对两处。

### 策略模式解决「这次怎么改代码」

把每种改法交给一个专门的对象。**每个对象都提供一个共同的接口，接收本次改法的参数，返回改好的那段代码。** 比如选择“分块”并传入块大小 4，分块对象就生成按小块遍历的循环。改为“循环换序”时，换序对象负责生成不同顺序的循环，调用者仍然使用同一个方法来拿到代码。

讲“接口”时，可以直接说它规定了**别人怎么用这个对象**。这里调用者要给参数，会拿回代码。具体循环怎么写属于对象内部的实现。增加一种改法时，可以独立编写并登记新的策略，调用者继续通过原接口取代码。

### 模板方法模式解决「改完怎么验证」

拿到新代码后，一次需要实际运行的完整实验依次执行**暂存源码 → 检查缓存 → 编译 → 主机正确性校验 → 采集运行表现 → 保存结果**。已有可信结果可以在检查缓存后返回；只做主机验证时不采集 RTL。矩阵乘要用自己的编译选项，并检查矩阵乘积。向量加法有自己的编译选项，并检查每个位置是否相加正确。两种实验的阶段顺序相同，具体怎么做有差异。

因此，**父类提供一个“运行实验”的接口，并在里面安排顺序。子类提供“怎么编译”“怎么检查结果”等步骤的实现。** 调用者把实验交给对应的执行器就可以。编译或结果校验失败时，本轮会在测量前结束。

| 老师可能问 | 可以怎么答 |
| --- | --- |
| 为什么需要两个模式？ | 生成阶段会在分块、换序等改法之间选择。验证阶段有一套共享顺序，具体编译和检查方法随实验变化。 |
| 面向对象体现在哪里？ | 把每种改法的细节包在对象里，这叫封装。把几种实验共享的顺序放在父类里，通过继承复用。同一个方法调用由具体对象执行，这是多态。 |
| 重构后有什么变化？ | 增加改法时，在生成模块添加策略。要调整大家共同遵守的实验顺序时，集中修改父类中的流程。 |

现场讲完这个例子，再给老师看下面的两张类图。源码里只要先认出两个方法即可：生成代码的 `generate_body()`，运行实验的 `run()`。

## 与课件的联系：为什么这样划分对象

这次重构可以沿着课程的思路讲成一条线：**从任务责任中找抽象 → 把变化的实现藏进模块 → 用一般类型复用共同流程 → 通过同一接口调用不同实现**。设计模式是这条线在项目中的具体落点，而不是额外贴在代码上的名称。

| 课程中的思想 | 在本项目里怎样落地 | 具体证据 |
| --- | --- | --- |
| [第 5 课：抽象从问题域和系统责任出发](面向对象程序设计_第五课-课件.pdf#page=26)，审查对象的方法是否承担单一、完整的职责 | 从“生成不同矩阵乘循环”和“执行一次可信实验”两项责任出发，分别抽出 `OptimizationStrategy` 与 `ExperimentRunner`。前者只生成候选函数体，后者只组织验证与测量；提案解析、参数白名单和是否接纳候选仍由上层流程负责。 | [策略基类](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L6)、[实验基类](AICPU-refactored/xsai-action-model/scripts/experiment_runner.py#L9)、[提案校验](AICPU-refactored/xsai-action-model/scripts/run_matmul_strategy_loop.py#L94) |
| [第 8 课：封装、信息隐藏与高内聚低耦合](面向对象程序设计_第八课-课件.pdf#page=14)，将可能独立变化的细节留在各自模块 | 分块的循环拼接留在 `LoopBlocking`，不同实验的编译和校验留在各执行器。上层只依赖 `generate_body()` 和 `run()` 等稳定入口，修改某种循环或某类编译命令时，影响范围更清楚。 | [分块策略](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L23)、[公共生成入口](AICPU-refactored/xsai-action-model/scripts/run_matmul_strategy_loop.py#L119)、[模板流程](AICPU-refactored/xsai-action-model/scripts/experiment_runner.py#L18) |
| [第 9 课：一般—特殊的层次结构、继承与多态](面向对象程序设计_第九课-课件.pdf#page=30)，面向一般类型编程并由具体对象决定方法行为 | `ExperimentRunner.run()` 复用阶段顺序，两个子类覆盖各阶段操作；同一处 `self._compile()` 调用会落到当前执行器的实现。六种生成策略也通过同名方法响应调用。 | [实验基类](AICPU-refactored/xsai-action-model/scripts/experiment_runner.py#L18)、[两种执行器](AICPU-refactored/xsai-action-model/scripts/run_matmul_loop.py#L181)、[策略注册表](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L90) |
| [第 10 课：抽象类规定共同操作，让使用者与实现者分离](面向对象程序设计_第十课-课件及示例代码.zip) | 两个 Python `ABC` 基类通过 `@abstractmethod` 规定子类必须实现的方法。策略基类主要规定生成契约；实验基类除了规定步骤，还实现共享的 `run()`，因此适合讲模板方法。 | [策略抽象方法](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L6)、[实验抽象方法与共享流程](AICPU-refactored/xsai-action-model/scripts/experiment_runner.py#L9) |

**课堂术语与 Python 实现要分开说。** 第 10 课主要用 Java 的 `abstract class` 和 `interface` 讲“使用与实现分离”；本项目用的是 Python 抽象基类，并没有声明 Java 式 `interface`。`generate_body()` 是调用约定，`@abstractmethod` 使具体策略必须实现它。`_compile()` 这类单下划线方法表示内部使用约定，不等于 Java 的 `private` 或 `protected` 强制访问控制。这里的多态，具体表现为对不同对象调用同名方法时执行不同实现；仅把代码拆成多个类还不足以说明多态。

汇报时可以先用第 5 课的“系统责任”解释**为什么找出这两个变化点**，再用第 8 课解释**为什么各自封装**，最后用第 9、10 课解释**为什么调用方可以只认共同方法**。这样老师看到的是从问题、对象职责到代码证据的一条推理链。新增策略仍需添加类、注册项和动作目录声明；“易于扩展”指原有生成分支不必继续膨胀，并非完全无需修改现有配置。

## 源码与接口对照

### 1. 重构从哪里入手

| 目录 | 内容 |
| --- | --- |
| [AICPU-original](AICPU-original/) | 从 XSAI 提取的原版源码、样例与动作目录 |
| [AICPU-refactored](AICPU-refactored/) | 按两种设计模式调整后的源码和同一批样例 |

两个目录各自包含 `xsai-action-model` 和 `xsai-matmul`。前者保存 Python 实验代码、动作目录和向量加法样例，后者使用 WSL 中与原脚本审核哈希一致的矩阵乘 C 源码。

| 原代码 | 可以独立变化的部分 | 重构后的职责 |
| --- | --- | --- |
| `generate_body()` 在一个函数内判断六种 `codegen` 并拼接 C 代码 | 分块、展开等方法各有参数和实现 | 每个策略对象封装一种生成方法，由公共入口选择对象。[原版候选生成](AICPU-original/xsai-action-model/scripts/run_matmul_strategy_loop.py#L118) |
| `measure()` 和 `_measure()` 各自编排暂存、编译、校验、采集和保存 | 两个入口的编译参数、校验判据、缓存和故障处理各有差异 | 父类负责阶段顺序，子类实现具体操作。[原版矩阵乘测量](AICPU-original/xsai-action-model/scripts/run_matmul_loop.py#L180) · [原版 A/B 测量](AICPU-original/xsai-action-model/scripts/collect_aicpu_pair.py#L71) |

### 2. 策略模式封装候选代码生成

**抽象接口是 `OptimizationStrategy.generate_body(params)`。** 所有具体策略都接收一个已经通过白名单校验的参数字典，返回一段 C 函数体文本。返回值将成为目标版本中 `matmul_selected()` 的新函数体。策略具体使用几层循环、如何生成下标和累加代码，由该策略类自己决定。实际代码用 Python 的 `ABC` 和 `@abstractmethod` 声明共同方法。子类实现抽象方法后才能实例化。下面直接摘录源码；源码未写类型注解，调用契约由方法和上层参数校验共同保证。 [策略基类及实现](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L6)

```python
class OptimizationStrategy(ABC):
    @abstractmethod
    def generate_body(self, params):
        """Return only the replacement body for a validated action."""
```

分块策略把 `tile_size` 变成 C 循环步长。以下是 [分块实现](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L23) 中的两处原句，分别对应参数读取和生成的循环；其余循环与边界检查见链接源码。

```python
tile = params['tile_size']
f'  for (int ii = 0; ii < N; ii += {tile}) {{\n'
```

| 具体策略类 | `codegen` | 接收的参数 | 封装的实现 |
| --- | --- | --- | --- |
| `LoopReordering` | `loop_reordering` | `loop_order`，如 `"ikj"` | 按指定次序嵌套 `i/j/k` 三层循环 |
| `LoopBlocking` | `loop_blocking` | `tile_size`，如 `4` | 按统一块大小遍历三个维度 |
| `LocalBTranspose` | `local_b_transpose` | 空字典 `{}` | 先在局部数组转置 B，再用转置后的数据做乘加 |
| `RegisterMicrotile` | `register_microtile` | `micro_n`，如 `4` | 同时累加一行中多个相邻输出，复用 A 元素 |
| `KUnrolling` | `k_unrolling` | `unroll_factor`，如 `4` | 展开 K 维归约循环 |
| `JUnrolling` | `j_unrolling` | `unroll_factor`，如 `4` | 展开 J 维相邻列更新 |

具体策略对象按 `codegen` 注册在 `CODE_GENERATORS` 字典中。它们无需保存每轮参数，同一个已注册对象可以生成不同参数的代码，例如同一个 `LoopBlocking` 对象可分别用 `tile_size=4` 和 `tile_size=8` 生成两份函数体。 [策略注册表](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L90)

下面两行分别摘自 [注册表后的查找方法](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L100) 和 [公共生成入口](AICPU-refactored/xsai-action-model/scripts/run_matmul_strategy_loop.py#L119)。第一行按动作的 `codegen` 取对象，第二行对取出的对象调用共同方法；这就是策略模式的选择与多态调用发生的位置。

```python
return CODE_GENERATORS[kind]
return strategy_for(action['codegen']).generate_body(params)
```

| 调用接口 | 输入 | 输出与职责 |
| --- | --- | --- |
| `load_catalog(path)` | 动作目录 JSON 路径 | 返回原目录和按 `action_id` 索引的动作字典。每条动作定义包含优化方向、参数白名单和 `codegen`。[读取目录](AICPU-refactored/xsai-action-model/scripts/run_matmul_strategy_loop.py#L24) |
| `parse_proposal(reply, catalog, actions, attempted)` | 提案文本、目录、动作索引、已尝试的组合 | 返回通过校验的提案字典。检查字段、方向与动作是否匹配、参数名、类型和值、是否重复，以及假设是否为空。[校验提案](AICPU-refactored/xsai-action-model/scripts/run_matmul_strategy_loop.py#L94) |
| `generate_body(action, params)` | 目录中的动作定义和通过校验的参数字典 | 读取 `action['codegen']`，选出策略对象并调用它的 `generate_body()`。[公共生成入口](AICPU-refactored/xsai-action-model/scripts/run_matmul_strategy_loop.py#L119) |
| `strategy_for(kind)` | 动作声明的 `codegen` 字符串 | 返回已注册的 `OptimizationStrategy` 实例。查找失败时抛出 `ValueError`。[策略查找](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L100) |
| `replace_active_body(source, variant, body)` | 原 C 源码、活动版本编号、策略生成的函数体 | 返回完整候选源码，只替换相应版本分支中的 `matmul_selected()` 函数体。[替换入口](AICPU-refactored/xsai-action-model/scripts/run_matmul_strategy_loop.py#L123) |

现场可以举循环分块的例子。提案的方向是 `memory_locality`，选择 `action_id="loop_blocking"`，参数为 `{"tile_size": 4}`。该 `action_id` 用于查动作定义，动作定义中的 `codegen` 用于查策略对象。`LoopBlocking.generate_body()` 返回含 `ii += 4`、`jj += 4` 和 `kk += 4` 的分块函数体。随后 `replace_active_body()` 把函数体放回候选源码，交给实验执行器。 [分块实现与参数](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L23) · [动作目录](AICPU-refactored/xsai-action-model/config/matmul-strategy-catalog.json)

```mermaid
classDiagram
    direction TB
    class OptimizationStrategy {
        <<abstract>>
        +generate_body(params) str
    }
    class LoopReordering
    class LoopBlocking
    class LocalBTranspose
    class RegisterMicrotile
    class KUnrolling
    class JUnrolling
    OptimizationStrategy <|-- LoopReordering
    OptimizationStrategy <|-- LoopBlocking
    OptimizationStrategy <|-- LocalBTranspose
    OptimizationStrategy <|-- RegisterMicrotile
    OptimizationStrategy <|-- KUnrolling
    OptimizationStrategy <|-- JUnrolling
```

**多态发生在调用策略对象的 `generate_body()` 时。** 选择动作的函数始终调用同一个方法，实际执行的代码由对象类型决定。增加一种优化方法时，在代码中添加策略实现和注册项，在动作目录里声明可选参数及 `codegen`。动作和参数的校验可以继续复用已有入口。

### 3. 模板方法统一一次实验的执行顺序

**`ExperimentRunner.run()` 是模板方法，也是调用方执行一次实验所用的方法。** 构造对象时传入实验配置、单次实验目录和是否只做主机验证。父类维护 `trial`、`app`、`source_path`、`result_path` 等共同路径，根据阶段结果决定下一步。每个执行器对象对应一个候选版本或 A/B 中的一端。 [模板方法及抽象接口](AICPU-refactored/xsai-action-model/scripts/experiment_runner.py#L9)

父类的 [实际 `run()`](AICPU-refactored/xsai-action-model/scripts/experiment_runner.py#L18) 固定阶段顺序：缓存命中就返回；编译或主机校验产生终止结果时，后续步骤不再执行。`self._compile()` 等方法由当前子类实现。

```python
def run(self):
    self.trial.mkdir(exist_ok=True)
    self.app.mkdir(exist_ok=True)
    self._stage_source()
    cached = self._load_cached()
    if cached is not None:
        return cached

    result = self._compile()
    if result is None:
        result = self._check_host()
    if result is None:
        result = self._host_result() if self.host_only else self._collect_rtl()
    self._save_result(result)
    return result
```

| 外部入口 | 主要输入 | 如何进入模板 |
| --- | --- | --- |
| `measure(args, run, trial, source, spec, expected_name, metric_keys, ...)` | 矩阵乘源码文本、运行目录、单轮目录、版本配置、预期校验标记、指标列。`build_only` 控制是否只进行编译和主机校验 | 构造 `MatmulExperimentRunner`，调用继承的 `run()`。[矩阵乘入口](AICPU-refactored/xsai-action-model/scripts/run_matmul_loop.py#L277) |
| `_measure(args, run, work, am, role, source, workload)` | 批次目录、工作目录、工具链工程路径、A/B 角色、源码文件路径和工作负载配置。`args.host_only` 控制主机模式 | 构造 `ControlledPairExperimentRunner`。A 和 B 分别使用 `run / role` 作为单次实验目录，各调用一次 `run()`。[A/B 入口](AICPU-refactored/xsai-action-model/scripts/collect_aicpu_pair.py#L225) |

#### 子类实现哪些接口

下面六个步骤由父类声明为抽象方法。调用时只显式传入 `self`，子类从构造时保存的配置和前置步骤产生的状态读取数据。

| 步骤接口 | 读入的信息 | 返回约定和阶段职责 |
| --- | --- | --- |
| `_stage_source()` | 原始源码文本或文件路径、目标 `app/main.c` | 准备本轮源码。遇到同名的不同源码时抛出异常。 |
| `_load_cached()` | 已暂存源码、结果和证据文件 | 返回可复用结果，`run()` 随即结束。返回 `None` 时进入正常编译流程。 |
| `_compile()` | 暂存源码、编译配置和工具链路径 | 编译成功时返回 `None`，进入主机校验。失败可返回终止结果或抛出异常。 |
| `_check_host()` | 暂存源码、主机编译参数、预期正确性标记 | 编译并执行主机校验。返回 `None` 时可继续，返回终止结果或抛出异常时本轮不会进入 RTL。 |
| `_host_result()` | 前面阶段的状态、日志与文件路径 | 当 `host_only=True` 时构建仅主机验证的结果字典。 |
| `_collect_rtl()` | 目标镜像、采集环境、ROI 及结果解析配置 | 运行模拟器，核验 ROI、正确性和证据，返回测量结果字典。采集失败会抛出异常。 |

父类还提供两个有默认实现的方法。`_toolchain_environment(am)` 构建子进程的工具链环境字典，由子类的编译步骤调用。`_save_result(result)` 默认将结果写入 `result.json`，通用 A/B 执行器重写该方法，将主机模式结果写入 `host-result.json`，并在保存完整测量后更新可用的二进制缓存索引。 [默认实现](AICPU-refactored/xsai-action-model/scripts/experiment_runner.py#L34) · [A/B 保存实现](AICPU-refactored/xsai-action-model/scripts/collect_aicpu_pair.py#L215)

#### 同一接口如何体现多态

| 对照点 | `MatmulExperimentRunner` | `ControlledPairExperimentRunner` |
| --- | --- | --- |
| 源码输入 | 直接把候选源码文本写入实验目录 | 从已经审查的源文件复制，对比哈希 |
| 编译配置 | 使用矩阵乘 Makefile，传入 `IMPL` 选择活动版本 | 使用 `aicpu_app.mk`，按工作负载独立测量 A 或 B |
| 主机校验 | 匹配矩阵乘版本、尺寸、重复次数和校验输出，可启用多组输入 | 读取 `workload.correctness.expected_message` 作为成功判据 |
| 编译或主机校验失败 | 返回如 `compile_failed`、`host_compile_failed`、`incorrect` 的结果，由父类保存并返回 | 对应步骤抛出异常，由 A/B 上层入口处理 |
| 结果与缓存 | 核验 `result.json` 对应的源码与证据 | 核验已存证据，支持在满足证据条件时复用相同机器码的测量 |

两个子类都继承父类的 `run()`。父类执行 `self._compile()` 时，Python 根据当前执行器对象选择具体实现。讲解时可以指出同一个 `run()` 如何先后调用两套不同的编译、校验和采集方法。 [矩阵乘执行器](AICPU-refactored/xsai-action-model/scripts/run_matmul_loop.py#L181) · [通用 A/B 执行器](AICPU-refactored/xsai-action-model/scripts/collect_aicpu_pair.py#L72)

以 `_stage_source()` 为例，同一父类调用会选中不同实现。矩阵乘执行器比较已有文件与本轮源码文本，再写入源码；A/B 执行器比较文件哈希，首次运行时复制已审核的源码。下面分别摘录两个完整方法：[矩阵乘实现](AICPU-refactored/xsai-action-model/scripts/run_matmul_loop.py#L193) 与 [A/B 实现](AICPU-refactored/xsai-action-model/scripts/collect_aicpu_pair.py#L83)。这体现第 9 课所讲的“同一方法调用，不同对象执行不同实现”，也体现第 8 课把各自的暂存规则留在各自的类中。

```python
# MatmulExperimentRunner
def _stage_source(self):
    if (self.source_path.exists() and
            self.source_path.read_text(encoding='utf-8') != self.source):
        raise ValueError('已有轮次源码不同，拒绝覆盖')
    self.source_path.write_text(self.source, encoding='utf-8')

# ControlledPairExperimentRunner
def _stage_source(self):
    if self.source_path.exists():
        if sha(self.source_path) != sha(self.source):
            raise ValueError(f'{self.role} 的已保存源码发生变化')
    else:
        shutil.copy2(self.source, self.source_path)
```

返回的字典随阶段而异。`status` 表明当前结果的类别，`compile_ok` 和 `correct` 表示各自的验证状态。完整测量另含 `cycles`、`instructions`、`metrics`，以及源码、机器码和证据文件的哈希。上层通过 `status` 判断是否具备测量结果，再决定是否接纳候选，实验执行器负责产生它所依据的证据。 [结果解析](AICPU-refactored/xsai-action-model/scripts/run_matmul_loop.py#L140) · [上层接纳逻辑](AICPU-refactored/xsai-action-model/scripts/run_matmul_strategy_loop.py#L382)

```mermaid
classDiagram
    direction TB
    class ExperimentRunner {
        <<abstract>>
        +run() dict
        #_stage_source()
        #_load_cached()
        #_compile()
        #_check_host()
        #_host_result()
        #_collect_rtl()
        #_save_result(result)
    }
    class MatmulExperimentRunner {
        -source
        -spec
        -expected_name
        -metric_keys
    }
    class ControlledPairExperimentRunner {
        -source
        -role
        -workload
    }
    ExperimentRunner <|-- MatmulExperimentRunner
    ExperimentRunner <|-- ControlledPairExperimentRunner
```

类图中的 `+` 表示调用入口，`#` 表示供父类流程调用、由子类实现或覆盖的方法。`-` 标明构造时保存的实现数据。Python 代码中的单下划线是内部使用约定，类图用访问符号表达设计职责。

### 4. 一次矩阵乘候选如何穿过两组接口

```mermaid
sequenceDiagram
    participant C as 矩阵乘流程
    participant P as 提案校验与策略选择
    participant S as LoopBlocking 对象
    participant R as 具体实验执行器
    C->>P: 校验分块提案并选择已注册的策略
    P->>S: generate_body({"tile_size": 4})
    S-->>C: 分块函数体
    C->>C: replace_active_body() 生成完整候选源码
    C->>R: measure() 构造执行器并调用 run()
    R->>R: 暂存源码并核验已有结果
    alt 有可复用结果
        R-->>C: 直接返回结果
    else 需要执行
        R->>R: 目标编译，再做主机校验
        alt 编译和主机校验通过
            R->>R: 生成主机结果或采集 RTL
            R-->>C: 保存并返回结果字典
        else 校验未继续
            R-->>C: 保存并返回终止结果，或抛出异常
        end
    end
```

向量加法的 A/B 入口从已审核的两份源码开始，检查工作负载声明与源码差异，然后分别调用 `_measure()`。两个 A/B 实现使用各自的执行器实例，依循同一个父类定义的阶段顺序。 [A/B 源码校验](AICPU-refactored/xsai-action-model/scripts/collect_aicpu_pair.py#L25) · [A/B 调用位置](AICPU-refactored/xsai-action-model/scripts/collect_aicpu_pair.py#L283)

| 面向对象概念 | 汇报时指给听众看的代码 |
| --- | --- |
| 抽象 | 两个抽象基类分别规定代码生成的共同方法与实验执行的共同步骤 |
| 封装 | 分块循环由 `LoopBlocking` 负责。构造编译命令与核验日志由具体执行器负责 |
| 继承 | 六个策略类继承 `OptimizationStrategy`，两个执行器继承 `ExperimentRunner` |
| 多态 | 调用方可通过同一个 `generate_body()` 调用不同策略。父类的 `run()` 通过 `self._compile()` 等调用派发到具体执行器 |

### 5. 汇报时怎么讲重构效果

| 讲解顺序 | 展示内容 |
| --- | --- |
| 2 分钟讲背景与问题 | 用矩阵乘分块解释生成与验证两步，再指出原来的六个分支和重复的实验流程 |
| 4 分钟讲策略模式 | 用分块和循环换序说明如何通过同一个接口拿到不同的代码，再看策略类图 |
| 4 分钟讲模板方法 | 用矩阵乘和向量加法说明共同的实验顺序和各自的校验细节，再看执行器类图 |
| 2 分钟讲对象协作与扩展 | 走一遍时序图，说明增加改法和修改共享流程分别改哪里 |

大模型参与了源码阅读、重复职责定位、对象划分和代码重构。整理代码时发现原版换序分支声明了 `i/j/k`，数组下标却使用 `x/y/z`。重构版在 `LoopReordering` 内一并修正了这处问题。汇报中可说明这是单独的代码修复，策略模式带来的结构变化可以从类型、接口与调用位置直接观察。 [换序策略](AICPU-refactored/xsai-action-model/scripts/optimization_strategies.py#L12)
