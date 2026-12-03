# AICPU 算子优化系统：面向对象 UML 设计

## 一、哪些对象保存状态

这张类图只展示需要在一次优化任务中保留的数据。`-` 表示私有属性，外部对象应通过方法访问或更新状态。

```mermaid
classDiagram
    class OptimizationTask["优化任务"] {
        -任务编号: 字符串
        -参考实现: 源代码
        -输入配置: 配置
        -当前最佳IPC: 浮点数
    }

    class CodeVersion["实现版本"] {
        -版本编号: 字符串
        -源代码: 文本
        -父版本编号: 字符串
        -正确性状态: 状态
    }

    class ExperimentSample["实验样本"] {
        -机器码哈希: 字符串
        -实测IPC: 浮点数
        -是否有效: 布尔值
    }

    class CounterSnapshot["计数器快照"] {
        -访存请求数: 整数
        -访存命中数: 整数
        -延迟总和: 浮点数
        -请求总数: 整数
    }

    class FeatureProfile["指标分析结果"] {
        -分析阶段: 离线或在线
        -分析轮次: 整数
        -TopK指标: 列表
        -稳定指标: 列表
        -暂定指标: 列表
    }

    class OptimizationRecord["优化记录"] {
        -修改说明: 文本
        -修改前IPC: 浮点数
        -修改后IPC: 浮点数
        -结果状态: 状态
        -失败原因: 文本
    }

    OptimizationTask "1" o-- "1..*" CodeVersion : 保存版本
    OptimizationTask "1" o-- "0..*" ExperimentSample : 保存去重样本
    OptimizationTask "1" o-- "0..*" FeatureProfile : 保存分析结果
    OptimizationTask "1" o-- "0..*" OptimizationRecord : 保存迭代历史
    CodeVersion "0..*" --> "0..1" ExperimentSample : 对应
    ExperimentSample "1" *-- "1" CounterSnapshot : 包含
    OptimizationRecord "0..*" --> "1" CodeVersion : 记录修改版本
```

**状态边界：**

- `优化任务` 保存任务配置和全部版本、样本、分析结果、迭代记录；它是一次优化过程的状态入口。
- `实现版本` 保存源码和版本来源。尚未通过验证的版本可以暂时没有实验样本。
- `实验样本` 以机器码哈希作为去重依据，保存实测 IPC，并包含一次运行的原始计数器快照。多个源码版本可能产生相同机器码，因此多个版本可以指向同一个样本。
- `指标分析结果` 保存离线或某轮在线分析得到的 Top-K，以及稳定、暂定指标。`优化记录` 保存成功或失败的反馈，便于追溯下一轮决策。

## 二、各对象负责什么

```mermaid
classDiagram
    class CodeVersion["实现版本"] {
        +基于修改创建新版本(修改内容): 实现版本
    }

    class ExperimentRunner["实验执行器"] {
        +检查正确性(版本): 布尔值
        +编译(版本): 机器码
        +模拟运行(机器码): 实验样本
    }

    class ExperimentSample["实验样本"] {
        +与已有样本机器码相同(样本): 布尔值
        +读取IPC(): 浮点数
    }

    class CounterSnapshot["计数器快照"] {
        +计算访存命中率(): 浮点数
        +计算平均延迟(): 浮点数
    }

    class FeatureAnalyzer["指标分析器"] {
        +构造比率与均值(样本集合): 指标集合
        +筛选静态TopK(指标集合): 指标分析结果
        +评估稳定性(指标集合): 指标分析结果
        +选择本轮动态TopK(当前样本): 指标分析结果
    }

    class FeatureProfile["指标分析结果"] {
        +获取稳定指标(): 指标列表
        +获取本轮TopK(): 指标列表
    }

    class OptimizationAgent["优化代理"] {
        +选择优化方向(分析结果): 方向
        +提出源码修改(当前版本): 实现版本
        +记录实验反馈(执行结果): 优化记录
    }

    ExperimentRunner ..> CodeVersion : 读取源码
    ExperimentRunner ..> ExperimentSample : 产生样本
    ExperimentSample *-- CounterSnapshot : 保存原始计数器
    FeatureAnalyzer ..> ExperimentSample : 读取性能数据
    FeatureAnalyzer ..> FeatureProfile : 产生分析结果
    OptimizationAgent ..> FeatureProfile : 读取TopK
    OptimizationAgent ..> CodeVersion : 创建下一版本
    OptimizationAgent ..> ExperimentSample : 接收反馈
```

**职责划分：**

| 对象 | 主要职责 | 不承担的职责 |
| --- | --- | --- |
| 实现版本 | 管理源码与版本关系，生成新版本 | 编译和性能分析 |
| 实验执行器 | 正确性检查、编译、模拟运行 | 决定哪些指标重要 |
| 实验样本 | 标识唯一机器码样本，提供实测性能 | 修改源码 |
| 计数器快照 | 保存原始计数器，计算基础比率和均值 | 选择 Top-K |
| 指标分析器 | 构造指标，执行筛选和稳定性分析 | 运行模拟器 |
| 指标分析结果 | 保存本轮 Top-K 与稳定性结论 | 自行提出源码修改 |
| 优化代理 | 根据分析结果提出修改，接收成功或失败反馈 | 直接篡改实验结果 |

## 三、对象如何协作

以下时序图展示一次在线优化迭代。它与 PPT 的“读取计数器 → 选择方向并修改代码 → 重新编译与验证 → 判断 IPC → 记录反馈”相对应。

```mermaid
sequenceDiagram
    autonumber
    participant A as 优化代理
    participant T as 优化任务
    participant V as 实现版本
    participant R as 实验执行器
    participant F as 指标分析器

    A->>T: 读取当前版本与当前实验样本
    T-->>A: 返回版本、计数器和静态指标结果
    A->>F: 请求选择本轮动态Top-K
    F->>F: 结合计数器异常程度、重要性和稳定性
    F-->>A: 返回本轮动态Top-K
    A->>V: 基于修改创建新版本
    V-->>A: 返回候选版本
    A->>R: 提交候选版本
    R->>R: 检查正确性并编译

    alt 正确性检查或编译失败
        R-->>A: 返回失败原因
        A->>T: 保存失败的优化记录
    else 可以运行
        R->>R: 模拟运行并采集IPC、计数器
        R->>T: 查询机器码哈希是否已存在
        alt 机器码重复
            T-->>A: 返回已有实验样本
            A->>T: 记录重复版本
        else 新的机器码样本
            R->>T: 保存实验样本与计数器快照
            T-->>A: 返回本轮IPC与计数器
            alt IPC改善
                A->>T: 保存有效修改并更新最佳IPC
            else IPC未改善
                A->>T: 保存失败原因并调整下一轮方向
            end
        end
    end
```

