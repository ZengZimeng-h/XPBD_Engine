# XPBD 流固耦合仿真项目汇报文档

本文档用于汇报当前 XPBD 流固耦合项目的阶段性成果。第 1-4 节聚焦项目建模流程、`XPBDSimulation.step()` 的执行逻辑、约束求解方法、约束公式和资产加载方式。后续章节可继续补充核心算例、问题分析和阶段结论。

## 目录

- 1. 当前项目建模与 `XPBDSimulation.step()` 求解流程概要
  - 1.1 项目整体建模流程
  - 1.2 `XPBDSimulation.step()` 的核心原理
  - 1.3 子步与控制器
  - 1.4 位置预测
  - 1.5 预测后控制与 lambda 重置
  - 1.6 接触生成与邻居搜索
  - 1.7 约束迭代
  - 1.8 速度更新与状态输出
  - 1.9 约束求解算法选择与原因
- 2. 一般约束在本代码中的求解方法
  - 2.1 约束求解的输入和输出
  - 2.2 标量约束的统一更新公式
  - 2.3 单侧约束的处理
  - 2.4 块约束的求解方法
  - 2.5 CUDA 并行下的约束批处理
  - 2.6 Shape Matching 的特殊性
- 3. 本代码构建的约束与完整公式
  - 3.1 构建入口与约束清单
  - 3.2 流体密度约束
  - 3.3 距离约束
  - 3.4 静态/运动学 box 接触约束
  - 3.5 粒子-粒子接触约束
  - 3.6 Shape Matching 约束
  - 3.7 三角形 StVK 应变约束
  - 3.8 四面体 StVK 应变约束
  - 3.9 约束构建与状态字段的关系
- 4. 三种弹性约束对应的资产加载方式
  - 4.1 资产加载的共同入口
  - 4.2 Shape Matching 资产：粒子采样后保持整体形状
  - 4.3 Triangular Shell 资产：mesh 表面三角形转为 2D 应变约束
  - 4.4 Tetrahedral Shell 资产：mesh 表面体素化后转为 3D 四面体应变约束
  - 4.5 三条资产路径的对比
- 5. 弹性容器建模算例与结论
  - 5.1 用保形方式加载柔性体
  - 5.2 引入杯壁形变能的 XPBD 弹性容器
  - 5.3 小结
- 6. 液体压缩误差与体积变化分析
  - 6.1 参数对比实验结果
  - 6.2 Density Compliance 引入的压缩
  - 6.3 Kernel 半径带来的密度估计误差
  - 6.4 粒子倾向分离而非聚合的原因

## 1. 当前项目建模与 `XPBDSimulation.step()` 求解流程概要

### 1.1 项目整体建模流程

当前项目采用 XPBD-only 的轻量架构。工程目标不是为“杯子倒水”写一个专用程序，而是先建立一个通用的粒子-约束仿真框架，再用 example 组装具体场景。杯子、水、地面、资产模型和控制轨迹都只是在场景层被描述为不同的 spec；进入核心求解器后，它们统一变成粒子、约束、phase、body_id 和控制器。

整体流程可以概括为：

```text
Example 参数与命令行配置
  -> Scene.add_xxx 收集对象描述
  -> Scene.build 生成 SimulationState / constraints / spatial hash / controllers
  -> XPBDSimulation.step 推进一步仿真
  -> Renderer / Analysis 读取粒子状态做可视化和统计
```

其中 `Scene` 是用户组装入口，`XPBDSimulation` 是唯一的求解步进器，`EntitySpec` 是 build 前的对象描述，`ParticleRange` 是 build 后对象在全局粒子数组中的范围。这个结构比 Genesis 风格的多 solver / coupler 架构更轻，因为本项目当前只实现 XPBD，不需要再额外抽象多物理求解器之间的耦合层。

```mermaid
flowchart TD
    A["Example: 参数、资产路径、场景尺寸、材料参数"] --> B["Scene.add_fluid_block / add_deformable_asset / add_particle_pair_contact"]
    B --> C["Scene.build"]
    C --> D["SimulationState: x, x_prev, v, inv_mass, phase, body_id"]
    C --> E["Constraints: density, distance, contact, shape matching, triangle/tetra strain"]
    C --> F["SpatialHash3D 与 Contact Generators"]
    C --> G["Controllers: kinematic 或 frame control"]
    D --> H["XPBDSimulation.step"]
    E --> H
    F --> H
    G --> H
    H --> I["Renderer: 粒子、透明固体、mesh、流体表面重建"]
    H --> J["Analysis: 密度误差、体积变化、接触和 overflow 统计"]
```

高频仿真逻辑运行在 Taichi CUDA 后端。Python 主要负责场景配置、资产加载、运行示例、统计输出和渲染调度；粒子积分、邻居搜索、密度计算、接触生成和约束求解尽量放在 Taichi field 和 kernel 中执行。

### 1.2 `XPBDSimulation.step()` 的核心原理

当前 `XPBDSimulation.step()` 是项目的核心推进函数。它不直接计算显式的力-加速度闭式解，而是采用 PBD/XPBD 的位置层求解思想：先预测粒子在外力和速度作用下会到达的位置，再用约束迭代把预测位置修正到满足物理条件的位置，最后由修正后的位移反推出速度。

从原理上看，一个 step 可以概括为：

```text
预测位置
  -> 生成邻居和接触关系
  -> 迭代求解密度、弹性、形状保持和非穿透约束
  -> 用修正后的位置更新速度
```

这里的关键点是“约束投影”。流体不可压缩性、杯壁弹性、资产形状保持和粒子接触都被写成位置约束；求解器并不要求一次求出全局精确解，而是在每个 substep 内多次迭代，让这些局部约束逐步同时满足。流固耦合正是在这个过程中产生的：流体密度修正会推动固体边界，固体形变又会改变后续的接触和密度邻域。

### 1.3 子步与控制器

`sub_dt = dt / substeps` 用于把一个时间步拆小。对于流固耦合场景，流体粒子、软体杯壁和接触约束会互相影响；如果单步太大，预测位移过长，约束需要修正的误差也会变大，更容易出现穿透、压缩和振荡。增加 substep 可以降低每次约束修正的幅度，提高稳定性。

`controllers.update(...)` 用于在求解器外部施加运动学控制。例如：

- 倒水杯可以通过 controller 施加旋转角速度。
- 固定中心但允许旋转的杯子，可以用 frame controller 限制平移自由度。
- 接水杯可以限制整体刚体运动，但仍允许局部形变。

controller 不代表新的物理材料，它是场景边界条件的一部分。对于真实动态粒子，仍由 XPBD 约束和积分器决定运动；对于固定或运动学物体，controller 会覆盖部分自由度。

### 1.4 位置预测

`integrator.predict_positions(sub_dt, gravity_y)` 执行半隐式位置预测：

```text
v_i <- v_i + gravity * dt
x_prev_i <- x_i
x_i <- x_i + v_i * dt
```

只有 `inv_mass > 0` 的动态粒子会被积分。`inv_mass = 0` 的固定粒子或运动学边界不会被重力推进，它们的位置由初始化或 controller 决定。

这一阶段得到的 `x_i` 只是预测位置，还没有满足约束。后续所有 XPBD 求解都围绕预测位置展开。

### 1.5 预测后控制与 lambda 重置

`post_predict_controllers` 在位置预测后执行，用于修正那些必须在预测之后才能确定的位置条件。例如固定一个软体资产的整体 frame，或者让运动学资产在每个 substep 后保持指定姿态。

随后求解器会对 density、distance、triangle strain、tetra strain 等约束执行 `reset_lambdas()`。XPBD 使用累计拉格朗日乘子 `lambda_accum` 来表达 compliant constraint 的历史响应，但当前实现按 substep 重置 lambda。这样每个 substep 都从当前预测状态重新求解局部约束响应，避免跨 substep 保留过期的接触或密度约束状态。

### 1.6 接触生成与邻居搜索

流体密度、粒子-粒子接触和流固耦合都依赖邻居关系。当前实现使用 `SpatialHash3D` 做空间划分：

```text
clear grid
build grid from particle positions
find neighbors within kernel/contact radius
```

`solve_contacts()` 处理粒子与静态或运动学 box collider 的接触。`solve_particle_pair_contacts()` 处理粒子之间的非穿透接触，例如 fluid-solid 或 solid-solid contact。粒子接触由 `ParticlePairContactSpec` 指定 phase pair、粒子半径、compliance、damping，以及是否忽略同一 body 内部的自碰撞。

接触生成不只是检测阶段，它会写入当前子步的接触约束缓冲区。后续迭代会反复重新生成并求解接触，因为密度、弹性和接触修正会持续改变粒子位置。

### 1.7 约束迭代

每个 substep 内部会执行 `config.iterations` 次约束求解。当前迭代顺序是：

```text
density
shape matching
triangle strain
tetrahedral strain
distance
particle-pair contact
static contact
```

这个顺序体现了当前项目的统一粒子求解思路：

- density constraint 负责流体不可压缩性近似。
- shape matching 负责资产刚体或弱变形体的整体形状保持。
- triangle/tetra strain 负责基于面或体单元的弹性形变。
- distance constraint 负责粒子壳、链条、弯曲稳定项等简单几何关系。
- pair contact 和 static contact 负责非穿透。

这些约束不是彼此独立的。流体压力会推杯壁，杯壁形变又改变接触边界，接触修正会改变局部密度，弹性修正也会改变固体粒子位置。因此求解器需要在一个 substep 内交替迭代多次，而不是一次性按固定顺序执行一遍。

### 1.8 速度更新与状态输出

约束迭代结束后，`post_solve_controllers` 会再次执行一次，保证被控制物体在最终位置层面满足场景边界条件。随后 `integrator.update_velocities(sub_dt)` 用最终位置和上一位置反推速度：

```text
v_i <- (x_i - x_prev_i) / dt
```

这一步很重要。PBD/XPBD 的约束求解直接修改位置，如果不把位置修正反映到速度中，下一步积分就会丢失接触、弹性和密度约束产生的有效运动。速度更新后，渲染模块和分析模块只读取 `SimulationState`，不会改变 solver 状态。

### 1.9 约束求解算法选择与原因

本项目的约束求解算法是 XPBD 位置投影法。它求解的对象不是显式力，而是当前位置上的约束误差 `C(x)`。每轮迭代中，求解器把非线性约束在当前粒子位置附近做一次局部线性化，根据约束梯度求出拉格朗日乘子的增量 `delta_lambda`，再把这个增量转换成参与粒子的质量加权位置修正。

对一个标量约束，核心思想可以写成：

```text
C(x + delta_x) ~= C(x) + sum_i grad_i C dot delta_x_i
delta_x_i = w_i grad_i C delta_lambda
```

把第二式代入第一式，就得到一个只关于 `delta_lambda` 的局部方程。XPBD 在这个局部方程里加入 compliance 项：

```text
alpha = compliance / dt^2
delta_lambda =
    (-C(x) - alpha * lambda) /
    (sum_i w_i |grad_i C|^2 + alpha)
```

然后更新：

```text
x_i <- x_i + w_i grad_i C delta_lambda
lambda <- lambda + delta_lambda
```

这就是当前项目大多数标量约束的求解方式。它不是一次求解所有粒子的全局线性系统，而是把一个大规模非线性约束问题拆成许多小的局部投影问题，并在一个 substep 内反复迭代。距离约束、接触约束和密度约束的 lambda 计算都遵循这个结构；差别只在于约束函数 `C(x)`、梯度 `grad C`、是否加入阻尼项，以及是否需要单侧 clamp。

选择这种约束求解算法的原因有三个。第一，流固耦合倒水场景中同时存在不可压缩流体、高刚度杯壁和非穿透接触，显式力积分需要很小时间步才能稳定，而位置投影法可以直接修正违反约束的位置。第二，XPBD 的 compliance 让约束刚度进入公式本身，使硬约束和软约束可以用统一形式处理，并减少刚度对时间步和迭代次数的敏感性。第三，局部约束投影非常适合粒子系统：每个约束只访问少量粒子或局部邻域，能够映射到 Taichi CUDA kernel。

对于单侧约束，算法还要限制拉格朗日乘子的符号。接触约束只应该排斥、不应该吸引，所以代码会先计算普通 XPBD `delta_lambda`，再把累计 `lambda` clamp 到非负。密度约束也采用单侧形式：

```text
C_i = max(rho_i / rho_0 - 1, 0)
```

因此它只修正过密区域。这个选择能表达液体的抗压缩性，但不会在低密度自由表面主动产生聚合作用。

对于三角形和四面体应变约束，约束不是一个标量，而是一个小的向量约束。此时算法仍然是 XPBD，但 `delta_lambda` 从标量变成局部向量，求解器需要解一个小矩阵系统：三角形 StVK 约束对应 3x3 系统，四面体 StVK 约束对应 6x6 系统。这样可以在一个局部单元内同时处理拉伸、剪切和体形变分量，而不是把它们拆成多个彼此割裂的标量约束。

在 CUDA 并行实现上，当前求解器不是纯串行 Gauss-Seidel。密度约束尤其需要特殊处理：每个流体粒子先计算自己的密度约束 `delta_lambda`，再把由该约束产生的位置修正 scatter 到自己、流体邻居和参与密度支持的固体粒子，最后统一应用累积的位置增量。这是一个 Jacobi/批处理式的并行近似，目的是避免多个密度约束同时写同一个粒子时产生不可控写冲突。距离、接触和应变约束则根据约束类型使用局部更新、小块求解或约束批处理。

当前项目实际采用的是混合约束求解策略：

| 求解策略 | 使用位置 | 求解细节 | 选择原因 |
|---|---|---|---|
| 图着色 Gauss-Seidel XPBD | distance、triangle strain、tetrahedral strain | 先对约束做 graph coloring；同一个 color 内的约束不共享粒子，可以并行求解；不同 color 按顺序执行，后一个 color 看到前一个 color 已修正的位置。 | GS 使用最新位置，单次迭代收敛更快，更适合高刚度距离和弹性应变约束；图着色避免同一批 CUDA 线程同时写同一粒子。 |
| Jacobi / scatter-apply XPBD | fluid density、particle-pair contact | 每个约束先根据当前位置计算 `delta_lambda` 和位置修正；修正量通过 atomic add 累加到粒子缓冲区；所有约束计算完后再统一应用累积修正。pair contact 会按贡献数平均，density 使用 `density_sor` 缩放。 | 流体密度和动态粒子接触的邻接图每轮都会变化，严格着色代价高；Jacobi 批处理并行度高，适合大量邻域约束，但单轮收敛慢于 GS。 |
| 单粒子直接 XPBD 投影 | static / kinematic box contact | 每个 contact 是粒子到半空间的单侧约束，计算 `delta_lambda` 后 clamp 累计乘子非负，再沿法向移动该粒子。 | 静态边界接触局部、简单，不需要小矩阵或邻居 scatter；单侧 clamp 保证边界只排斥不吸引。 |
| 块 XPBD 直接小系统 | triangle strain、tetrahedral strain 内部 | 三角形应变把 `[E_xx, E_yy, E_xy]` 作为 3 维向量约束，解 3x3 系统；四面体应变把 `[E_xx, E_yy, E_zz, E_xy, E_xz, E_yz]` 作为 6 维向量约束，解 6x6 系统。 | 拉伸、剪切和体形变在同一个单元内强耦合，拆成独立标量会破坏材料响应；小矩阵直接解成本低、局部性好。 |
| Shape matching 直接投影 | shape-matching asset | 对每个 group 计算当前粒子云到 rest-local offset 的最佳旋转，用 polar decomposition 得到旋转矩阵，再按 stiffness 把粒子拉向旋转后的 rest shape。 | 适合刚体或弱整体变形资产；不需要标量 lambda，计算简单，能快速保持整体形状。 |

图着色 GS 的细节是：先在构建阶段给约束分配 color，保证同一 color 中任意两个约束不会写同一个粒子。求解时执行：

```text
for color in colors:
  parallel for constraint in color:
    compute C, grad C
    compute delta_lambda
    x <- x + delta_x
```

这样同一 color 内可以并行，color 之间保持 GS 的“立即使用最新位置”特性。并行度来自每个 color 内的约束数量：如果一个弹性网格有 `M` 个约束，被分成 `K` 个 color，那么一次 GS 迭代会顺序执行 `K` 个 color batch；每个 batch 内部的约束由 CUDA 并行处理。理想情况下，每个 color 约有 `M / K` 个约束可并行；实际并行度还受颜色分布是否均匀、kernel launch 开销、GPU occupancy 和约束计算量影响。

图着色会影响并行度。颜色越少，顺序 batch 越少，每个 batch 的并行工作量越大；颜色越多，越接近细粒度串行 GS，batch 之间同步次数也越多。当前项目只有在拓扑固定的约束上使用图着色 GS，因为这些约束的邻接关系不会随时间变化，颜色可以在构建阶段一次生成，后续每个 step 复用。对于流体密度或动态粒子接触，如果每轮都重新着色，成本会很高，所以这些约束改用 Jacobi/scatter。

图着色对数值结果有影响，但影响是受控的。同一个 color 内的约束被设计成不共享粒子，因此这些约束的位置更新彼此独立，理论上并行执行和任意顺序串行执行等价。不同 color 之间仍然是顺序执行，后一个 color 会看到前一个 color 已经投影后的位置，所以它保留了 GS 的主要收敛特性。和完全串行 GS 相比，差别来自 color 顺序、浮点舍入、非线性约束线性化点以及有限迭代次数；因此不同 coloring 或不同 color 顺序可能导致小的轨迹差异，但不会改变约束定义。迭代次数和 substep 足够时，结果会趋向同一类约束满足状态。

选择图着色 GS 的原因是它在稳定性和并行度之间比较平衡。纯串行 GS 收敛快，但几乎不能利用 GPU；纯 Jacobi 并行度高，但同一轮内所有约束都基于旧位置，刚度高时往往需要更多迭代，弹性体也更容易显得软。图着色 GS 对固定拓扑弹性约束很合适：它避免并行写冲突，同时比 Jacobi 更快传递局部修正，能让距离、三角形应变和四面体应变在较少迭代下表现出更高刚度。

Jacobi / scatter-apply 的细节是：

```text
clear position_delta
parallel for constraint:
  compute C, grad C from current x
  compute delta_lambda
  atomic_add position_delta for affected particles
parallel for particle:
  x <- x + relaxation * accumulated_delta
```

它的优点是并行度高，特别适合流体密度这种“每个粒子约束影响许多邻居”的情况，也适合每轮都重新生成的 particle-pair contact。缺点是同一轮内所有约束看到的是同一批旧位置，不像 GS 那样立刻使用别的约束刚刚修正后的结果，因此需要更多迭代、SOR/relaxation 或更小 substep 来获得相同的约束满足程度。

块 XPBD 的细节是把一个单元内多个应变分量一起求解。以三角形为例，求解器先计算三角形当前变形梯度 `F`，得到 Green strain 分量 `C = [E_xx, E_yy, E_xy]`，再累积局部系统：

```text
G = sum_i w_i J_i J_i^T
system = (I + gamma) G + alpha
rhs = -C - alpha lambda - gamma D
delta_lambda = inverse(system) rhs
delta_x_i = w_i J_i^T delta_lambda
```

四面体同理，只是 `C` 有 6 个分量，局部系统是 6x6。它本质上仍是 XPBD，只是把标量 `delta_lambda` 推广成向量 `delta_lambda`，因此能在一个约束内同时处理多个耦合的材料模式。

因此，当前选择不是“GS 或 Jacobi 二选一”，而是按约束结构选择求解器：拓扑固定、共享关系可预处理的弹性/距离约束优先用图着色 GS；邻域动态、数量巨大、冲突频繁的流体密度和粒子接触用 Jacobi/scatter；单元内部多自由度强耦合的 FEM 应变用块 XPBD 小系统；整体保形资产用 shape matching 直接投影。这种混合策略牺牲了一些算法统一性，但更符合 CUDA 并行和流固耦合场景的实际需求。

因此，本项目的约束求解并不是“强行设置一个目标位置”，而是“反复线性化当前约束误差，求局部 `delta_lambda`，再投影位置”。这种方法牺牲了一次性全局精确解，换来稳定性、统一性和 CUDA 并行友好性；它适合当前的实时 XPBD 流固耦合目标，但也意味着密度、接触和弹性之间的满足程度依赖迭代次数、substep、compliance、kernel 半径和并行批处理方式。

## 2. 一般约束在本代码中的求解方法

### 2.1 约束求解的输入和输出

在本项目中，一个普通 XPBD 约束的输入不是力，而是当前位置 `x` 上的约束误差 `C(x)`、约束梯度 `grad C`、粒子逆质量 `w`、compliance、阻尼参数和累计拉格朗日乘子 `lambda`。求解器输出的是位置修正 `delta_x`，直接修改粒子位置。

因此当前代码的基本求解思想是：

```text
预测位置 x*
  -> 计算约束误差 C(x*)
  -> 计算约束梯度 grad C
  -> 用 XPBD 公式求 delta_lambda
  -> 把 delta_lambda 转成粒子位置修正 delta_x
  -> 多约束、多轮迭代后得到 x_{n+1}
```

这和传统显式力积分不同。显式力法通常先得到力，再得到加速度、速度和位置；本项目的 XPBD 路径是先预测位置，再在位置层面投影约束。

### 2.2 标量约束的统一更新公式

对于标量约束 `C(x)`，当前 distance、static contact、particle-pair contact 和 density lambda 计算都使用同一类 XPBD 更新。设：

```text
alpha = compliance / dt^2
beta_tilde = dt^2 * damping_beta
gamma = alpha * beta_tilde / dt
```

其中 `alpha` 是 XPBD compliance 缩放项，`gamma` 是阻尼项进入约束更新后的系数。再定义：

```text
G = sum_i w_i * |grad_i C|^2
D = sum_i grad_i C dot (x_i - x_prev_i)
```

当前代码中的阻尼版标量 XPBD 更新为：

```text
delta_lambda =
    (-C(x) - alpha * lambda - gamma * D) /
    ((1 + gamma) * G + alpha)
```

然后对每个参与约束的粒子执行：

```text
delta_x_i = w_i * grad_i C * delta_lambda
x_i <- x_i + delta_x_i
lambda <- lambda + delta_lambda
```

当 `damping_beta = 0` 时，`gamma = 0`，该式退化为普通 XPBD compliant constraint 更新：

```text
delta_lambda =
    (-C(x) - alpha * lambda) /
    (sum_i w_i * |grad_i C|^2 + alpha)
```

阻尼项的作用不是全局衰减速度，而是沿约束梯度方向抑制高频振荡。也就是说，只有会改变 `C(x)` 的相对运动会被阻尼项影响。

### 2.3 单侧约束的处理

接触约束和流体密度约束都是单侧约束。它们只在违反条件时推开粒子，不负责把粒子拉回目标距离或目标密度。

对于 contact，代码先按普通 XPBD 公式计算 `delta_lambda`，再进行非负 clamp：

```text
lambda_old = lambda
lambda_new = max(lambda_old + delta_lambda, 0)
delta_lambda = lambda_new - lambda_old
lambda = lambda_new
```

这个 clamp 保证接触只产生排斥，不产生吸引。对于 density，代码把密度约束值写成：

```text
C_i = max(rho_i / rho_0 - 1, 0)
```

因此只有 `rho_i > rho_0` 的过密区域会被分离，低密度自由表面不会被强制吸回满邻域。

### 2.4 块约束的求解方法

triangle strain 和 tetrahedral strain 不是单个标量约束，而是一个局部单元上的向量约束：

```text
C(x) in R^m
```

其中三角形单元 `m = 3`，四面体单元 `m = 6`。代码对这类约束使用块 XPBD 更新。设 `J_i = dC / dx_i`，则：

```text
G = sum_i w_i * J_i * J_i^T
alpha = compliance_matrix / dt^2
gamma = alpha * (dt * damping_beta)
D = sum_i J_i * (x_i - x_prev_i)
```

块约束求解线性系统：

```text
system = (I + gamma) * G + alpha
rhs = -C(x) - alpha * lambda - gamma * D
delta_lambda = inverse(system) * rhs
```

然后对每个粒子应用：

```text
delta_x_i = w_i * J_i^T * delta_lambda
x_i <- x_i + delta_x_i
lambda <- lambda + delta_lambda
```

这里的 `lambda`、`delta_lambda`、`C` 都是向量，`alpha`、`gamma`、`system` 都是矩阵。这样做可以让一个三角形或四面体单元内部的多个应变分量同时求解，而不是拆成几个互相独立的标量约束。

### 2.5 CUDA 并行下的约束批处理

论文中的 PBD/XPBD 常以 Gauss-Seidel 风格描述：一个约束修正粒子位置后，后续约束立即看到最新位置。但在 CUDA 上，如果多个约束同时写同一个粒子，会产生写冲突。当前代码采用了几种受控近似：

- distance、triangle strain、tetra strain 使用 graph coloring。同一颜色批次内尽量避免约束写同一粒子，从而保持接近 Gauss-Seidel 的更新语义。
- particle-pair contact 使用 Jacobi 风格累加。每个 contact 先计算自己的修正，原子累加到粒子，再按贡献数量平均应用。
- density 使用并行 scatter。每个流体密度约束计算自己的 `delta_lambda`，把位置修正累加到流体和参与密度支持的固体粒子，再用 `density_sor` 统一缩放应用。
- static contact 是单粒子约束，可以直接按接触法向修正对应粒子。

这些处理是为了让约束求解可以在 Taichi CUDA kernel 中并行执行。它们不改变“预测位置 + 约束投影”的基本算法，但会影响收敛速度和数值表现。因此代码中保留了 overflow、density error、contact violation 等诊断指标，用于判断当前迭代和容量设置是否可信。

### 2.6 Shape Matching 的特殊性

`ShapeMatchingConstraints` 是一个例外。它参考 UPP 中的 shape matching 刚体/弱变形体方法，不使用上面的标量或块 XPBD lambda 公式。它先根据当前粒子分布和 rest-local offset 求最佳刚体旋转，再把粒子拉向目标形状：

```text
goal_i = center + R * q_i
x_i <- x_i + stiffness * (goal_i - x_i)
```

因此 shape matching 当前没有 compliance、lambda 和 damping_beta。它的软硬程度由 `stiffness` 控制：`stiffness = 1` 更接近刚体投影，`stiffness < 1` 表示弱变形。

## 3. 本代码构建的约束与完整公式

### 3.1 构建入口与约束清单

`Scene.build()` 会把高层 spec 展开为全局粒子状态和约束对象。当前代码构建或生成的主要约束包括：

```text
FluidDensityConstraints            流体密度约束
DistanceConstraints                距离约束
ContactConstraints                 粒子-静态/运动学 box 接触
ParticlePairContactConstraints     粒子-粒子接触
ShapeMatchingConstraints           刚体/弱变形体 shape matching
TriangleStrainConstraints          三角形 StVK 应变约束
TetrahedralStrainConstraints       四面体 StVK 应变约束
```

这些约束由不同的场景 spec 触发构建。例如 `FluidBlockSpec` 会创建流体粒子和 density 参数，`ElasticBoxSpec` 会生成 distance stretch/bend 约束，mesh asset 可以生成 shape matching 约束，三角壳或四面体壳会生成 triangle/tetra strain 约束，`ParticlePairContactSpec` 会生成 phase-aware 粒子接触规则。

### 3.2 流体密度约束

流体密度约束为每个 fluid phase 粒子建立一个单侧密度约束。当前代码使用 poly6 kernel 估计密度，用 spiky kernel gradient 计算修正方向。

代码中的 poly6 kernel 为：

```text
W(r, h) =
    1.566681471060845 * (h^2 - |r|^2)^3 / h^9,  if |r| < h
    0,                                           otherwise
```

spiky gradient 为：

```text
grad W(r, h) =
    -14.32394487827058 * (h - |r|)^2 / h^6 * r / |r|,  if 0 < |r| < h
    0,                                                 otherwise
```

密度估计包括流体邻居和可选固体密度支持：

```text
rho_i =
    m_f * W(0, h)
  + sum_{j in fluid, j != i} m_f * W(x_i - x_j, h)
  + sum_{j in solid} s_j * m_s * W(x_i - x_j, h)

s_j = solid_density_scale * density_support_scale_j
```

密度约束值为：

```text
C_i = max(rho_i / rho_0 - 1, 0)
```

对邻居 `j`，代码采用如下梯度约定：

```text
g_ij = m_j * grad W(x_i - x_j, h) / rho_0

grad_i C_i += g_ij
grad_j C_i = -g_ij
```

如果 `j` 是固体密度支持粒子，则：

```text
g_ij = s_j * m_s * grad W(x_i - x_j, h) / rho_0
```

对应 XPBD 阻尼更新为：

```text
alpha = density_compliance / dt^2
beta_tilde = dt^2 * density_damping_beta
gamma = alpha * beta_tilde / dt

G = w_i * |grad_i C_i|^2 + sum_j w_j * |grad_j C_i|^2
D = grad_i C_i dot (x_i - x_prev_i)
  + sum_j grad_j C_i dot (x_j - x_prev_j)

delta_lambda_i =
    (-C_i - alpha * lambda_i - gamma * D) /
    ((1 + gamma) * G + alpha)
```

位置修正会 scatter 到流体和参与密度支持的固体粒子：

```text
delta_x_i += w_i * grad_i C_i * delta_lambda_i
delta_x_j += w_j * grad_j C_i * delta_lambda_i
```

流体-流体邻居还可以加入 PBF artificial pressure：

```text
delta_q = artificial_pressure_delta_q * h
s_corr = -artificial_pressure_k * (W(x_i - x_j, h) / W(delta_q, h))^4
```

当前并行实现中，每个 density constraint 方向加入 `0.5 * s_corr`，因为同一对粒子会在 `i` 和 `j` 两个密度约束中分别处理。最后累积修正通过 `density_sor` 缩放应用：

```text
x_i <- x_i + density_sor * accumulated_delta_x_i
```

### 3.3 距离约束

距离约束用于粒子链、程序化弹性盒、stretch/bend 稳定项等。对粒子 `i, j`：

```text
d = x_i - x_j
l = |d|
n = d / l
C(x_i, x_j) = l - L_0
grad_i C = n
grad_j C = -n
```

阻尼投影项为：

```text
D = n dot ((x_i - x_prev_i) - (x_j - x_prev_j))
G = w_i + w_j
alpha = compliance / dt^2
beta_tilde = dt^2 * damping_beta
gamma = alpha * beta_tilde / dt
```

XPBD 更新为：

```text
delta_lambda =
    (-C - alpha * lambda - gamma * D) /
    ((1 + gamma) * G + alpha)

x_i <- x_i + w_i * n * delta_lambda
x_j <- x_j - w_j * n * delta_lambda
lambda <- lambda + delta_lambda
```

该约束是双侧约束，既可以拉近也可以推远，用于保持目标长度 `L_0`。

### 3.4 静态/运动学 box 接触约束

box contact 生成的是粒子到半空间的单侧约束。每个 contact 存储法向 `n` 和 offset：

```text
C(x_i) = n dot x_i - offset >= 0
grad_i C = n
```

阻尼投影项为：

```text
D = n dot (x_i - x_prev_i)
G = w_i
alpha = compliance / dt^2
beta_tilde = dt^2 * damping_beta
gamma = alpha * beta_tilde / dt
```

先计算：

```text
delta_lambda =
    (-C - alpha * lambda - gamma * D) /
    ((1 + gamma) * G + alpha)
```

再执行单侧 clamp：

```text
lambda_new = max(lambda + delta_lambda, 0)
delta_lambda = lambda_new - lambda
lambda = lambda_new
```

位置修正为：

```text
x_i <- x_i + w_i * n * delta_lambda
```

### 3.5 粒子-粒子接触约束

particle-pair contact 用于 fluid-solid、solid-solid 等动态粒子接触。对粒子 `i, j`：

```text
d = x_i - x_j
l = |d|
n = d / l
rest_distance = radius_i + radius_j
C(x_i, x_j) = l - rest_distance >= 0
grad_i C = n
grad_j C = -n
```

阻尼项与距离约束相同：

```text
D = n dot ((x_i - x_prev_i) - (x_j - x_prev_j))
G = w_i + w_j
alpha = compliance / dt^2
beta_tilde = dt^2 * damping_beta
gamma = alpha * beta_tilde / dt
```

XPBD 更新为：

```text
delta_lambda =
    (-C - alpha * lambda - gamma * D) /
    ((1 + gamma) * G + alpha)
```

然后做单侧 clamp：

```text
lambda_new = max(lambda + delta_lambda, 0)
delta_lambda = lambda_new - lambda
lambda = lambda_new
```

每个 contact 的修正为：

```text
delta_x_i =  w_i * n * delta_lambda
delta_x_j = -w_j * n * delta_lambda
```

当前并行实现不会立刻写回，而是把所有接触修正累加到粒子，再按贡献次数平均：

```text
x_i <- x_i + sum(delta_x_i) / contact_count_i
```

这样避免 CUDA 并行写冲突，但收敛行为和串行 Gauss-Seidel 会有差异。

### 3.6 Shape Matching 约束

shape matching 用于 mesh asset 采样后的刚体和弱变形体。它保存每个粒子的 rest-local offset：

```text
q_i = x_i^rest - center^rest
```

每次求解先计算当前质心：

```text
center = (1 / N) * sum_i x_i
```

再构造协方差矩阵：

```text
A = sum_i (x_i - center) * q_i^T
```

通过 polar decomposition 得到最佳旋转：

```text
A = R * S
```

目标位置和投影为：

```text
goal_i = center + R * q_i
x_i <- x_i + stiffness * (goal_i - x_i),  if inv_mass_i > 0
```

当前 shape matching 不使用 XPBD compliance、lambda 或 damping_beta。它的控制参数是 `stiffness`，用于在刚体保持和小变形之间插值。

### 3.7 三角形 StVK 应变约束

triangle strain 用于 2D 三角 FEM 或三角壳。对一个三角形单元，代码存储三个顶点的 rest gradient：

```text
g_a = (g_ax, g_ay)
g_b = (g_bx, g_by)
g_c = (g_cx, g_cy)
```

当前形变基向量为：

```text
f_0 = x_a * g_ax + x_b * g_bx + x_c * g_cx
f_1 = x_a * g_ay + x_b * g_by + x_c * g_cy
```

约束向量是 Green strain 的三个分量：

```text
C =
[
  0.5 * (f_0 dot f_0 - 1),
  0.5 * (f_1 dot f_1 - 1),
  0.5 * (f_0 dot f_1)
]
```

对任一顶点 `p`，其 rest gradient 为 `g_p = (g_px, g_py)`，三个约束分量的梯度为：

```text
grad_p C_xx = f_0 * g_px
grad_p C_yy = f_1 * g_py
grad_p C_xy = 0.5 * (f_1 * g_px + f_0 * g_py)
```

把三组梯度组成局部 Jacobian 后，代码使用 3x3 块 XPBD：

```text
G = sum_p w_p * J_p * J_p^T
alpha = compliance_matrix / dt^2
gamma = alpha * (dt * damping_beta)
D = sum_p J_p * (x_p - x_prev_p)

system = (I + gamma) * G + alpha
rhs = -C - alpha * lambda - gamma * D
delta_lambda = inverse(system) * rhs

x_p <- x_p + w_p * J_p^T * delta_lambda
lambda <- lambda + delta_lambda
```

这里 `lambda` 和 `delta_lambda` 是三维向量，`compliance_matrix` 允许不同应变分量使用不同 compliance。

### 3.8 四面体 StVK 应变约束

tetrahedral strain 是 triangle strain 的 3D 对应形式。对一个四面体单元，四个顶点 rest gradient 为：

```text
g_p = (g_px, g_py, g_pz)
```

当前形变基向量为：

```text
f_0 = sum_p x_p * g_px
f_1 = sum_p x_p * g_py
f_2 = sum_p x_p * g_pz
```

约束向量是 Green strain 的六个分量：

```text
C =
[
  0.5 * (f_0 dot f_0 - 1),
  0.5 * (f_1 dot f_1 - 1),
  0.5 * (f_2 dot f_2 - 1),
  0.5 * (f_0 dot f_1),
  0.5 * (f_0 dot f_2),
  0.5 * (f_1 dot f_2)
]
```

对任一顶点 `p`，代码构造 6x3 Jacobian：

```text
J_p =
[
  f_0 * g_px,
  f_1 * g_py,
  f_2 * g_pz,
  0.5 * (f_1 * g_px + f_0 * g_py),
  0.5 * (f_2 * g_px + f_0 * g_pz),
  0.5 * (f_2 * g_py + f_1 * g_pz)
]
```

然后使用 6x6 块 XPBD：

```text
G = sum_p w_p * J_p * J_p^T
alpha = compliance_matrix / dt^2
gamma = alpha * (dt * damping_beta)
D = sum_p J_p * (x_p - x_prev_p)

system = (I + gamma) * G + alpha
rhs = -C - alpha * lambda - gamma * D
delta_lambda = solve(system, rhs)

x_p <- x_p + w_p * J_p^T * delta_lambda
lambda <- lambda + delta_lambda
```

这里 `lambda` 和 `delta_lambda` 是六维向量。当前代码用局部 6x6 线性求解器求 `delta_lambda`，并按 graph color 批次并行处理四面体。

### 3.9 约束构建与状态字段的关系

所有约束最终都作用在 `SimulationState` 的粒子字段上：

```text
x                      当前粒子位置
x_prev                 上一子步位置，用于速度更新和阻尼投影
v                      粒子速度
inv_mass               逆质量，0 表示固定或运动学粒子
phase                  粒子类型标签，用于密度和接触过滤
body_id                资产或刚体分组，用于忽略同一 body 自碰撞
density_support_scale  固体粒子参与流体密度支持的权重
```

`Scene.build()` 的作用是把 fluid block、procedural soft body、mesh asset、collider 和 contact spec 统一转换成这些粒子字段与约束参数。求解阶段不再关心对象是不是“杯子”或“水”，只关心哪些粒子、哪些约束、哪些 phase pair 和哪些控制器参与当前 step。

## 4. 三种弹性约束对应的资产加载方式

### 4.1 资产加载的共同入口

当前项目里，mesh 资产不会直接进入 XPBD solver。资产加载的共同目标是把外部三角网格转换成 `SimulationState` 中的粒子，并根据不同弹性表示生成对应的约束参数。

共同流程是：

```text
mesh file
  -> trimesh.load(process=False)
  -> 如果是 trimesh.Scene，则 concatenate 成单个 Trimesh
  -> 检查 vertices / faces 非空
  -> 按 AssetTransform 做 scale / rotation / translation
  -> 生成粒子、质量、phase、body_id、density_support_scale
  -> 构建对应的弹性约束
```

其中 `AssetTransform` 提供：

```text
translation
rotation_euler
scale
linear_velocity
angular_velocity
```

不同弹性约束的差异主要在“如何把 mesh 转成粒子拓扑”和“如何从材料参数生成约束参数”。

### 4.2 Shape Matching 资产：粒子采样后保持整体形状

Shape matching 对应 `Scene.add_rigid_asset(...)` 和 `Scene.add_deformable_asset(...)`。这条路径适合把一个 mesh asset 表示为粒子刚体或弱变形体。

加载流程是：

```text
add_rigid_asset / add_deformable_asset
  -> ShapeMatchingAssetSpec
  -> sample_mesh_particles(path, sampling_mode, spacing, transform)
  -> 生成 world_positions 和 local_positions
  -> 写入 SimulationState
  -> 对 dynamic 资产生成 ShapeMatchingConstraintSpec
```

采样模式有两种：

```text
solid:
    要求 mesh watertight
    使用 trimesh.voxelized(pitch=spacing).fill().points
    采样体内部粒子，更接近 UPP 中非凸刚体的 solid particle 表示

surface:
    按三角面重采样
    用 spacing 网格去重
    适合开口杯子、薄壳或非 watertight 资产
    是对 solid voxelization 的工程近似
```

粒子属性构建方式：

```text
motion in ("fixed", "kinematic"):
    inv_mass = 0

motion == "dynamic":
    inv_mass = 1 / particle_mass

phase = spec.phase
body_id = 同一资产共享一个新 body_id
density_support_scale = 1 if participates_in_fluid_density else 0
```

如果资产是 dynamic 且 `shape_matching_stiffness > 0`，build 阶段会生成一个 shape matching group：

```text
particle_range = 当前资产粒子范围
stiffness = shape_matching_stiffness
rest_local_i = x_i^rest - center^rest
```

这条路径的特点是：mesh 的三角拓扑不会直接参与弹性求解。求解器只看到一组采样粒子和一个 shape matching group。`stiffness = 1` 时更接近刚体；`stiffness < 1` 时允许小变形，但不适合表达复杂局部大变形。

### 4.3 Triangular Shell 资产：mesh 表面三角形转为 2D 应变约束

Triangular shell 对应 `Scene.add_triangular_shell_asset(...)`。这条路径保留 mesh 的表面三角拓扑，把每个三角面转换为 `TriangleStrainConstraints`，适合薄壳、杯壁表面和开口容器。

加载流程是：

```text
add_triangular_shell_asset
  -> TriangularShellAssetSpec
  -> triangular_shell_from_mesh(path, transform, cluster_pitch, max_edge_length)
  -> 得到 positions 和 faces
  -> 每个 face 生成一个 triangle strain constraint
  -> 可选生成 bending distance constraints
```

`triangular_shell_from_mesh` 内部做了三件事：

```text
1. 加载 mesh，并应用 scale
2. 如果 cluster_pitch > 0，则合并附近顶点、删除退化面、去重面
3. 如果 max_edge_length > 0，则细分过长边，限制输出三角形尺寸
4. 最后应用 rotation 和 translation
```

每个三角面会被转换为局部 2D 单元。代码先在三角面所在平面建立局部坐标系：

```text
u = normalize(edge_ab)
n = normalize(edge_ab cross edge_ac)
v = n cross u
```

然后把三角形投影到局部 `(u, v)` 平面，计算面积和 rest gradients。对每个有效三角面：

```text
area = surface triangle area
triangle_mass = density * area * thickness
每个顶点累加 triangle_mass / 3
compliance = inverse(material_stiffness) / (area * thickness)
damping_beta = spec.damping_beta
```

材料刚度由 Young's modulus 和 Poisson ratio 转换得到。当前三角壳使用 2D StVK 应变向量：

```text
C = [E_xx, E_yy, E_xy]
```

对应的材料刚度矩阵为：

```text
mu = E / (2 * (1 + nu))
lambda = E * nu / ((1 + nu) * (1 - 2 * nu))

K =
[
  [lambda + 2mu, lambda,       0],
  [lambda,       lambda + 2mu, 0],
  [0,            0,            2mu]
]

material_compliance = inverse(K)
```

底部固定规则为：

```text
bottom_y = min(position_y)
fixed_limit_y = bottom_y + max(cluster_pitch, thickness) * 1.5

if fix_bottom and position_y <= fixed_limit_y:
    inv_mass = 0
else:
    inv_mass = 1 / lumped_vertex_mass
```

如果 `bending_compliance > 0`，代码还会从相邻三角形中找共享边的对面顶点，生成额外的 bending distance constraints：

```text
两个三角形共享一条边
  -> 取这两个三角形的 opposite vertices
  -> 在 opposite vertices 之间加 distance constraint
```

这不是 triangle strain 本身的一部分，而是当前代码给薄壳补充弯曲阻力的轻量近似。

### 4.4 Tetrahedral Shell 资产：mesh 表面体素化后转为 3D 四面体应变约束

Tetrahedral shell 对应 `Scene.add_tetrahedral_shell_asset(...)`。这条路径把 mesh 表面体素化，然后把每个表面 voxel 拆成四面体，最终构建 `TetrahedralStrainConstraints`。它适合把薄壁资产表示成 3D 体弹性壳。

加载流程是：

```text
add_tetrahedral_shell_asset
  -> TetrahedralShellAssetSpec
  -> tetrahedralize_mesh_surface_shell(path, voxel_pitch, transform)
  -> mesh.voxelized(pitch=voxel_pitch)
  -> occupied surface voxels
  -> 每个 voxel 拆成 6 个 tetrahedra
  -> 每个 tetrahedron 生成一个 tetrahedral strain constraint
```

这里使用的是 peeled shell，而不是 solid fill：

```text
mesh.voxelized(pitch=voxel_pitch)
```

代码只保留与 mesh 表面相交的 voxel cell，没有调用 `.fill()` 填满体积。这样做的目的是让开口杯子这类 hollow asset 保持薄壳结构，而不是变成实心块。

每个 occupied voxel 会生成 8 个角点，并拆成 6 个四面体：

```text
(p000, p100, p110, p111)
(p000, p110, p010, p111)
(p000, p010, p011, p111)
(p000, p011, p001, p111)
(p000, p001, p101, p111)
(p000, p101, p100, p111)
```

角点会按 pitch 对齐去重，因此相邻 voxel 共享顶点。随后对每个四面体计算：

```text
volume
rest_gradients
orientation correction
```

如果四面体方向为负，代码会交换顶点顺序，使体积为正。

质量和 compliance 的构建方式为：

```text
tetrahedron_mass = density * volume
每个顶点累加 tetrahedron_mass / 4
compliance = inverse(material_stiffness) / volume
damping_beta = spec.damping_beta
```

四面体应变使用 3D StVK 六维应变向量：

```text
C = [E_xx, E_yy, E_zz, E_xy, E_xz, E_yz]
```

材料刚度矩阵为：

```text
mu = E / (2 * (1 + nu))
lambda = E * nu / ((1 + nu) * (1 - 2 * nu))

K =
[
  [lambda + 2mu, lambda,       lambda,       0,   0,   0],
  [lambda,       lambda + 2mu, lambda,       0,   0,   0],
  [lambda,       lambda,       lambda + 2mu, 0,   0,   0],
  [0,            0,            0,            4mu, 0,   0],
  [0,            0,            0,            0,   4mu, 0],
  [0,            0,            0,            0,   0,   4mu]
]

material_compliance = inverse(K)
```

这里剪切项使用 `4mu`，因为代码中的剪切分量是张量应变 `E_ij`，不是工程应变 `2E_ij`。

底部固定规则为：

```text
bottom_y = min(position_y)
fixed_limit_y = bottom_y + 0.75 * voxel_pitch

if fix_bottom and position_y <= fixed_limit_y:
    inv_mass = 0
else:
    inv_mass = 1 / lumped_vertex_mass
```

### 4.5 三条资产路径的对比

三种资产加载方式对应三种不同的弹性建模粒度：

| 路径 | 输入 mesh 如何变成自由度 | 约束类型 | 适合场景 | 主要限制 |
|---|---|---|---|---|
| Shape matching asset | solid/surface 粒子采样 | `ShapeMatchingConstraints` | 刚体、弱变形体、非凸资产 | 不表达复杂局部应变 |
| Triangular shell asset | 保留/简化/细分三角表面 | `TriangleStrainConstraints` + 可选 bending distance | 薄壳、开口杯壁、表面弹性 | 只有面内应变，厚度靠参数近似 |
| Tetrahedral shell asset | 表面 voxel peeled shell，voxel 拆四面体 | `TetrahedralStrainConstraints` | 3D 薄壁体弹性 | 粒子/四面体数量增长快，分辨率受 voxel_pitch 影响 |

因此，如果目标是“看起来像刚体但允许一点整体变形”，shape matching 最轻；如果目标是“杯壁表面可弯曲、可拉伸”，triangular shell 更直接；如果目标是“需要 3D 体弹性和更完整的局部形变”，tetrahedral shell 更合适，但计算量也更大。

## 5. 弹性容器建模算例与结论

本节用于汇报当前项目中几类弹性容器建模方式的实验观察。重点不是单独展示某一个倒水 demo，而是比较不同弹性约束对“可变形容器”的表达能力：保形 shape matching、2D 面单元纸杯、3D 三角壳杯壁、3D 四面体壳体。

### 5.1 用保形方式加载柔性体

第一类实验使用 shape matching 加载柔性体资产。mesh 资产先被采样为粒子，然后用一个整体 shape matching group 约束这些粒子保持原始形状。这样可以快速得到“整体上保持形状”的刚体或弱变形体，但它不显式构建杯壁粒子之间的局部拉伸、剪切和弯曲关系。

这种方式的关键问题是：柔性体粒子之间没有足够的局部结构关联。shape matching 会把整组粒子拉回一个最佳刚体或弱变形目标，但它不能像三角形或四面体应变约束那样描述相邻杯壁单元的局部形变能。当刚度不足时，液体压力和接触修正会直接冲开杯壁粒子，导致杯壁局部散开和液体泄露。

因此，本组实验的结论是：保形 shape matching 适合加载刚体或弱整体变形物体，但不适合建模可变形容器，尤其不适合模拟纸杯这类需要连续杯壁承载液体压力的场景。

<figure>
  <video src="accelerated_10s/3ds05_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-1a：shape matching 柔性杯。stiffness=0.5。</figcaption>
</figure>

<figure>
  <video src="accelerated_10s/3ds09_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-1b：shape matching 柔性杯。stiffness=0.9，液体穿透。</figcaption>
</figure>

### 5.2 引入杯壁形变能的 XPBD 弹性容器

第二类实验开始转向真正的弹性杯壁建模。核心思想是把纸杯杯壁的形变能引入 XPBD 方法：不再只让一组粒子保持整体形状，而是把杯壁离散成三角形面单元或四面体体单元，并对每个单元建立应变约束。这样杯壁的拉伸、剪切、弯折或体形变都能通过 XPBD 约束参与求解。

#### 5.2.1 2D 倒水示例

2D 倒水示例用于说明方法的基本有效性。在二维场景中，纸杯杯壁被离散成三角形弹性单元，液体粒子通过密度约束和接触约束与杯壁交互。相比 shape matching，这种方法显式引入了杯壁局部形变能，因此液体不再只是推散一组无关联粒子，而是需要克服杯壁单元的弹性约束。

本组实验说明：将杯壁形变能写入 XPBD 约束后，可以建模可变形杯壁，并能观察到刚度变化对杯壁形态和倒水结果的影响。

<figure>
  <video src="accelerated_10s/2d1e5_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-2a：2D 杯子倒水。杨氏模量 1e5，杯壁剧烈形变。</figcaption>
</figure>

<figure>
  <video src="accelerated_10s/2d1e6_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-2b：2D 杯子倒水。杨氏模量 1e6，杯壁产生形变。</figcaption>
</figure>

<figure>
  <video src="accelerated_10s/2d1e7_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-2c：2D 杯子倒水。杨氏模量 1e7。</figcaption>
</figure>

#### 5.2.2 3D 面建模示例：Triangular Shell 容器

第一个 3D 示例使用面建模，也就是 triangular shell asset。mesh 表面被保留为三角形壳，每个三角形面片建立 StVK 应变约束，并可选加入 bending distance 约束作为弯曲近似。

当杯壁刚度较大时，三角壳容器可以稳定承接液体，杯壁保持连续，整体效果比较真实。液体与杯壁之间的接触不再表现为“冲散粒子”，而是表现为流体压力作用在连续弹性壳上。

当杯壁刚度较小时，三角壳会出现明显弯折和侧壁变形。这种现象比较符合纸杯的特征：纸杯不是均匀实心弹性块，而是薄壁结构，受到液体冲击或重力时更容易发生局部弯曲、折皱和开口变形。

因此，本组实验的结论是：3D 面建模更适合模拟常见纸杯或薄壁容器。它在刚度大时能够稳定仿真，在刚度小时也能表现出合理的薄壁弯折特征。

<figure>
  <video src="accelerated_10s/3dts1e-3_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-3a：3D 面建模容器。杨氏模量 1e7，bending-compliance 1e-3，杯壁有弯折。</figcaption>
</figure>

<figure>
  <video src="accelerated_10s/3dts1e-4_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-3b：3D 面建模容器。杨氏模量 1e7，bending-compliance 1e-4。</figcaption>
</figure>

#### 5.2.3 3D 体建模示例：Tetrahedral Shell 容器

第二个 3D 示例使用体建模，也就是 tetrahedral shell asset。mesh 表面先被体素化为 peeled shell，再把每个表面 voxel 拆成四面体，最后对四面体建立 3D StVK 应变约束。

这种方法能够表达三维体弹性，局部形变比 shape matching 更有物理结构，也比单纯三角面多了体积方向的约束。但从当前实验观察看，tetrahedral shell 整体更接近一块弹性物体，而不是常见的薄壁纸杯或塑料杯。它的形变更像弹性实体壳，杯壁的纸杯式弯折特征不如 triangular shell 明显。

因此，本组实验的结论是：3D 体建模适合需要体弹性响应的物体，但不太适合模拟常见薄壁容器。对于纸杯这类以表面弯折和局部屈曲为主的对象，面建模目前更符合目标现象。

<figure>
  <video src="accelerated_10s/3dtr1e7_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-4a：3D 体建模容器。杨氏模量 1e7。</figcaption>
</figure>

<figure>
  <video src="accelerated_10s/3dtr1e5_10s.mp4" controls muted playsinline preload="metadata" width="720"></video>
  <figcaption>图 5-4b：3D 体建模容器。杨氏模量 1e5。</figcaption>
</figure>


### 5.3 小结

从四组实验可以得到当前阶段的建模判断：

- 保形 shape matching 资产加载最轻量，但只适合刚体或弱整体变形，不适合承压可变形容器。
- 2D 三角形弹性杯壁验证了“把杯壁形变能写入 XPBD 约束”这一方向是有效的。
- 3D triangular shell 是当前最适合纸杯/薄壁容器的路径，高刚度下稳定，低刚度下会出现符合直觉的杯壁弯折。
- 3D tetrahedral shell 可以表达体弹性，但更像弹性实体，不是当前常见容器建模的最佳选择。

## 6. 液体压缩误差与体积变化分析

本节把液体“体积变化”的主分析量定义为压缩误差，而不是直接使用 `sph_volume = sum(m / rho_i)`。原因是当前 XPBD/PBD 流体算法选择的是局部密度约束：

```text
C_i = max(rho_i / rho_0 - 1, 0)
```

该约束只在粒子局部密度高于静止密度时产生排斥修正。低密度区域，尤其是自由表面和颗粒分离区域，不会被主动拉回。因此 `sum(m / rho_i)` 会把低密度自由表面解释成很大的体积膨胀，它适合作为诊断量，但不适合作为当前算法的主误差指标。

本节采用的压缩体积和压缩误差为：

```text
V_0 = N m / rho_0
V_c(t) = sum_i m / max(rho_i(t), rho_0)
e_c(t) = 1 - V_c(t) / V_0
```

其中 `V_c / V_0 = 1` 表示没有压缩误差，`e_c > 0` 表示发生了压缩。由于分母中使用 `max(rho_i, rho_0)`，低密度自由表面不会被计入“体积膨胀”，这样更贴近当前密度约束实际能控制的物理量。

### 6.1 参数对比实验结果

实验对象为 `src/examples/square_box_pour_elastic_box_2d`，使用单因素扫描考察 density compliance 和 kernel 半径对倒水过程中液体压缩误差的影响。基线参数为：

```text
fluid_radius = 0.005
density_compliance = 1e-6
kernel_radius = 0.020
fluid_mass = 0.001
steps = 180
sample_every = 10
```

实验脚本为 `src/examples/square_box_pour_elastic_box_2d/volume_sweep.py`。完整数据输出在 `outputs/square_box_pour_elastic_box_2d/volume_sweep/full_180_summary_20260607_221859.csv`。

| 扫描参数 | 参数值 | 最终压缩误差 | 最大压缩误差 |
|---|---:|---:|---:|
| density_compliance | 0 | 1.02% | 11.23% |
| density_compliance | 1e-7 | 1.29% | 11.39% |
| density_compliance | 1e-5 | 4.66% | 20.16% |
| density_compliance | 1e-4 | 16.07% | 44.81% |
| kernel_radius | 0.016 | 2.20% | 17.73% |
| kernel_radius | 0.024 | 0.79% | 9.05% |
| kernel_radius | 0.030 | 0.30% | 4.93% |

从压缩误差看，density compliance 和 kernel 半径是最敏感的两个参数。前者决定密度约束的硬度，后者决定 SPH 密度估计的邻域尺度。

### 6.2 Density Compliance 引入的压缩

XPBD 中的 compliance 可以理解为约束的柔度。对于密度约束，`compliance = 0` 时约束更接近硬不可压缩投影；`compliance > 0` 时，密度约束不再要求每次迭代都完全消除 `rho_i / rho_0 - 1`，而是允许一定约束误差残留。

从能量角度看，较大的 density compliance 等效于给不可压缩条件引入一个可压缩的弹性能。这样做可以提升数值稳定性，但代价是液体会出现不正确的压缩。实验中 `density_compliance = 1e-4` 时，最终压缩误差达到 16.07%，过程中最大压缩误差达到 44.81%；而 `density_compliance = 0` 和 `1e-7` 的最大压缩误差约为 11%。这说明 compliance 过大时，算法允许液体在倒水冲击和容器接触中被明显压缩。

### 6.3 Kernel 半径带来的密度估计误差

密度约束依赖 SPH kernel 对邻域密度的估计。kernel 半径过小，会导致邻居数量不足，密度估计噪声变大，局部压缩误差更容易出现；本实验中 `kernel_radius = 0.016` 的最大压缩误差为 17.73%，高于基线的 12.64%。

kernel 半径增大后，密度估计更平滑，压缩误差会下降。例如 `kernel_radius = 0.024` 的最大压缩误差下降到 9.05%，`kernel_radius = 0.030` 下降到 4.93%。但这不意味着 kernel 半径越大越真实。完整输出中的 `sph_volume` 诊断量显示，过大的 kernel 会过度平滑自由表面和稀疏区域，使 `sum(m / rho_i)` 出现明显膨胀。因此 kernel 半径需要在“压缩误差”和“自由表面密度估计偏差”之间折中。

### 6.4 粒子倾向分离而非聚合的原因

当前流体约束选择密度作为主约束，且写成单侧形式：

```text
C_i = max(rho_i / rho_0 - 1, 0)
```

这个选择意味着粒子一旦局部压缩就会被排开；但当局部密度低于 `rho_0` 时，约束不会产生吸引，也不会驱动粒子重新聚合。换句话说，算法有“抗压缩”的机制，却没有对应的“抗分离”机制。

这也是倒水过程中容易观察到液体颗粒分离、自由表面变稀、`sph_volume` 偏大的重要原因之一。当前实现包含密度约束、接触约束和可选人工压力项，但还没有把表面能作为独立约束加入求解。表面能或表面张力约束有潜力补上这部分缺失：它可以在自由表面提供聚合作用，使粒子在不发生过密压缩时仍倾向于形成连续液面，从而提高体积诊断和视觉结果的准确性。
