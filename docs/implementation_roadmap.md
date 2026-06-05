# CUDA Taichi XPBD 实现路线

## 1. 当前起点

项目当前已经具备：

- Git 仓库。
- 两篇 XPBD / unified particle 参考论文。
- 本地 Taichi API 文档。
- `AGENTS.md` 项目开发约定。
- CUDA-first 的 `verify_taichi.py` 环境验证脚本。
- 总体工程规划文档：`docs/3d_xpbd_simulation_plan.md`。

接下来进入代码实现阶段。实现目标不是直接写完整倒水场景，而是先完成可验证、可扩展的 CUDA Taichi XPBD 最小闭环。

## 2. 实现原则

### 2.1 CUDA-first

所有主要仿真入口都应使用：

```python
ti.init(arch=ti.cuda, enable_fallback=False, offline_cache=False)
```

禁止在主路径中静默 fallback 到 CPU。CPU 只用于用户明确要求的调试、对照或降级实验。

### 2.2 新 Taichi API 先查文档

使用每个新的 Taichi API 前，先查：

```text
docs/taichi_api/
```

本地文档不够时，再查官方 Taichi 文档。不要凭记忆写 API。

### 2.3 核心代码保持通用

`src/xpbd/` 里不出现杯子、水、倒水等场景专用概念。核心库只处理：

- particle state
- body
- material
- constraint
- collision
- controller
- probe
- solver

杯子倒水只放在 `src/examples/pouring_cups_3d/`。

### 2.4 高频逻辑进入 Taichi kernel

Python 只负责：

- 配置加载。
- 场景组装。
- 初始化数据。
- 启动仿真。
- 低频输出。

这些逻辑必须放进 Taichi kernel：

- 积分。
- 约束求解。
- spatial hash。
- 邻居搜索。
- 密度计算。
- 接触生成。
- 接触求解。

## 3. 推荐目录骨架

第一阶段创建以下目录：

```text
src/
  xpbd/
    core/
      __init__.py
      state.py
      solver.py
      material.py
      config.py

    constraints/
      __init__.py
      distance.py
      density.py
      contact.py

    bodies/
      __init__.py
      particle_body.py
      fluid_body.py
      soft_body.py

    collision/
      __init__.py
      spatial_hash.py
      primitive.py

    render/
      __init__.py
      viewer.py

    analysis/
      __init__.py
      probes.py

  examples/
    xpbd_chain_3d/
      run.py
      config.yaml

    fluid_box_3d/
      run.py
      config.yaml

    pouring_cups_3d/
      run.py
      config.yaml

configs/
tests/
```

第一阶段可以先建空包和最小文件，不必一次实现所有模块。

## 4. Milestone 1: CUDA XPBD 粒子链

### 4.1 目标

实现一个最小 3D XPBD solver，用 distance constraints 模拟一串弹性粒子。

这个 milestone 是后续流体、软体、接触和流固耦合的基础。

### 4.2 必须实现

- CUDA Taichi 初始化。
- 粒子状态 field：
  - `x`
  - `x_prev`
  - `v`
  - `inv_mass`
- distance constraint field：
  - `i`
  - `j`
  - `rest_length`
  - `compliance`
  - `lambda`
- 外力积分。
- 预测位置。
- XPBD distance constraint projection。
- 速度回写。
- 简单输出或可视化。

### 4.3 求解流程

```text
for each substep:
  apply gravity
  predict positions
  reset lambdas
  for solver iteration:
    solve distance constraints
  update velocities
```

### 4.4 验收标准

- `python src/examples/xpbd_chain_3d/run.py` 可以运行。
- Taichi 输出显示 `arch=cuda`。
- 粒子链在重力下被约束拉住。
- 改变 compliance 后，链条软硬差异明显。
- 不使用 MPM。

## 5. Milestone 2: 通用数据布局

### 5.1 目标

把临时代码整理成可复用的 state / solver / constraint 数据布局。

### 5.2 需要确定的容量

Taichi CUDA 不适合完全动态的 Python 容器，所以需要预分配：

```text
max_particles
max_bodies
max_distance_constraints
max_density_constraints
max_contacts
max_neighbors_per_particle
max_grid_cells
```

### 5.3 验收标准

- 粒子链 example 使用通用 `SimulationState`。
- distance constraint 不再只写死在 example 中。
- 新 example 可以复用同一个 solver。

## 6. Milestone 3: Spatial Hash

### 6.1 目标

实现 3D uniform grid / spatial hash，用于流体邻居搜索和接触生成。

### 6.2 必须实现

- position 到 grid cell 的映射。
- cell particle count。
- cell particle list。
- 每个粒子的邻居查询。
- 邻居数量统计。

### 6.3 验收标准

- `fluid_box_3d` 中可以构建邻居表。
- 平均邻居数和最大邻居数可打印。
- 邻居搜索在 Taichi kernel 中完成。
- Python 不逐粒子遍历。

## 7. Milestone 4: 流体盒子测试

### 7.1 目标

实现 XPBD/PBF 风格密度约束，让一团 3D 粒子流体在静态盒子里稳定。

### 7.2 必须实现

- `FluidBody`。
- 规则区域采样流体粒子。
- Poly6 kernel 密度估计。
- Spiky kernel gradient。
- density constraint。
- 静态边界盒子碰撞。
- 粒子数和密度误差统计。

### 7.3 验收标准

- 流体在盒子中稳定。
- 总粒子数守恒。
- 平均密度误差可输出。
- 粒子不会大量穿过盒子边界。

## 8. Milestone 5: 通用接触约束

### 8.1 目标

建立接触约束系统，为后续流固耦合做准备。

### 8.2 必须实现

- 粒子-平面接触。
- 粒子-球或粒子-盒接触。
- contact compliance。
- 法向非穿透修正。
- 接触穿透深度统计。

### 8.3 验收标准

- 流体粒子不穿过静态边界。
- 接触残差可记录。
- contact constraint 可以独立于流体密度约束工作。

## 9. Milestone 6: 弹性容器

### 9.1 目标

实现一个通用 soft body，并用 procedural open container 作为测试资产。

### 9.2 必须实现

- 表面粒子生成。
- 容器底部和侧壁粒子。
- distance constraints。
- 可调 stretch compliance。
- 可选 bending constraints。
- 可选 shape matching 辅助稳定。

### 9.3 验收标准

- 高刚度参数下容器近似刚体。
- 低刚度参数下容器明显变形。
- 容器不应数值爆炸。

## 10. Milestone 7: 倒水场景

### 10.1 目标

组合两个容器和一团流体，实现 3D 倒水实验。

### 10.2 必须实现

- 两个相同容器。
- 源容器初始半填充流体。
- 目标容器接收流体。
- keyframe / transform controller 驱动源容器旋转。
- 流体与容器接触。
- 硬容器和软容器参数切换。

### 10.3 验收标准

- 流体能从源容器进入目标容器。
- 可以调节容器弹性系数。
- 软容器下能看到形变影响倒水行为。
- 可以导出视频或帧序列。

## 11. Milestone 8: 实验统计

### 11.1 目标

满足测试要求中的体积变化观察和解释。

### 11.2 必须实现

- 总流体粒子数。
- 理论体积：`N * particle_volume`。
- 左容器区域粒子数。
- 右容器区域粒子数。
- 外部区域粒子数。
- 密度误差。
- 接触穿透统计。
- CSV 输出。
- 曲线图输出。

### 11.3 验收标准

- 能比较倒水前和倒水后的流体体积。
- 能区分粒子数体积和可视/估计体积。
- 能解释体积变化来自数值压缩、约束迭代不足、接触漏检或估计误差。

## 12. 第一批代码任务

建议下一次开始实现时，直接做这批任务：

1. 创建 `src/xpbd/` 和 `src/examples/xpbd_chain_3d/` 目录。
2. 实现 CUDA 初始化工具。
3. 实现 `SimulationState`。
4. 实现 distance constraint 的 Taichi field。
5. 实现 `XPBDSolver` 的最小 step。
6. 实现 `xpbd_chain_3d/run.py`。
7. 运行并记录输出。
8. 提交 Milestone 1。

## 13. 不要过早做的事情

先不要做：

- 外部 3D 杯子模型。
- 高质量透明水渲染。
- Blender 离线渲染。
- 完整 UI。
- 多材料复杂系统。
- 复杂摩擦。
- 高分辨率粒子数。

原因是这些都依赖 XPBD solver、spatial hash 和 contact 系统先稳定。

## 14. 下一步的最小成功画面

第一个真正成功的画面不是倒水，而是：

```text
一串 3D 粒子在 CUDA Taichi 中被 XPBD distance constraints 稳定拉住，
并且 compliance 改变时软硬行为明显变化。
```

这个画面出现后，再进入流体和容器。否则直接做倒水会把 solver、碰撞、流体、渲染和场景控制的问题全部混在一起。

