# SLAM_LYJ_FUSION

实时点云 / 深度融合模块，维护一个**稀疏体素哈希 TSDF 融合场**（fusion field）。

```
depth image ─┐
             ├─► FusionField (sparse voxel hash TSDF) ─► sample / surface points
oriented     │
point cloud ─┘
```

它是独立仓库（根仓库的子模块），不依赖 SLAM_LYJ 其它模块，只依赖 Eigen。

## 融合场的定义

- **数据**：稀疏体素哈希，block = 8×8×8 voxel；block 按需分配，只覆盖观测到的表面附近。
- **每个 voxel**：`tsdf`（float，截断到 [-1,1]）和 `weight`（float）。
- **符号约定**：TSDF = (d_measured − z_voxel) / truncation，即表面积分前方为正
  （free space）、后方为负、表面为零。世界坐标、单位米；T_cw 把 world 变成 camera。
- **voxel 中心**：`(index + 0.5) * voxel_size`。

## API（`include/fusion/FusionField.h`）

```cpp
FusionFieldOptions opt;
opt.voxel_size = 0.01f;
opt.truncation_distance = 0.03f;
FUSION_LYJ::FusionField field(opt);

// 深度图融合：depth 为 row-major float（米），K 为 3x3 内参，Tcw 为 world->camera 4x4
field.integrateDepth(depth.data(), width, height, K, Tcw);

// 带法向的点云融合（表面点 + 朝向传感器的法向），把 ±truncation 内的体素做加权 TSDF 平均
field.integratePointCloud(points, normals, weight);

// 三线性采样融合场
float tsdf, w;
field.sample({x, y, z}, tsdf, w);

// 提取 |tsdf| <= 0.5 的体素中心作为表面点云
std::vector<Eigen::Vector3f> surface;
field.extractSurfacePoints(surface);

field.statistics();  // block 数、voxel 数、bounds
field.clear();
```

增量融合使用加权平均：`tsdf = (tsdf*w + value*wnew) / (w + wnew)`，`weight` 上限
`max_weight`。每一帧只更新 |sdf| <= truncation 的体素；depth 融合时沿每条相机
射线在表面 ±truncation 范围内遍历体素中心，再把体素中心投影回深度图取
`d_measured`。

## 编译与测试

```powershell
cmake -S SLAM_LYJ_FUSION -B build/fusion_test -G "Visual Studio 17 2022" -A x64 ^
      -DCMAKE_PREFIX_PATH=D:/SLAM_LYJ_Packages/codex7/external
cmake --build build/fusion_test --config Release
ctest --test-dir build/fusion_test -C Release --output-on-failure
```

`tests/fusion_field_test.cpp` 用合成的平面深度图检查：depth 融合后表面附近 TSDF≈0、
表面前方正、后方负、重复融合 weight 增长、表面点提取、带法向点云融合。

## 后续可扩展（还没做）

- CUDA / Vulkan 体素哈希版本（当前是 CPU 参考实现）；
- TSDF 三线性插值 + Marching Cubes 网格提取、法向/颜色通道；
- 体素 block 的 LRU / 内存上限与序列化；
- 时间戳、帧权重、free-space carving 权重分布。
