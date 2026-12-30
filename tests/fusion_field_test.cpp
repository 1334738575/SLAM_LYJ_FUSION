// Smoke tests for FUSION_LYJ::FusionField.
#include "fusion/FusionField.h"

#include <Eigen/Core>
#include <cmath>
#include <cstdio>
#include <vector>

namespace
{
    int g_failed = 0;
#define CHECK(cond)                                                                  \
    do                                                                               \
    {                                                                                \
        if (!(cond))                                                                 \
        {                                                                            \
            std::printf("  FAILED %s:%d  %s\n", __FILE__, __LINE__, #cond);          \
            ++g_failed;                                                              \
        }                                                                            \
    } while (0)

    bool nearf(float a, float b, float eps)
    {
        return std::abs(a - b) <= eps;
    }
}

int main()
{
    using namespace FUSION_LYJ;

    // ---- 1. depth integration of a perpendicular plane z = 2 ----
    FusionFieldOptions opt;
    opt.voxel_size = 0.02f;
    opt.truncation_distance = 0.06f;
    FusionField field(opt);

    constexpr int W = 64, H = 64;
    constexpr float fx = 50.f, fy = 50.f, cx = 32.f, cy = 32.f;
    Eigen::Matrix3f K;
    K << fx, 0, cx, 0, fy, cy, 0, 0, 1;
    Eigen::Matrix4f Tcw = Eigen::Matrix4f::Identity(); // camera at the world origin
    std::vector<float> depth(static_cast<size_t>(W) * H, 2.0f);

    const size_t updates = field.integrateDepth(depth.data(), W, H, K, Tcw);
    std::printf("depth updates=%zu\n", updates);
    CHECK(updates > 0);

    auto s = field.statistics();
    std::printf("blocks=%zu allocated=%zu fused=%zu\n", s.block_count, s.allocated_voxels, s.fused_voxels);
    CHECK(s.block_count > 0);
    CHECK(s.fused_voxels > 0);
    CHECK(s.has_bounds);

    float tsdf = 0, w = 0;
    const bool hit = field.sample(Eigen::Vector3f(0.0f, 0.0f, 2.0f), tsdf, w);
    std::printf("sample(0,0,2.0): hit=%d tsdf=%.4f weight=%.2f\n", hit ? 1 : 0, tsdf, w);
    CHECK(hit);
    CHECK(std::abs(tsdf) < 0.15f);

    float t_front = 0, wfront = 0;
    const bool hitFront = field.sample(Eigen::Vector3f(0.0f, 0.0f, 1.97f), t_front, wfront);
    std::printf("sample(0,0,1.97): hit=%d tsdf=%.4f\n", hitFront ? 1 : 0, t_front);
    CHECK(hitFront);
    CHECK(t_front > 0.0f); // in front of the plane = free space

    float t_back = 0, wback = 0;
    const bool hitBack = field.sample(Eigen::Vector3f(0.0f, 0.0f, 2.03f), t_back, wback);
    std::printf("sample(0,0,2.03): hit=%d tsdf=%.4f\n", hitBack ? 1 : 0, t_back);
    CHECK(hitBack);
    CHECK(t_back < 0.0f); // behind the surface

    // Weight grows when integrating the same frame again.
    const float w_before = w;
    field.integrateDepth(depth.data(), W, H, K, Tcw);
    float tsdf2 = 0, w2 = 0;
    field.sample(Eigen::Vector3f(0.0f, 0.0f, 2.0f), tsdf2, w2);
    std::printf("weight after second integration: %.2f (before %.2f)\n", w2, w_before);
    CHECK(w2 > w_before);

    // ---- 2. surface extraction ----
    std::vector<Eigen::Vector3f> surf;
    const size_t nsurf = field.extractSurfacePoints(surf, 0.5f);
    std::printf("surface points: %zu\n", nsurf);
    CHECK(nsurf > 0);
    double sumZ = 0;
    for (const auto &p : surf)
        sumZ += p.z();
    CHECK(std::abs(sumZ / surf.size() - 2.0) < 0.1);

    // ---- 3. oriented point cloud integration ----
    FusionField cloudField(opt);
    std::vector<Eigen::Vector3f> pts, nrm;
    for (int y = -5; y <= 5; ++y)
        for (int x = -5; x <= 5; ++x)
        {
            pts.emplace_back(x * 0.05f, y * 0.05f, 2.0f);
            nrm.emplace_back(0.0f, 0.0f, -1.0f); // surface normal points to the camera
        }
    const size_t cupdates = cloudField.integratePointCloud(pts, nrm, 1.0f);
    std::printf("cloud updates=%zu\n", cupdates);
    CHECK(cupdates > 0);
    float ct = 0, cw = 0;
    CHECK(cloudField.sample(Eigen::Vector3f(0.0f, 0.0f, 2.0f), ct, cw));
    CHECK(nearf(ct, 0.0f, 0.1f));
    CHECK(cloudField.sample(Eigen::Vector3f(0.0f, 0.0f, 1.95f), ct, cw));
    CHECK(ct > 0.0f);

    // ---- 4. voxel access, clear, move ----
    float vt = 0, vw = 0;
    CHECK(field.voxelAt(0, 0, 100, vt, vw));
    field.clear();
    CHECK(field.statistics().block_count == 0);
    CHECK(!field.sample(Eigen::Vector3f(0.0f, 0.0f, 2.0f), vt, vw));

    FusionField moved(std::move(cloudField));
    CHECK(moved.sample(Eigen::Vector3f(0.0f, 0.0f, 2.0f), ct, cw));

    if (g_failed != 0)
    {
        std::printf("FAILED: %d checks\n", g_failed);
        return 1;
    }
    std::printf("all fusion field checks passed\n");
    return 0;
}
