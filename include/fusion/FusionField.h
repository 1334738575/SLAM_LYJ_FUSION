#pragma once

// FUSION_LYJ — real-time point-cloud / depth fusion field.
//
// FusionField maintains a sparse voxel-hash truncated signed distance field
// (TSDF).  Depth images or oriented point clouds can be integrated frame by
// frame; the field supports random access (trilinear TSDF sampling), surface
// point extraction and simple statistics.
//
// Conventions
//   * all points / poses are in the world frame, units metres
//   * Tcw maps world -> camera  (Xc = R * Xw + t)
//   * TSDF sign: positive in front of the surface (free space), negative
//     behind it, zero at the zero crossing
//   * voxel centres are at (index + 0.5) * voxel_size

#include <Eigen/Core>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace FUSION_LYJ
{
    struct FusionFieldOptions
    {
        float voxel_size = 0.01f;
        float truncation_distance = 0.03f; // must be > voxel_size
        float max_weight = 100.0f;
    };

    class FusionField
    {
    public:
        static constexpr int kBlockSize = 8; // 8 x 8 x 8 voxels per allocated block

        struct Statistics
        {
            size_t block_count = 0;
            size_t allocated_voxels = 0;
            size_t fused_voxels = 0; // weight > 0
            int64_t min_voxel[3] = {0, 0, 0};
            int64_t max_voxel[3] = {0, 0, 0};
            bool has_bounds = false;
        };

        explicit FusionField(const FusionFieldOptions &options = FusionFieldOptions());
        ~FusionField();

        FusionField(const FusionField &) = delete;
        FusionField &operator=(const FusionField &) = delete;
        FusionField(FusionField &&) noexcept;
        FusionField &operator=(FusionField &&) noexcept;

        const FusionFieldOptions &options() const;

        void clear();

        // Integrate one depth image.  depth is row-major, width*height floats,
        // in metres.  Depth <= 0 or non-finite values are ignored.  Returns the
        // number of voxel updates performed.
        size_t integrateDepth(const float *depth, int width, int height,
                              const Eigen::Matrix3f &K,
                              const Eigen::Matrix4f &Tcw,
                              float min_depth = 0.0f,
                              float max_depth = 1e6f);

        // Integrate an oriented point cloud (world frame, metres).  If normals
        // is empty, the points are only used to stamp tsdf = 0 at their voxel.
        // Normals are expected to point towards the sensor side (outward).
        // Returns the number of voxel updates performed.
        size_t integratePointCloud(const std::vector<Eigen::Vector3f> &points,
                                   const std::vector<Eigen::Vector3f> &normals,
                                   float weight = 1.0f);

        // Trilinear TSDF sampling at a world point.  Returns false when the
        // field has no weighted data around the point.
        bool sample(const Eigen::Vector3f &position, float &tsdf, float &weight) const;

        // Direct voxel access (voxel centre = (index + 0.5) * voxel_size).
        // Returns false when the voxel has never been written.
        bool voxelAt(int ix, int iy, int iz, float &tsdf, float &weight) const;

        // Collect voxel centres whose |tsdf| <= max_abs_tsdf and weight > 0.
        size_t extractSurfacePoints(std::vector<Eigen::Vector3f> &points,
                                    float max_abs_tsdf = 0.5f) const;

        Statistics statistics() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}

