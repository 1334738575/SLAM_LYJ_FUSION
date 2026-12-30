#include "fusion/FusionField.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace FUSION_LYJ
{
namespace
{
    constexpr int B = FusionField::kBlockSize;
    constexpr int kBlockVoxels = B * B * B;

    struct Block
    {
        std::array<float, kBlockVoxels> tsdf{};
        std::array<float, kBlockVoxels> weight{};
    };

    struct BlockKey
    {
        int x = 0, y = 0, z = 0;
        bool operator==(const BlockKey &o) const { return x == o.x && y == o.y && z == o.z; }
    };

    struct BlockKeyHash
    {
        size_t operator()(const BlockKey &k) const noexcept
        {
            std::uint64_t h =
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.x)) * 73856093ull) ^
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.y)) * 19349663ull) ^
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.z)) * 83492791ull);
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdull;
            h ^= h >> 33;
            h *= 0xc4ceb9fe1a85ec53ull;
            h ^= h >> 33;
            return static_cast<size_t>(h);
        }
    };

    inline int floorDiv(int a, int b)
    {
        int q = a / b;
        if ((a % b) != 0 && ((a < 0) != (b < 0)))
            --q;
        return q;
    }

    inline int localIndex(int lx, int ly, int lz)
    {
        return (lz * B + ly) * B + lx;
    }
}

struct FusionField::Impl
{
    FusionFieldOptions options;
    std::unordered_map<BlockKey, Block, BlockKeyHash> blocks;

    Block &getOrCreate(int bx, int by, int bz)
    {
        return blocks[BlockKey{bx, by, bz}];
    }

    Block *find(int bx, int by, int bz)
    {
        auto it = blocks.find(BlockKey{bx, by, bz});
        return it == blocks.end() ? nullptr : &it->second;
    }

    const Block *find(int bx, int by, int bz) const
    {
        auto it = blocks.find(BlockKey{bx, by, bz});
        return it == blocks.end() ? nullptr : &it->second;
    }

    void fuse(Block &block, int li, float value, float w)
    {
        float &wv = block.weight[li];
        if (wv >= options.max_weight)
            return;
        const float add = std::min(w, options.max_weight - wv);
        if (add <= 0.0f)
            return;
        float &tv = block.tsdf[li];
        const float nw = wv + add;
        tv = (tv * wv + value * add) / nw;
        wv = nw;
    }
};

FusionField::FusionField(const FusionFieldOptions &options)
    : impl_(std::make_unique<Impl>())
{
    impl_->options = options;
    if (!(impl_->options.voxel_size > 0.0f))
        impl_->options.voxel_size = 0.01f;
    if (!(impl_->options.truncation_distance > impl_->options.voxel_size))
        impl_->options.truncation_distance = impl_->options.voxel_size * 3.0f;
    if (!(impl_->options.max_weight > 0.0f))
        impl_->options.max_weight = 100.0f;
}

FusionField::~FusionField() = default;
FusionField::FusionField(FusionField &&) noexcept = default;
FusionField &FusionField::operator=(FusionField &&) noexcept = default;

const FusionFieldOptions &FusionField::options() const
{
    return impl_->options;
}

void FusionField::clear()
{
    impl_->blocks.clear();
}

size_t FusionField::integrateDepth(const float *depth, int width, int height,
                                   const Eigen::Matrix3f &K, const Eigen::Matrix4f &Tcw,
                                   float min_depth, float max_depth)
{
    if (depth == nullptr || width <= 0 || height <= 0)
        return 0;
    const float voxel = impl_->options.voxel_size;
    const float trunc = impl_->options.truncation_distance;
    const float fx = K(0, 0), fy = K(1, 1), cx = K(0, 2), cy = K(1, 2);
    if (!(std::abs(fx) > 1e-8f) || !(std::abs(fy) > 1e-8f))
        return 0;
    const Eigen::Matrix3f R = Tcw.block<3, 3>(0, 0);
    const Eigen::Vector3f t = Tcw.block<3, 1>(0, 3);

    const int steps = std::max(1, static_cast<int>(std::ceil(2.0f * trunc / voxel)));
    const float step = 2.0f * trunc / static_cast<float>(steps);
    size_t updates = 0;

    for (int v = 0; v < height; ++v)
    {
        for (int u = 0; u < width; ++u)
        {
            const float d = depth[static_cast<size_t>(v) * width + u];
            if (!std::isfinite(d) || d <= min_depth || d >= max_depth)
                continue;
            const float xd = (static_cast<float>(u) - cx) / fx * d;
            const float yd = (static_cast<float>(v) - cy) / fy * d;
            const Eigen::Vector3f Xc0(xd, yd, d);

            for (int s = 0; s < steps; ++s)
            {
                const float depthAlongRay = d - trunc + (static_cast<float>(s) + 0.5f) * step;
                if (depthAlongRay <= min_depth)
                    continue;
                const float ratio = depthAlongRay / d;
                const Eigen::Vector3f XcS = Xc0 * ratio;
                const Eigen::Vector3f Xw = R.transpose() * (XcS - t);

                const int ix = static_cast<int>(std::floor(Xw.x() / voxel));
                const int iy = static_cast<int>(std::floor(Xw.y() / voxel));
                const int iz = static_cast<int>(std::floor(Xw.z() / voxel));
                const Eigen::Vector3f center((static_cast<float>(ix) + 0.5f) * voxel,
                                             (static_cast<float>(iy) + 0.5f) * voxel,
                                             (static_cast<float>(iz) + 0.5f) * voxel);
                const Eigen::Vector3f Xcv = R * center + t;
                const float z = Xcv.z();
                if (!(z > 1e-6f))
                    continue;
                const int uu = static_cast<int>(std::lround(fx * Xcv.x() / z + cx));
                const int vv = static_cast<int>(std::lround(fy * Xcv.y() / z + cy));
                if (uu < 0 || uu >= width || vv < 0 || vv >= height)
                    continue;
                const float dm = depth[static_cast<size_t>(vv) * width + uu];
                if (!std::isfinite(dm) || dm <= min_depth || dm >= max_depth)
                    continue;
                const float sd = dm - z;
                if (sd < -trunc || sd > trunc)
                    continue;

                const int bx = floorDiv(ix, B), by = floorDiv(iy, B), bz = floorDiv(iz, B);
                const int li = localIndex(ix - bx * B, iy - by * B, iz - bz * B);
                Block &block = impl_->getOrCreate(bx, by, bz);
                impl_->fuse(block, li, std::max(-1.0f, std::min(1.0f, sd / trunc)), 1.0f);
                ++updates;
            }
        }
    }
    return updates;
}

size_t FusionField::integratePointCloud(const std::vector<Eigen::Vector3f> &points,
                                        const std::vector<Eigen::Vector3f> &normals,
                                        float weight)
{
    const float voxel = impl_->options.voxel_size;
    const float trunc = impl_->options.truncation_distance;
    const bool hasNormals = normals.size() == points.size();
    const int r = std::max(1, static_cast<int>(std::ceil(trunc / voxel)));
    size_t updates = 0;

    for (size_t i = 0; i < points.size(); ++i)
    {
        const Eigen::Vector3f &p = points[i];
        if (!p.allFinite())
            continue;
        if (!hasNormals)
        {
            const int ix = static_cast<int>(std::floor(p.x() / voxel));
            const int iy = static_cast<int>(std::floor(p.y() / voxel));
            const int iz = static_cast<int>(std::floor(p.z() / voxel));
            const int bx = floorDiv(ix, B), by = floorDiv(iy, B), bz = floorDiv(iz, B);
            const int li = localIndex(ix - bx * B, iy - by * B, iz - bz * B);
            Block &block = impl_->getOrCreate(bx, by, bz);
            impl_->fuse(block, li, 0.0f, weight);
            ++updates;
            continue;
        }
        const Eigen::Vector3f n = normals[i];
        if (!n.allFinite() || n.squaredNorm() < 1e-12f)
            continue;
        const Eigen::Vector3f nn = n.normalized();
        const int cx0 = static_cast<int>(std::floor(p.x() / voxel));
        const int cy0 = static_cast<int>(std::floor(p.y() / voxel));
        const int cz0 = static_cast<int>(std::floor(p.z() / voxel));
        for (int dz = -r; dz <= r; ++dz)
        for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx)
        {
            const int ix = cx0 + dx, iy = cy0 + dy, iz = cz0 + dz;
            const Eigen::Vector3f c((static_cast<float>(ix) + 0.5f) * voxel,
                                    (static_cast<float>(iy) + 0.5f) * voxel,
                                    (static_cast<float>(iz) + 0.5f) * voxel);
            const float sd = (c - p).dot(nn);
            if (std::abs(sd) > trunc)
                continue;
            const int bx = floorDiv(ix, B), by = floorDiv(iy, B), bz = floorDiv(iz, B);
            const int li = localIndex(ix - bx * B, iy - by * B, iz - bz * B);
            Block &block = impl_->getOrCreate(bx, by, bz);
            impl_->fuse(block, li, sd / trunc, weight);
            ++updates;
        }
    }
    return updates;
}

bool FusionField::voxelAt(int ix, int iy, int iz, float &tsdf, float &weight) const
{
    const int bx = floorDiv(ix, B), by = floorDiv(iy, B), bz = floorDiv(iz, B);
    const Block *block = impl_->find(bx, by, bz);
    if (block == nullptr)
        return false;
    const int li = localIndex(ix - bx * B, iy - by * B, iz - bz * B);
    weight = block->weight[static_cast<size_t>(li)];
    if (!(weight > 0.0f))
        return false;
    tsdf = block->tsdf[static_cast<size_t>(li)];
    return true;
}

bool FusionField::sample(const Eigen::Vector3f &position, float &tsdf, float &weight) const
{
    const float voxel = impl_->options.voxel_size;
    const Eigen::Vector3f v = position / voxel - Eigen::Vector3f::Constant(0.5f);
    const int i0x = static_cast<int>(std::floor(v.x()));
    const int i0y = static_cast<int>(std::floor(v.y()));
    const int i0z = static_cast<int>(std::floor(v.z()));
    const float fx = v.x() - static_cast<float>(i0x);
    const float fy = v.y() - static_cast<float>(i0y);
    const float fz = v.z() - static_cast<float>(i0z);

    double sumW = 0.0, sumTW = 0.0;
    for (int dz = 0; dz < 2; ++dz)
    for (int dy = 0; dy < 2; ++dy)
    for (int dx = 0; dx < 2; ++dx)
    {
        const double tx = dx ? fx : (1.0f - fx);
        const double ty = dy ? fy : (1.0f - fy);
        const double tz = dz ? fz : (1.0f - fz);
        const double tw = tx * ty * tz;
        if (tw <= 0.0)
            continue;
        float vt = 0.0f, vw = 0.0f;
        if (!voxelAt(i0x + dx, i0y + dy, i0z + dz, vt, vw))
            continue;
        sumW += tw * vw;
        sumTW += tw * vw * vt;
    }
    if (sumW <= 1e-12)
        return false;
    tsdf = static_cast<float>(sumTW / sumW);
    weight = static_cast<float>(sumW);
    return true;
}

size_t FusionField::extractSurfacePoints(std::vector<Eigen::Vector3f> &points,
                                          float maxAbsTsdf) const
{
    const float voxel = impl_->options.voxel_size;
    const size_t before = points.size();
    for (const auto &entry : impl_->blocks)
    {
        const BlockKey &key = entry.first;
        const Block &block = entry.second;
        for (int lz = 0; lz < B; ++lz)
        for (int ly = 0; ly < B; ++ly)
        for (int lx = 0; lx < B; ++lx)
        {
            const int li = localIndex(lx, ly, lz);
            if (!(block.weight[static_cast<size_t>(li)] > 0.0f))
                continue;
            if (std::abs(block.tsdf[static_cast<size_t>(li)]) > maxAbsTsdf)
                continue;
            points.emplace_back((static_cast<float>(key.x * B + lx) + 0.5f) * voxel,
                                (static_cast<float>(key.y * B + ly) + 0.5f) * voxel,
                                (static_cast<float>(key.z * B + lz) + 0.5f) * voxel);
        }
    }
    return points.size() - before;
}

FusionField::Statistics FusionField::statistics() const
{
    Statistics s;
    s.block_count = impl_->blocks.size();
    s.allocated_voxels = s.block_count * static_cast<size_t>(kBlockVoxels);
    long long mn[3] = {std::numeric_limits<long long>::max(), std::numeric_limits<long long>::max(),
                       std::numeric_limits<long long>::max()};
    long long mx[3] = {std::numeric_limits<long long>::min(), std::numeric_limits<long long>::min(),
                       std::numeric_limits<long long>::min()};
    for (const auto &entry : impl_->blocks)
    {
        const BlockKey &key = entry.first;
        const Block &block = entry.second;
        for (int lz = 0; lz < B; ++lz)
        for (int ly = 0; ly < B; ++ly)
        for (int lx = 0; lx < B; ++lx)
        {
            const int li = localIndex(lx, ly, lz);
            if (!(block.weight[static_cast<size_t>(li)] > 0.0f))
                continue;
            ++s.fused_voxels;
            const long long c[3] = {static_cast<long long>(key.x) * B + lx,
                                    static_cast<long long>(key.y) * B + ly,
                                    static_cast<long long>(key.z) * B + lz};
            for (int k = 0; k < 3; ++k)
            {
                mn[k] = std::min(mn[k], c[k]);
                mx[k] = std::max(mx[k], c[k]);
            }
        }
    }
    if (s.fused_voxels > 0)
    {
        s.has_bounds = true;
        for (int k = 0; k < 3; ++k)
        {
            s.min_voxel[k] = static_cast<int64_t>(mn[k]);
            s.max_voxel[k] = static_cast<int64_t>(mx[k]);
        }
    }
    return s;
}
}
