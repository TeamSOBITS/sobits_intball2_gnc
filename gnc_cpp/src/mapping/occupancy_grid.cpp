#include "sobits_intball2_gnc_cpp/mapping/occupancy_grid.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace Eigen;

namespace sobits_intball2_gnc::mapping
{

int OccupancyGrid::computeInflationCells(double inflation, double resolution)
{
    return std::max(static_cast<int>(std::ceil((inflation - 1e-5) / resolution)), 0);
}

OccupancyGrid::OccupancyGrid(double resolution, double inflation)
    : OccupancyGrid(resolution, inflation, inflation)
{
}

OccupancyGrid::OccupancyGrid(double resolution, double static_inflation, double depth_inflation, bool sphere_inflation)
    : resolution_(resolution),
      staticInflation_(static_inflation),
      depthInflation_(depth_inflation),
      staticInflationCells_(0),
      depthInflationCells_(0),
      sphereInflation_(sphere_inflation),
      inflated_(std::make_shared<std::unordered_set<std::int64_t>>()),
      staticRaw_(std::make_shared<std::unordered_set<std::int64_t>>())
{
    if (!std::isfinite(resolution) || resolution <= 0.0 ||
        !std::isfinite(static_inflation) || static_inflation < 0.0 ||
        !std::isfinite(depth_inflation) || depth_inflation < 0.0)
    {
        throw std::invalid_argument("resolution must be > 0 and inflation >= 0");
    }
    staticInflationCells_ = computeInflationCells(static_inflation, resolution);
    depthInflationCells_ = computeInflationCells(depth_inflation, resolution);
    if (sphereInflation_)
    {
        const double r_sphere = depthInflation_ + 0.5 * resolution_;
        const int r_cells = computeInflationCells(r_sphere, resolution_);
        const double r2 = r_sphere * r_sphere + 1e-12;
        for (int dx = -r_cells; dx <= r_cells; ++dx)
            for (int dy = -r_cells; dy <= r_cells; ++dy)
                for (int dz = -r_cells; dz <= r_cells; ++dz)
                    if (static_cast<double>(dx * dx + dy * dy + dz * dz) * resolution_ * resolution_ <= r2)
                        depthSphereOffsets_.emplace_back(dx, dy, dz);
    }
}

Vector3i OccupancyGrid::cellOf(const Vector3d &p) const
{
    return (p / resolution_).array().floor().cast<int>();
}

std::int64_t OccupancyGrid::key(const Vector3i &cell)
{
    constexpr std::int64_t OFFSET = 1 << 20;
    return ((cell(0) + OFFSET) << 42) | ((cell(1) + OFFSET) << 21) | (cell(2) + OFFSET);
}

void OccupancyGrid::addCell(const Vector3i &cell)
{
    staticRaw_->insert(key(cell));
    for (int x = -staticInflationCells_; x <= staticInflationCells_; x++)
        for (int y = -staticInflationCells_; y <= staticInflationCells_; y++)
            for (int z = -staticInflationCells_; z <= staticInflationCells_; z++)
            {
                inflated_->insert(key(cell + Vector3i(x, y, z)));
            }
}

void OccupancyGrid::ownStaticLayer()
{
    if (inflated_.use_count() > 1) inflated_ = std::make_shared<std::unordered_set<std::int64_t>>(*inflated_);
    if (staticRaw_.use_count() > 1) staticRaw_ = std::make_shared<std::unordered_set<std::int64_t>>(*staticRaw_);
}

std::unique_ptr<OccupancyGrid> OccupancyGrid::snapshot() const
{
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return std::unique_ptr<OccupancyGrid>(new OccupancyGrid(*this, lock));
}

OccupancyGrid::OccupancyGrid(const OccupancyGrid &o, std::shared_lock<std::shared_mutex> &)
    : resolution_(o.resolution_), staticInflation_(o.staticInflation_), depthInflation_(o.depthInflation_),
      staticInflationCells_(o.staticInflationCells_), depthInflationCells_(o.depthInflationCells_),
      sphereInflation_(o.sphereInflation_), depthSphereOffsets_(o.depthSphereOffsets_),
      inflated_(o.inflated_), staticRaw_(o.staticRaw_), lastIntegrationTiming_(o.lastIntegrationTiming_),
      lastIntegrationPrepS_(o.lastIntegrationPrepS_),
      lastIntegrationSourceId_(o.lastIntegrationSourceId_),
      lastIntegrationStatsBySource_(o.lastIntegrationStatsBySource_),
      configGen_(o.configGen_), params_(o.params_),
      logHit_(o.logHit_), logMiss_(o.logMiss_), logMin_(o.logMin_), logMax_(o.logMax_), logOcc_(o.logOcc_),
      logUnknown_(o.logUnknown_),
      denseLo_(o.denseLo_), denseSize_(o.denseSize_), logOdds_(o.logOdds_), inflationCount_(o.inflationCount_),
      hitVotes_(o.logOdds_.size(), 0), missVotes_(o.logOdds_.size(), 0),
      lastSeenMs_(o.lastSeenMs_), lastRealSeenMs_(o.lastRealSeenMs_),
      sourceMask_(o.sourceMask_),
      occupiedSet_(o.occupiedSet_),
      depthTtlHoldCount_(o.depthTtlHoldCount_), lastDepthStampMs_(o.lastDepthStampMs_),
      holdStartMs_(o.holdStartMs_),
      depthSourceModels_(o.depthSourceModels_),
      sourceObservations_(o.sourceObservations_),
      sourceTimeoutMs_(o.sourceTimeoutMs_),
      wallGateConfig_(o.wallGateConfig_), esdfStorage_(o.esdfStorage_),
      wallGateStats_(o.wallGateStats_), lastWallGateStats_(o.lastWallGateStats_)
{
}

void OccupancyGrid::addPoint(const Vector3d &p)
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    ownStaticLayer();
    addCell(cellOf(p));
}

void OccupancyGrid::addBox(const Vector3d &center, const Vector3d &halfExtent)
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    ownStaticLayer();
    const Vector3i lo = cellOf(center - halfExtent), hi = cellOf(center + halfExtent);
    for (int x = lo(0); x <= hi(0); x++)
        for (int y = lo(1); y <= hi(1); y++)
            for (int z = lo(2); z <= hi(2); z++)
            {
                addCell(Vector3i(x, y, z));
            }
}

bool OccupancyGrid::staticOccupied(const Vector3d &p) const
{
    return inflated_->count(key(cellOf(p))) > 0;
}

bool OccupancyGrid::staticRawOccupied(const Vector3d &p) const
{
    return staticRaw_->count(key(cellOf(p))) > 0;
}

bool OccupancyGrid::inflatedOccupied(const Vector3d &p) const
{
    // Diagnostic: MINCO_DIAG_BOUNDS="xmin,ymin,zmin,xmax,ymax,zmax" treats outside as occupied.
    static const std::vector<double> bounds = [] {
        std::vector<double> b;
        if (const char *env = std::getenv("MINCO_DIAG_BOUNDS"))
        {
            double v[6];
            if (std::sscanf(env, "%lf,%lf,%lf,%lf,%lf,%lf", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6)
                b.assign(v, v + 6);
        }
        return b;
    }();
    if (!bounds.empty() && (p(0) < bounds[0] || p(1) < bounds[1] || p(2) < bounds[2] ||
                            p(0) > bounds[3] || p(1) > bounds[4] || p(2) > bounds[5]))
    {
        return true;
    }
    const Vector3i cell = cellOf(p);
    if (inflated_->count(key(cell)) > 0) return true;
    std::size_t index;
    return denseIndex(cell, index) && inflationCount_[index] > 0;
}

namespace
{
float logit(double p) { return static_cast<float>(std::log(p / (1.0 - p))); }

std::string toLowerAscii(std::string s)
{
    for (char &ch : s)
    {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}
}  // namespace

DepthSourceProfile DepthSourceModel::parseProfile(const std::string &name)
{
    const std::string key = toLowerAscii(name);
    if (key.empty() || key == "gt" || key == "virtual")
    {
        return DepthSourceProfile::Gt;
    }
    if (key == "stereo")
    {
        return DepthSourceProfile::Stereo;
    }
    if (key == "da3")
    {
        return DepthSourceProfile::Da3;
    }
    throw std::invalid_argument("unknown DepthSourceProfile: " + name);
}

DepthSourceModel DepthSourceModel::fromProfile(DepthSourceProfile profile)
{
    DepthSourceModel m;
    m.profile = profile;
    switch (profile)
    {
        case DepthSourceProfile::Gt:
            m.p_hit = 0.65;
            m.p_miss = 0.35;
            m.spatial_filter = false;
            m.ratio_voting = false;
            m.pre_miss_exempt_m = 0.0;
            m.back_thickness_m = 0.0;
            m.allow_free_clear = true;
            m.far_clear_m = 0.0;
            m.max_range = 3.0;
            m.target_points_per_axis = 0;
            m.wall_gate = WallGateConfig{false, 0.12, 0.20, 0.15};
            m.frontal_close_wall_skip = false;
            break;
        case DepthSourceProfile::Stereo:
            m.p_hit = 0.724;
            m.p_miss = 0.368;
            m.spatial_filter = true;
            m.ratio_voting = true;
            m.pre_miss_exempt_m = 0.10;
            m.back_thickness_m = 0.10;
            m.allow_free_clear = true;
            m.far_clear_m = 0.40;
            m.max_range = 2.0;
            m.target_points_per_axis = 0;
            m.wall_gate = WallGateConfig{true, 0.15, 0.30, 0.15};
            m.frontal_close_wall_skip = false;
            break;
        case DepthSourceProfile::Da3:
            m.p_hit = 0.679;
            m.p_miss = 0.35;
            m.spatial_filter = true;
            m.ratio_voting = true;
            m.pre_miss_exempt_m = 0.0;
            m.back_thickness_m = 0.10;
            m.allow_free_clear = true;
            m.far_clear_m = 0.40;
            m.max_range = 2.5;
            m.target_points_per_axis = 100;
            m.wall_gate = WallGateConfig{true, 0.12, 0.20, 0.15};
            m.frontal_close_wall_skip = true;
            m.frontal_wall_max_angle_deg = 45.0;
            m.frontal_wall_max_dist_m = 0.45;
            break;
    }
    return m;
}

DepthSourceModel DepthSourceModel::fromProfileName(const std::string &name)
{
    return fromProfile(parseProfile(name));
}

void OccupancyGrid::enableDepthLayer(const Vector3d &lower, const Vector3d &upper, const DepthLayerParams &params)
{
    auto inOpenUnit = [](double p) { return p > 0.0 && p < 1.0; };
    if (!inOpenUnit(params.p_hit) || !inOpenUnit(params.p_miss) || !inOpenUnit(params.p_min) ||
        !inOpenUnit(params.p_max) || !inOpenUnit(params.p_occ) || params.p_min >= params.p_max ||
        params.p_occ > params.p_max || params.p_occ <= params.p_min || params.p_hit <= 0.5 || params.p_miss >= 0.5)
        throw std::invalid_argument("need 0 < p_min < p_occ <= p_max < 1, p_miss < 0.5 < p_hit");
    if (params.min_range < 0.0 || params.max_range <= params.min_range || params.skip_pixel < 1)
        throw std::invalid_argument("need 0 <= min_range < max_range and skip_pixel >= 1");
    if (!std::isfinite(params.depth_ttl_s) || params.depth_ttl_s < 0.0)
        throw std::invalid_argument("need depth_ttl_s >= 0");
    if (!std::isfinite(params.depth_max_range_m) || params.depth_max_range_m < 0.0 ||
        (params.depth_max_range_m > 0.0 && params.depth_max_range_m <= params.min_range))
        throw std::invalid_argument("need depth_max_range_m == 0 or depth_max_range_m > min_range");
    const Vector3i lo = cellOf(lower), hi = cellOf(upper);
    if ((hi.array() < lo.array()).any()) throw std::invalid_argument("upper must be >= lower");

    std::unique_lock<std::shared_mutex> lock(mutex_);
    params_ = params;
    if (!std::isfinite(params_.near_out_of_fov_keep_radius_m) || params_.near_out_of_fov_keep_radius_m <= 0.0)
        params_.near_out_of_fov_keep_radius_m = 0.0;
    if (!std::isfinite(params_.near_out_of_fov_max_ttl_s) || params_.near_out_of_fov_max_ttl_s <= 0.0)
        params_.near_out_of_fov_max_ttl_s = 0.0;
    logHit_ = logit(params.p_hit);
    logMiss_ = logit(params.p_miss);
    logMin_ = logit(params.p_min);
    logMax_ = logit(params.p_max);
    logOcc_ = logit(params.p_occ);
    logUnknown_ = logMin_ - 1.0f;
    denseLo_ = lo;
    denseSize_ = hi - lo + Vector3i::Ones();
    const std::size_t n = static_cast<std::size_t>(denseSize_(0)) * denseSize_(1) * denseSize_(2);
    const float initVal = params_.init_unknown ? logUnknown_ : logMin_;
    logOdds_.assign(n, initVal);
    inflationCount_.assign(n, 0);
    hitVotes_.assign(n, 0);
    missVotes_.assign(n, 0);
    lastSeenMs_.assign(n, 0);
    lastRealSeenMs_.assign(n, 0);
    sourceMask_.assign(n, 0);
    occupiedSet_.clear();
    touched_.clear();
    depthTtlHoldCount_ = 0;
    lastDepthStampMs_ = 0;
    holdStartMs_ = 0;
    sourceObservations_.clear();
    ++configGen_;
}

void OccupancyGrid::clearDepthLayer()
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const float initVal = params_.init_unknown ? logUnknown_ : logMin_;
    std::fill(logOdds_.begin(), logOdds_.end(), initVal);
    std::fill(inflationCount_.begin(), inflationCount_.end(), 0);
    std::fill(lastSeenMs_.begin(), lastSeenMs_.end(), 0);
    std::fill(lastRealSeenMs_.begin(), lastRealSeenMs_.end(), 0);
    std::fill(sourceMask_.begin(), sourceMask_.end(), 0);
    occupiedSet_.clear();
    lastDepthStampMs_ = 0;
    holdStartMs_ = 0;
    sourceObservations_.clear();
    ++configGen_;
}

std::size_t OccupancyGrid::clearSphereKnownFree(const Vector3d &center, double radius_m, bool preserve_occupied)
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (!depthLayerEnabled() || !center.allFinite() || !std::isfinite(radius_m) || radius_m <= 0.0)
    {
        return 0;
    }

    const Vector3d rVec = Vector3d::Constant(radius_m);
    const Vector3i maxCell = denseLo_ + denseSize_ - Vector3i::Ones();
    const Vector3i lo = cellOf(center - rVec).cwiseMax(denseLo_);
    const Vector3i hi = cellOf(center + rVec).cwiseMin(maxCell);
    if ((hi.array() < lo.array()).any())
    {
        return 0;
    }

    const double r2 = radius_m * radius_m + 1e-12;
    std::size_t cleared = 0;
    for (int x = lo(0); x <= hi(0); ++x)
    {
        for (int y = lo(1); y <= hi(1); ++y)
        {
            for (int z = lo(2); z <= hi(2); ++z)
            {
                const Vector3i cell(x, y, z);
                const Vector3d cellCenter = (cell.cast<double>() + Vector3d::Constant(0.5)) * resolution_;
                if ((cellCenter - center).squaredNorm() > r2)
                {
                    continue;
                }
                if (inflated_->count(key(cell)) > 0)
                {
                    continue;
                }
                std::size_t index;
                if (!denseIndex(cell, index))
                {
                    continue;
                }
                const float v = logOdds_[index];
                if (v < logMin_)
                {
                    logOdds_[index] = logMin_;
                    ++cleared;
                }
                else if (!preserve_occupied && v >= logOcc_)
                {
                    inflateDense(index, -1);
                    occupiedSet_.erase(index);
                    logOdds_[index] = logMin_;
                    sourceMask_[index] = 0;
                    ++cleared;
                }
            }
        }
    }
    return cleared;
}

void OccupancyGrid::holdDepthTtl(double now_s)
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (depthTtlHoldCount_ == 0)
    {
        if (std::isfinite(now_s) && now_s >= 0.0)
        {
            holdStartMs_ = static_cast<std::uint64_t>(std::llround(now_s * 1000.0));
        }
        else
        {
            holdStartMs_ = lastDepthStampMs_;
        }
    }
    ++depthTtlHoldCount_;
}

void OccupancyGrid::resumeDepthTtl(double now_s, bool refresh_timestamps)
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (depthTtlHoldCount_ == 0)
    {
        return;
    }
    --depthTtlHoldCount_;
    if (depthTtlHoldCount_ > 0)
    {
        return;
    }
    if (refresh_timestamps)
    {
        std::uint64_t refreshMs = lastDepthStampMs_;
        if (std::isfinite(now_s) && now_s >= 0.0)
        {
            refreshMs = static_cast<std::uint64_t>(std::llround(now_s * 1000.0));
        }
        if (refreshMs > 0 && !occupiedSet_.empty())
        {
            const std::uint64_t ttlMs =
                (params_.depth_ttl_s > 0.0)
                    ? static_cast<std::uint64_t>(std::llround(params_.depth_ttl_s * 1000.0))
                    : 0ull;
            double maxLifetimeS = params_.depth_max_lifetime_s;
            if (!std::isfinite(maxLifetimeS) || maxLifetimeS <= 0.0)
            {
                if (std::isfinite(params_.near_out_of_fov_max_ttl_s) && params_.near_out_of_fov_max_ttl_s > 0.0)
                {
                    maxLifetimeS = std::max(params_.depth_ttl_s, params_.near_out_of_fov_max_ttl_s);
                }
                else if (params_.depth_ttl_s > 0.0)
                {
                    maxLifetimeS = std::max(60.0, 3.0 * params_.depth_ttl_s);
                }
            }
            const std::uint64_t maxLifetimeMs =
                (maxLifetimeS > 0.0) ? static_cast<std::uint64_t>(std::llround(maxLifetimeS * 1000.0)) : 0ull;
            const std::uint64_t maxResumeExtendMs =
                (maxLifetimeMs > ttlMs) ? (maxLifetimeMs - ttlMs) : 0ull;
            const std::uint64_t holdDurMs = (refreshMs > holdStartMs_) ? (refreshMs - holdStartMs_) : 0ull;

            for (const std::size_t idx : occupiedSet_)
            {
                // Only extend cells already present before hold started; cells newly
                // observed during the hold keep their actual observation timestamp.
                if (holdStartMs_ > 0 && lastSeenMs_[idx] > holdStartMs_)
                {
                    continue;
                }
                const std::uint64_t proposed =
                    (holdStartMs_ > 0 && holdDurMs > 0)
                        ? std::min(refreshMs, lastSeenMs_[idx] + holdDurMs)
                        : refreshMs;
                if (maxLifetimeMs > 0 && lastRealSeenMs_[idx] > 0)
                {
                    const std::uint64_t capped = lastRealSeenMs_[idx] + maxResumeExtendMs;
                    lastSeenMs_[idx] = std::max(lastSeenMs_[idx], std::min(proposed, capped));
                }
                else
                {
                    lastSeenMs_[idx] = std::max(lastSeenMs_[idx], proposed);
                }
            }
        }
    }
    holdStartMs_ = 0;
}

bool OccupancyGrid::depthTtlHeld() const
{
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return depthTtlHoldCount_ > 0;
}

int OccupancyGrid::expireDepth(double now_s)
{
    if (!std::isfinite(now_s) || now_s < 0.0)
    {
        return 0;
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    if (!depthLayerEnabled() || params_.depth_ttl_s <= 0.0 || depthTtlHoldCount_ > 0 || occupiedSet_.empty())
    {
        return 0;
    }
    const std::uint64_t nowMs = static_cast<std::uint64_t>(std::llround(now_s * 1000.0));
    return expireDepthLocked(nowMs);
}

void OccupancyGrid::setDepthSourceModel(const std::string &source_id, const DepthSourceModel &model)
{
    if (model.p_hit <= 0.5 || model.p_hit >= 1.0 || model.p_miss <= 0.0 || model.p_miss >= 0.5)
    {
        throw std::invalid_argument("DepthSourceModel requires 0 < p_miss < 0.5 < p_hit < 1");
    }
    if (!std::isfinite(model.max_range) || model.max_range <= 0.0)
    {
        throw std::invalid_argument("DepthSourceModel requires max_range > 0");
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    depthSourceModels_[source_id] = model;
    ++configGen_;
}

void OccupancyGrid::setDepthSourceProfile(const std::string &source_id, const std::string &profile)
{
    DepthSourceModel model = DepthSourceModel::fromProfileName(profile);
    if (model.profile == DepthSourceProfile::Gt)
    {
        if (params_.depth_max_range_m > 0.0)
        {
            model.max_range = std::min(params_.max_range, params_.depth_max_range_m);
        }
        else if (params_.max_range > 0.0)
        {
            model.max_range = params_.max_range;
        }
    }
    setDepthSourceModel(source_id, model);
}

DepthSourceModel OccupancyGrid::depthSourceModel(const std::string &source_id) const
{
    std::shared_lock<std::shared_mutex> lock(mutex_);
    const auto it = depthSourceModels_.find(source_id);
    if (it != depthSourceModels_.end())
    {
        return it->second;
    }
    return DepthSourceModel::fromProfile(DepthSourceProfile::Gt);
}

bool OccupancyGrid::hasDepthSourceModel(const std::string &source_id) const
{
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return depthSourceModels_.find(source_id) != depthSourceModels_.end();
}

void OccupancyGrid::setDepthSourceTimeoutMs(const std::string &source_id, double timeout_ms)
{
    if (!std::isfinite(timeout_ms) || timeout_ms < 0.0)
    {
        throw std::invalid_argument("timeout_ms must be finite and >= 0");
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    sourceTimeoutMs_[source_id] = timeout_ms;
    const auto it = sourceObservations_.find(source_id);
    if (it != sourceObservations_.end())
    {
        it->second.timeout_ms = timeout_ms;
    }
}

void OccupancyGrid::invalidateDepthSourceObservation(const std::string &source_id)
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    sourceObservations_.erase(source_id);
}

void OccupancyGrid::setWallGateConfig(const WallGateConfig &config)
{
    if (!std::isfinite(config.tol_hard_m) || config.tol_hard_m < 0.0 ||
        !std::isfinite(config.tol_soft_m) || config.tol_soft_m < config.tol_hard_m ||
        !std::isfinite(config.keep_cell_m) || config.keep_cell_m <= 0.0)
    {
        throw std::invalid_argument("need 0 <= tol_hard_m <= tol_soft_m and keep_cell_m > 0");
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    wallGateConfig_ = config;
}

void OccupancyGrid::setWallGateEsdf(const EsdfView &view)
{
    if (!view.valid())
    {
        throw std::invalid_argument("setWallGateEsdf requires a valid EsdfView");
    }
    auto storage = std::make_shared<EsdfStorage>();
    const std::size_t n = view.size();
    storage->values.assign(view.data, view.data + n);
    if (view.interior_mask != nullptr)
    {
        storage->interior_mask.assign(view.interior_mask, view.interior_mask + n);
    }
    storage->bindView(view.nx, view.ny, view.nz, view.origin, view.resolution);

    std::unique_lock<std::shared_mutex> lock(mutex_);
    esdfStorage_ = std::move(storage);
}

void OccupancyGrid::setWallGateEsdf(std::shared_ptr<const EsdfStorage> storage)
{
    if (storage && !storage->view.valid())
    {
        throw std::invalid_argument("setWallGateEsdf requires a valid EsdfStorage");
    }
    std::unique_lock<std::shared_mutex> lock(mutex_);
    esdfStorage_ = std::move(storage);
}

void OccupancyGrid::clearWallGateEsdf()
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    esdfStorage_.reset();
}

WallGateConfig OccupancyGrid::wallGateConfig() const
{
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return wallGateConfig_;
}

WallGateStats OccupancyGrid::wallGateStats() const
{
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return wallGateStats_;
}

WallGateStats OccupancyGrid::lastWallGateStats() const
{
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return lastWallGateStats_;
}

void OccupancyGrid::resetWallGateStats()
{
    std::unique_lock<std::shared_mutex> lock(mutex_);
    wallGateStats_ = WallGateStats{};
    lastWallGateStats_ = WallGateStats{};
}

bool OccupancyGrid::denseIndex(const Vector3i &cell, std::size_t &index) const
{
    const Vector3i local = cell - denseLo_;
    if ((local.array() < 0).any() || (local.array() >= denseSize_.array()).any()) return false;
    index = (static_cast<std::size_t>(local(0)) * denseSize_(1) + local(1)) * denseSize_(2) + local(2);
    return true;
}

Vector3i OccupancyGrid::denseCell(std::size_t index) const
{
    const int z = static_cast<int>(index % denseSize_(2));
    index /= denseSize_(2);
    const int y = static_cast<int>(index % denseSize_(1));
    const int x = static_cast<int>(index / denseSize_(1));
    return denseLo_ + Vector3i(x, y, z);
}

bool OccupancyGrid::depthOccupied(const Vector3d &p) const
{
    std::size_t index;
    return denseIndex(cellOf(p), index) && logOdds_[index] >= logOcc_;
}

int OccupancyGrid::depthState(const Vector3d &p) const
{
    std::size_t index;
    if (!denseIndex(cellOf(p), index)) return 1;
    const float v = logOdds_[index];
    if (v >= logOcc_) return 2;
    if (v < logMin_) return 1;
    return 0;
}

double OccupancyGrid::visibleFreeDistance(const Vector3d &origin, const Vector3d &dir,
                                          double max_range, bool stop_at_unknown,
                                          bool check_inflated,
                                          int unknown_gap_tolerance_cells) const
{
    if (!origin.allFinite() || !dir.allFinite() || !std::isfinite(max_range) || max_range <= 0.0)
        return 0.0;
    const double dir_norm = dir.norm();
    if (dir_norm < 1e-12) return 0.0;
    const Vector3d u = dir / dir_norm;
    const int gap_tol = std::max(0, unknown_gap_tolerance_cells);

    const bool has_depth = depthLayerEnabled();
    if (!has_depth && !check_inflated && staticRaw_->empty())
        return max_range;

    Vector3i cell = cellOf(origin);
    Vector3i step;
    Vector3d tMax, tDelta;
    for (int i = 0; i < 3; i++)
    {
        step(i) = u(i) > 0.0 ? 1 : (u(i) < 0.0 ? -1 : 0);
        if (step(i) == 0)
        {
            tMax(i) = tDelta(i) = std::numeric_limits<double>::infinity();
            continue;
        }
        tDelta(i) = resolution_ / std::abs(u(i));
        tMax(i) = ((cell(i) + (step(i) > 0 ? 1 : 0)) * resolution_ - origin(i)) / u(i);
        if (tMax(i) < 0.0) tMax(i) = 0.0;
    }

    const auto &static_layer = check_inflated ? *inflated_ : *staticRaw_;
    const int max_steps = static_cast<int>(std::ceil((max_range / resolution_) * 3.0)) + 16;
    double t_curr = 0.0;
    bool seen_known_free = false;
    int consecutive_unknown = 0;
    double t_gap_start = 0.0;
    for (int k = 0; k < max_steps; k++)
    {
        if (static_layer.count(key(cell)) > 0)
            return std::min(consecutive_unknown > 0 ? t_gap_start : t_curr, max_range);
        bool is_unknown = false;
        if (has_depth)
        {
            std::size_t index;
            if (!denseIndex(cell, index))
            {
                if (stop_at_unknown) is_unknown = true;
            }
            else
            {
                const float v = logOdds_[index];
                if (v >= logOcc_)
                    return std::min(consecutive_unknown > 0 ? t_gap_start : t_curr, max_range);
                if (stop_at_unknown && v < logMin_) is_unknown = true;
            }
        }
        if (check_inflated)
        {
            const Vector3d center = (cell.cast<double>().array() + 0.5) * resolution_;
            if (inflatedOccupied(center))
                return std::min(consecutive_unknown > 0 ? t_gap_start : t_curr, max_range);
        }

        if (is_unknown)
        {
            if (!seen_known_free) return 0.0;
            if (consecutive_unknown == 0) t_gap_start = t_curr;
            ++consecutive_unknown;
            if (consecutive_unknown > gap_tol)
                return std::min(t_gap_start, max_range);
        }
        else
        {
            seen_known_free = true;
            consecutive_unknown = 0;
        }

        int axis = 0;
        if (tMax(1) < tMax(axis)) axis = 1;
        if (tMax(2) < tMax(axis)) axis = 2;
        const double t_next = tMax(axis);
        if (!std::isfinite(t_next) || t_next >= max_range)
            return consecutive_unknown > 0 ? std::min(t_gap_start, max_range) : max_range;
        t_curr = t_next;
        cell(axis) += step(axis);
        tMax(axis) += tDelta(axis);
    }
    return consecutive_unknown > 0 ? std::min(t_gap_start, max_range) : max_range;
}

float OccupancyGrid::depthLogOdds(const Vector3d &p) const
{
    std::size_t index;
    if (!denseIndex(cellOf(p), index)) return std::numeric_limits<float>::quiet_NaN();
    return logOdds_[index];
}

std::vector<Vector3d> OccupancyGrid::depthOccupiedCellCenters() const
{
    std::vector<std::size_t> indices(occupiedSet_.begin(), occupiedSet_.end());
    std::sort(indices.begin(), indices.end());
    std::vector<Vector3d> centers;
    centers.reserve(indices.size());
    for (const std::size_t i : indices)
        centers.push_back((denseCell(i).cast<double>().array() + 0.5) * resolution_);
    return centers;
}

std::pair<std::vector<Vector3d>, std::vector<std::uint8_t>> OccupancyGrid::depthOccupiedCellsWithSourceMasks() const
{
    std::vector<std::size_t> indices(occupiedSet_.begin(), occupiedSet_.end());
    std::sort(indices.begin(), indices.end());
    std::pair<std::vector<Vector3d>, std::vector<std::uint8_t>> out;
    out.first.reserve(indices.size());
    out.second.reserve(indices.size());
    for (const std::size_t i : indices)
    {
        out.first.push_back((denseCell(i).cast<double>().array() + 0.5) * resolution_);
        out.second.push_back(i < sourceMask_.size() ? sourceMask_[i] : 0u);
    }
    return out;
}

void OccupancyGrid::vote(std::size_t index, bool hit)
{
    if (hitVotes_[index] == 0 && missVotes_[index] == 0) touched_.push_back(index);
    std::uint16_t &count = hit ? hitVotes_[index] : missVotes_[index];
    if (count < std::numeric_limits<std::uint16_t>::max()) count++;
}

void OccupancyGrid::traverse(const Vector3d &from, const Vector3d &to, EndVote endVote,
                             double pre_miss_exempt_m, double far_clear_m)
{
    const Vector3d d = to - from;
    const double rayLen = d.norm();
    const Vector3d boxLo = denseLo_.cast<double>() * resolution_;
    const Vector3d boxHi = (denseLo_ + denseSize_).cast<double>() * resolution_;
    double t0 = 0.0, t1 = 1.0;
    for (int i = 0; i < 3; i++)
    {
        if (std::abs(d(i)) < 1e-12)
        {
            if (from(i) < boxLo(i) || from(i) >= boxHi(i)) return;
            continue;
        }
        double ta = (boxLo(i) - from(i)) / d(i), tb = (boxHi(i) - from(i)) / d(i);
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
    }
    if (t0 > t1) return;
    const bool endClipped = t1 < 1.0;

    const Vector3i maxCell = denseLo_ + denseSize_ - Vector3i::Ones();
    auto clampedCell = [&](const Vector3d &p) {
        return Vector3i(cellOf(p).cwiseMax(denseLo_).cwiseMin(maxCell));
    };
    Vector3i cell = clampedCell(from + t0 * d);
    const Vector3i endCell = clampedCell(from + t1 * d);

    Vector3i step;
    Vector3d tMax, tDelta;
    for (int i = 0; i < 3; i++)
    {
        step(i) = d(i) > 0.0 ? 1 : (d(i) < 0.0 ? -1 : 0);
        if (step(i) == 0)
        {
            tMax(i) = tDelta(i) = std::numeric_limits<double>::infinity();
            continue;
        }
        tDelta(i) = resolution_ / std::abs(d(i));
        tMax(i) = ((cell(i) + (step(i) > 0 ? 1 : 0)) * resolution_ - from(i)) / d(i);
    }

    const bool checkPreExempt = (pre_miss_exempt_m > 0.0 && endVote == EndVote::Hit && !endClipped && rayLen > 1e-9);
    const bool checkFarClear = (far_clear_m > 0.0 && rayLen > 1e-9);
    const Vector3d rayUnit = (rayLen > 1e-9) ? Vector3d(d / rayLen) : Vector3d::Zero();

    auto voteMissIfAllowed = [&](std::size_t idx, const Vector3i &c) {
        if (checkPreExempt || checkFarClear)
        {
            const Vector3d cellCenter = (c.cast<double>() + Vector3d::Constant(0.5)) * resolution_;
            const double distToEnd = (to - cellCenter).dot(rayUnit);
            if (checkPreExempt && distToEnd <= pre_miss_exempt_m)
            {
                return;
            }
            if (checkFarClear && logOdds_[idx] >= logOcc_ && distToEnd < far_clear_m)
            {
                return;
            }
        }
        vote(idx, false);
    };

    // Exactly the Manhattan distance in exact arithmetic; the bound keeps FP drift from wandering.
    const int steps = (endCell - cell).cwiseAbs().sum();
    std::size_t index;
    for (int k = 0; k < steps && cell != endCell; k++)
    {
        if (denseIndex(cell, index)) voteMissIfAllowed(index, cell);
        int axis;
        tMax.minCoeff(&axis);
        cell(axis) += step(axis);
        tMax(axis) += tDelta(axis);
    }
    if (denseIndex(endCell, index))
    {
        if (endClipped)
        {
            // Ray exited the dense box before reaching its endpoint, so endCell is part of the free prefix.
            voteMissIfAllowed(index, endCell);
        }
        else if (endVote == EndVote::Hit)
        {
            vote(index, true);
        }
        else if (endVote == EndVote::Miss)
        {
            voteMissIfAllowed(index, endCell);
        }
        // EndVote::None: vote neither hit nor miss on the endpoint cell.
    }
}

void OccupancyGrid::inflateDense(std::size_t index, int delta)
{
    const Vector3i center = denseCell(index);
    std::size_t i;
    if (sphereInflation_)
    {
        for (const auto &off : depthSphereOffsets_)
            if (denseIndex(center + off, i)) inflationCount_[i] += delta;
        return;
    }
    const Vector3i maxCell = denseLo_ + denseSize_ - Vector3i::Ones();
    const Vector3i lo = (center.array() - depthInflationCells_).matrix().cwiseMax(denseLo_);
    const Vector3i hi = (center.array() + depthInflationCells_).matrix().cwiseMin(maxCell);
    for (int x = lo(0); x <= hi(0); x++)
        for (int y = lo(1); y <= hi(1); y++)
            for (int z = lo(2); z <= hi(2); z++)
                if (denseIndex(Vector3i(x, y, z), i)) inflationCount_[i] += delta;
}

bool OccupancyGrid::shouldSkipDa3FrontalCloseWall(
    const Vector3d &origin, const Matrix3d &rotation, const DepthSourceModel &model) const
{
    if (!model.frontal_close_wall_skip || model.frontal_wall_max_dist_m <= 0.0)
    {
        return false;
    }
    const Vector3d camAxis = rotation.col(2).normalized();
    if (!camAxis.allFinite() || !origin.allFinite())
    {
        return false;
    }
    const double maxDist = model.frontal_wall_max_dist_m;
    const double cosThresh = std::cos(model.frontal_wall_max_angle_deg * (3.14159265358979323846 / 180.0));

    if (esdfStorage_ && esdfStorage_->view.valid())
    {
        const EsdfView &esdf = esdfStorage_->view;
        const double esdfRes = esdf.resolution;
        const double stepSize = std::max(0.01, 0.5 * std::min(resolution_, esdfRes));
        // Allow float rounding margin above 0.5 * resolution when a wall sits between voxel centers.
        const double hitThresh = 0.5 * std::max(resolution_, esdfRes) + 1e-4;
        const double eps = std::max(1e-3, 0.5 * esdfRes);
        for (double t = 0.0; t < maxDist; t += stepSize)
        {
            const Vector3d p = origin + t * camAxis;
            if (!esdf.inBounds(p) || !esdf.isInterior(p))
            {
                break;
            }
            const double d = esdf.queryTrilinear(p);
            if (d <= hitThresh)
            {
                // Evaluate the gradient one step before the wall (free-space side) so central
                // differences do not straddle an unsigned ESDF minimum where gx cancels or flips.
                const Vector3d pGrad = (t > 0.0) ? (origin + std::max(0.0, t - stepSize) * camAxis) : p;
                const double gx = esdf.queryTrilinear(pGrad + Vector3d(eps, 0.0, 0.0)) -
                                  esdf.queryTrilinear(pGrad - Vector3d(eps, 0.0, 0.0));
                const double gy = esdf.queryTrilinear(pGrad + Vector3d(0.0, eps, 0.0)) -
                                  esdf.queryTrilinear(pGrad - Vector3d(0.0, eps, 0.0));
                const double gz = esdf.queryTrilinear(pGrad + Vector3d(0.0, 0.0, eps)) -
                                  esdf.queryTrilinear(pGrad - Vector3d(0.0, 0.0, eps));
                const Vector3d grad(gx, gy, gz);
                const double gn = grad.norm();
                if (gn > 1e-9)
                {
                    const Vector3d normal = grad / gn;
                    if ((-camAxis).dot(normal) >= cosThresh)
                    {
                        return true;
                    }
                }
                return false;
            }
        }
        return false;
    }

    if (!staticRaw_->empty())
    {
        const double stepSize = std::max(0.01, 0.5 * resolution_);
        for (double t = 0.0; t < maxDist; t += stepSize)
        {
            const Vector3d p = origin + t * camAxis;
            const Vector3i c = cellOf(p);
            if (staticRaw_->count(key(c)) > 0)
            {
                Vector3d normal = Vector3d::Zero();
                for (int dx = -1; dx <= 1; ++dx)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dz = -1; dz <= 1; ++dz)
                        {
                            if (dx == 0 && dy == 0 && dz == 0) continue;
                            if (staticRaw_->count(key(c + Vector3i(dx, dy, dz))) == 0)
                            {
                                normal += Vector3d(dx, dy, dz);
                            }
                        }
                const double nn = normal.norm();
                if (nn > 1e-9 && (-camAxis).dot(normal / nn) >= cosThresh)
                {
                    return true;
                }
                return false;
            }
        }
    }
    return false;
}

int OccupancyGrid::expireDepthLocked(std::uint64_t nowMs)
{
    if (params_.depth_ttl_s <= 0.0 || depthTtlHoldCount_ > 0 || occupiedSet_.empty())
    {
        return 0;
    }
    const std::uint64_t ttlMs = static_cast<std::uint64_t>(std::llround(params_.depth_ttl_s * 1000.0));
    const bool maxTtlValid =
        std::isfinite(params_.near_out_of_fov_max_ttl_s) && params_.near_out_of_fov_max_ttl_s > 0.0;
    const bool nearKeepEnabled =
        maxTtlValid &&
        std::isfinite(params_.near_out_of_fov_keep_radius_m) && params_.near_out_of_fov_keep_radius_m > 0.0;
    const double nearKeepR2 =
        nearKeepEnabled ? (params_.near_out_of_fov_keep_radius_m * params_.near_out_of_fov_keep_radius_m) : 0.0;
    const std::uint64_t nearMaxTtlMs =
        maxTtlValid
            ? std::max(ttlMs, static_cast<std::uint64_t>(std::llround(params_.near_out_of_fov_max_ttl_s * 1000.0)))
            : 0ull;

    int expired = 0;
    for (auto it = occupiedSet_.begin(); it != occupiedSet_.end();)
    {
        const std::size_t idx = *it;
        const std::uint64_t seenMs = lastSeenMs_[idx];
        if (nowMs >= seenMs && (nowMs - seenMs) > ttlMs)
        {
            const std::uint64_t ageMs = nowMs - seenMs;
            bool retain = false;
            if (maxTtlValid && ageMs <= nearMaxTtlMs && !sourceObservations_.empty())
            {
                const Vector3d pCell = (denseCell(idx).cast<double>() + Vector3d::Constant(0.5)) * resolution_;
                bool anyVisibleUnoccluded = false;
                bool anyRetainable = false;
                for (const auto &kv : sourceObservations_)
                {
                    const SourceCameraObservation &obs = kv.second;
                    if (!obs.valid) continue;
                    double obsTimeoutMs = obs.timeout_ms;
                    if (obsTimeoutMs <= 0.0)
                    {
                        const auto tIt = sourceTimeoutMs_.find(kv.first);
                        if (tIt != sourceTimeoutMs_.end()) obsTimeoutMs = tIt->second;
                    }
                    if (obsTimeoutMs > 0.0 && nowMs >= obs.stamp_ms &&
                        static_cast<double>(nowMs - obs.stamp_ms) > obsTimeoutMs)
                    {
                        continue;
                    }
                    const Vector3d diff = pCell - obs.origin;
                    const Vector3d pCam = obs.rotation.transpose() * diff;
                    bool inGeomFov = false;
                    double u = 0.0, v = 0.0;
                    if (pCam.z() >= obs.min_range && pCam.z() <= obs.max_range)
                    {
                        u = obs.fx * (pCam.x() / pCam.z()) + obs.cx;
                        v = obs.fy * (pCam.y() / pCam.z()) + obs.cy;
                        inGeomFov = (u >= 0.0 && u < static_cast<double>(obs.width) &&
                                     v >= 0.0 && v < static_cast<double>(obs.height));
                    }
                    if (inGeomFov)
                    {
                        constexpr int kCoarse = SourceCameraObservation::kCoarseSize;
                        const int bx = std::clamp(static_cast<int>((u * kCoarse) / obs.width), 0, kCoarse - 1);
                        const int by = std::clamp(static_cast<int>((v * kCoarse) / obs.height), 0, kCoarse - 1);
                        const float bz = obs.coarse_z[static_cast<std::size_t>(by) * kCoarse + bx];
                        if (std::isnan(bz) || pCam.z() > static_cast<double>(bz) + resolution_)
                        {
                            // NaN block (<50% valid) or occluded by foreground surface -> retain up to 12s.
                            anyRetainable = true;
                        }
                        else
                        {
                            anyVisibleUnoccluded = true;
                            break;
                        }
                    }
                    else if (nearKeepEnabled && diff.squaredNorm() <= nearKeepR2)
                    {
                        anyRetainable = true;
                    }
                }
                retain = (!anyVisibleUnoccluded && anyRetainable);
            }
            if (retain)
            {
                ++it;
                continue;
            }
            inflateDense(idx, -1);
            logOdds_[idx] = logUnknown_;
            lastRealSeenMs_[idx] = 0;
            if (idx < sourceMask_.size()) sourceMask_[idx] = 0;
            it = occupiedSet_.erase(it);
            ++expired;
        }
        else
        {
            ++it;
        }
    }
    return expired;
}

DepthIntegrationStats OccupancyGrid::lastIntegrationStats(const std::string &source_id) const
{
    const std::string &key = source_id.empty() ? lastIntegrationSourceId_ : source_id;
    const auto it = lastIntegrationStatsBySource_.find(key);
    if (it != lastIntegrationStatsBySource_.end())
    {
        return it->second;
    }
    return DepthIntegrationStats{};
}

void OccupancyGrid::preprocessDepthFrame(const float *depth, int width, int height, double fx, double fy,
                                         double effMinRange, double effectiveMaxRange, bool spatialFilter,
                                         int skip, std::vector<float> &filteredDepth, std::vector<float> &coarseZ) const
{
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const int prepSkip = (spatialFilter && skip > 1) ? skip : 1;
    if (width > 0 && height > 0)
    {
        filteredDepth.assign(static_cast<std::size_t>(width) * height, kNaN);
        for (int v = 0; v < height; v += prepSkip)
        {
            for (int u = 0; u < width; u += prepSkip)
            {
                const std::size_t idx = static_cast<std::size_t>(v) * width + u;
                const float z = depth[idx];
                if (std::isnan(z) || z < effMinRange)
                {
                    continue;
                }
                if (!spatialFilter || z > effectiveMaxRange)
                {
                    filteredDepth[idx] = z;
                    continue;
                }
                std::array<float, 8> neighbors{};
                int count = 0;
                for (int dv = -1; dv <= 1; ++dv)
                {
                    const int nv = v + dv;
                    if (nv < 0 || nv >= height) continue;
                    for (int du = -1; du <= 1; ++du)
                    {
                        if (du == 0 && dv == 0) continue;
                        const int nu = u + du;
                        if (nu < 0 || nu >= width) continue;
                        const float nz = depth[static_cast<std::size_t>(nv) * width + nu];
                        if (std::isfinite(nz) && nz >= effMinRange)
                        {
                            neighbors[count++] = nz;
                        }
                    }
                }
                if (count < 5)
                {
                    continue;
                }
                std::sort(neighbors.begin(), neighbors.begin() + count);
                const float med = (count % 2 == 1)
                                      ? neighbors[count / 2]
                                      : 0.5f * (neighbors[count / 2 - 1] + neighbors[count / 2]);
                const double tol = std::max(0.15, 0.15 * static_cast<double>(z));
                const float zOut = (std::abs(static_cast<double>(z) - static_cast<double>(med)) > tol) ? med : z;
                if (std::isfinite(zOut) && zOut >= effMinRange)
                {
                    filteredDepth[idx] = zOut;
                }
            }
        }
    }
    else
    {
        filteredDepth.clear();
    }

    if (width > 0 && height > 0 && fx > 0.0 && fy > 0.0)
    {
        constexpr int kCoarse = SourceCameraObservation::kCoarseSize;
        coarseZ.assign(kCoarse * kCoarse, kNaN);
        const int maxSampleV = ((height - 1) / prepSkip) * prepSkip;
        const int maxSampleU = ((width - 1) / prepSkip) * prepSkip;
        for (int by = 0; by < kCoarse; ++by)
        {
            int v0 = (by * height) / kCoarse;
            int v1 = ((by + 1) * height) / kCoarse;
            if (v1 <= v0)
            {
                v0 = std::min(height - 1, v0);
                v1 = v0 + 1;
            }
            int vs = v0;
            int ve = v1;
            if (prepSkip > 1)
            {
                vs = ((v0 + prepSkip - 1) / prepSkip) * prepSkip;
                if (vs >= v1)
                {
                    // Cell height is smaller than prepSkip and falls between sampled rows:
                    // snap to the nearest sampled row so coarseZ does not drop the cell.
                    const int vMid = (v0 + v1 - 1) / 2;
                    vs = std::clamp(((vMid + prepSkip / 2) / prepSkip) * prepSkip, 0, maxSampleV);
                    ve = vs + 1;
                }
            }
            for (int bx = 0; bx < kCoarse; ++bx)
            {
                int u0 = (bx * width) / kCoarse;
                int u1 = ((bx + 1) * width) / kCoarse;
                if (u1 <= u0)
                {
                    u0 = std::min(width - 1, u0);
                    u1 = u0 + 1;
                }
                int us = u0;
                int ue = u1;
                if (prepSkip > 1)
                {
                    us = ((u0 + prepSkip - 1) / prepSkip) * prepSkip;
                    if (us >= u1)
                    {
                        // Cell width is smaller than prepSkip and falls between sampled cols:
                        // snap to the nearest sampled col so coarseZ does not drop the cell.
                        const int uMid = (u0 + u1 - 1) / 2;
                        us = std::clamp(((uMid + prepSkip / 2) / prepSkip) * prepSkip, 0, maxSampleU);
                        ue = us + 1;
                    }
                }
                int totalPx = 0;
                int validPx = 0;
                float minZ = std::numeric_limits<float>::infinity();
                for (int v = vs; v < ve; v += prepSkip)
                {
                    for (int u = us; u < ue; u += prepSkip)
                    {
                        ++totalPx;
                        const float z = filteredDepth[static_cast<std::size_t>(v) * width + u];
                        if (!std::isnan(z))
                        {
                            ++validPx;
                            if (z < minZ) minZ = z;
                        }
                    }
                }
                if (totalPx > 0 && validPx * 2 >= totalPx)
                {
                    coarseZ[static_cast<std::size_t>(by) * kCoarse + bx] = minZ;
                }
            }
        }
    }
    else
    {
        coarseZ.clear();
    }
}

void OccupancyGrid::castDepthRaysLocked(const std::vector<float> &filteredDepth, int width, int height,
                                        double fx, double fy, double cx, double cy,
                                        const Matrix3d &rotation, const Vector3d &origin,
                                        int skip, double effectiveMaxRange, bool effAllowFreeClear,
                                        double preMissExemptM, double farClearM, double backThicknessM,
                                        bool hasSourceModel, const DepthSourceModel &model,
                                        DepthIntegrationStats &stats)
{
    auto voteHitOnly = [this](const Vector3d &pHit) {
        std::size_t idx;
        if (denseIndex(cellOf(pHit), idx))
        {
            vote(idx, true);
        }
    };

    auto voteHitWithBackThickness = [&](const Vector3d &pHit, const Vector3d &rayDirWorld) {
        if (backThicknessM <= 0.0)
        {
            return;
        }
        const double step = std::max(0.01, 0.5 * resolution_);
        for (double s = step; s <= backThicknessM + 1e-9; s += step)
        {
            voteHitOnly(pHit + s * rayDirWorld);
        }
    };

    const WallGateConfig activeWallGate =
        (hasSourceModel && model.wall_gate.enabled) ? model.wall_gate : wallGateConfig_;
    const bool useWallGate = activeWallGate.enabled && esdfStorage_ && esdfStorage_->view.valid();

    if (!useWallGate)
    {
        for (int v = 0; v < height; v += skip)
            for (int u = 0; u < width; u += skip)
            {
                const float z = filteredDepth[static_cast<std::size_t>(v) * width + u];
                if (std::isnan(z)) continue;
                // Pixel u samples its ray at (u - cx), matching DepthRenderer.
                const Vector3d rayOptical((u - cx) / fx, (v - cy) / fy, 1.0);
                const Vector3d rayDirWorld = rotation * rayOptical.normalized();
                stats.points++;
                if (z > effectiveMaxRange)
                {
                    if (effAllowFreeClear)
                        traverse(origin, origin + rayDirWorld * effectiveMaxRange, EndVote::Miss,
                                 0.0, farClearM);
                }
                else
                {
                    const Vector3d pHit = origin + rotation * (static_cast<double>(z) * rayOptical);
                    if (effAllowFreeClear)
                        traverse(origin, pHit, EndVote::Hit, preMissExemptM, farClearM);
                    else
                        voteHitOnly(pHit);
                    voteHitWithBackThickness(pHit, rayDirWorld);
                }
            }
        return;
    }

    const EsdfView &esdf = esdfStorage_->view;
    const double tolHard = activeWallGate.tol_hard_m;
    const double tolSoft = activeWallGate.tol_soft_m;
    const double invKeepCell = 1.0 / activeWallGate.keep_cell_m;
    auto anchorCellOf = [invKeepCell](const Vector3d &p) -> Vector3i {
        return (p * invKeepCell).array().floor().cast<int>();
    };

    anchorCells_.clear();
    midBandHits_.clear();
    WallGateStats frameStats;

    // Pass 1: classify endpoints against ESDF + interior mask, mark coarse-grid
    // anchor cells for d >= tol_soft_m, traverse definitive rays immediately, and
    // buffer mid-band [tol_hard_m, tol_soft_m) endpoints for Pass 2.
    for (int v = 0; v < height; v += skip)
        for (int u = 0; u < width; u += skip)
        {
            const float z = filteredDepth[static_cast<std::size_t>(v) * width + u];
            if (std::isnan(z)) continue;
            const Vector3d rayOptical((u - cx) / fx, (v - cy) / fy, 1.0);
            const Vector3d rayDirWorld = rotation * rayOptical.normalized();
            stats.points++;
            if (z > effectiveMaxRange)
            {
                if (effAllowFreeClear)
                    traverse(origin, origin + rayDirWorld * effectiveMaxRange, EndVote::Miss,
                             0.0, farClearM);
                continue;
            }
            const Vector3d pHit = origin + rotation * (static_cast<double>(z) * rayOptical);
            frameStats.total_rays++;
            if (!esdf.inBounds(pHit) || !esdf.isInterior(pHit))
            {
                // Conservative: never block out-of-ESDF or outside-interior-mask hits.
                frameStats.unmasked_hits++;
                if (effAllowFreeClear)
                    traverse(origin, pHit, EndVote::Hit, preMissExemptM, farClearM);
                else
                    voteHitOnly(pHit);
                voteHitWithBackThickness(pHit, rayDirWorld);
                continue;
            }
            const double d = esdf.queryTrilinear(pHit);
            if (d >= tolSoft)
            {
                anchorCells_.insert(key(anchorCellOf(pHit)));
                frameStats.direct_hits++;
                if (effAllowFreeClear)
                    traverse(origin, pHit, EndVote::Hit, preMissExemptM, farClearM);
                else
                    voteHitOnly(pHit);
                voteHitWithBackThickness(pHit, rayDirWorld);
            }
            else if (d < tolHard)
            {
                frameStats.blocked_wall_hits++;
                if (effAllowFreeClear)
                    traverse(origin, pHit, EndVote::None, preMissExemptM, farClearM);
            }
            else
            {
                midBandHits_.push_back(pHit);
            }
        }

    // Pass 2: resolve mid-band hits [tol_hard_m, tol_soft_m) via 27-neighbor coarse anchor lookup.
    for (const Vector3d &pHit : midBandHits_)
    {
        const Vector3i c = anchorCellOf(pHit);
        bool anchored = false;
        if (!anchorCells_.empty())
        {
            for (int dx = -1; dx <= 1 && !anchored; ++dx)
                for (int dy = -1; dy <= 1 && !anchored; ++dy)
                    for (int dz = -1; dz <= 1; ++dz)
                    {
                        if (anchorCells_.count(key(c + Vector3i(dx, dy, dz))) > 0)
                        {
                            anchored = true;
                            break;
                        }
                    }
        }
        if (anchored)
        {
            frameStats.anchor_kept_hits++;
            if (effAllowFreeClear)
                traverse(origin, pHit, EndVote::Hit, preMissExemptM, farClearM);
            else
                voteHitOnly(pHit);
            const Vector3d dVec = pHit - origin;
            const double dn = dVec.norm();
            if (dn > 1e-9) voteHitWithBackThickness(pHit, dVec / dn);
        }
        else
        {
            frameStats.blocked_wall_hits++;
            if (effAllowFreeClear)
                traverse(origin, pHit, EndVote::None, preMissExemptM, farClearM);
        }
    }
    anchorCells_.clear();
    midBandHits_.clear();

    lastWallGateStats_ = frameStats;
    wallGateStats_.total_rays += frameStats.total_rays;
    wallGateStats_.blocked_wall_hits += frameStats.blocked_wall_hits;
    wallGateStats_.anchor_kept_hits += frameStats.anchor_kept_hits;
    wallGateStats_.direct_hits += frameStats.direct_hits;
    wallGateStats_.unmasked_hits += frameStats.unmasked_hits;
    stats.wall_gate_total_rays = static_cast<int>(frameStats.total_rays);
    stats.wall_gate_blocked = static_cast<int>(frameStats.blocked_wall_hits);
    stats.wall_gate_anchor_kept = static_cast<int>(frameStats.anchor_kept_hits);
}

void OccupancyGrid::commitTouchedCellsLocked(const DepthSourceModel &model, float srcLogHit, float srcLogMiss,
                                             bool hasStamp, std::uint64_t nowMs, DepthIntegrationStats &stats)
{
    const std::uint8_t srcMask = depthSourceProfileMask(model.profile);
    for (const std::size_t i : touched_)
    {
        const bool wasOccupied = logOdds_[i] >= logOcc_;
        bool voteIsHit = false;
        bool hasDecision = true;
        if (model.ratio_voting)
        {
            const std::uint32_t total = static_cast<std::uint32_t>(hitVotes_[i]) + missVotes_[i];
            const double minHits = std::max(2.0, 0.2 * static_cast<double>(total));
            if (static_cast<double>(hitVotes_[i]) >= minHits)
            {
                voteIsHit = true;
            }
            else if (missVotes_[i] > 0)
            {
                voteIsHit = false;
            }
            else
            {
                hasDecision = false;
            }
        }
        else
        {
            // Any hit wins: rays to the far part of a face seen nearly edge-on cross the cells of its
            // near part, so a majority vote cleared such faces (docs/archive/jaxa_baseline_gazebo_port_plan.md).
            voteIsHit = (hitVotes_[i] > 0);
        }

        if (hasDecision)
        {
            // 1-frame max 1-step log-odds cap (EGO-Planner idiom).
            const float delta = voteIsHit ? srcLogHit : srcLogMiss;
            const float base = std::max(logOdds_[i], logMin_);
            logOdds_[i] = std::clamp(base + delta, logMin_, logMax_);
            if (voteIsHit)
            {
                if (hasStamp)
                {
                    lastSeenMs_[i] = std::max(lastSeenMs_[i], nowMs);
                    lastRealSeenMs_[i] = std::max(lastRealSeenMs_[i], nowMs);
                }
                if (i < sourceMask_.size())
                {
                    sourceMask_[i] |= srcMask;
                }
            }
            const bool occupied = logOdds_[i] >= logOcc_;
            if (!occupied && i < sourceMask_.size())
            {
                sourceMask_[i] = 0;
            }
            if (occupied != wasOccupied)
            {
                inflateDense(i, occupied ? 1 : -1);
                if (occupied)
                {
                    occupiedSet_.insert(i);
                }
                else
                {
                    occupiedSet_.erase(i);
                }
                stats.cells_flipped++;
            }
        }
        hitVotes_[i] = missVotes_[i] = 0;
    }
    stats.cells_updated = static_cast<int>(touched_.size());
    touched_.clear();

    if (hasStamp)
    {
        const int expired = expireDepthLocked(nowMs);
        stats.cells_expired += expired;
        stats.cells_flipped += expired;
    }
}

DepthIntegrationStats OccupancyGrid::integrateDepth(const float *depth, int width, int height, double fx, double fy,
                                                    double cx, double cy, const Matrix3d &rotation,
                                                    const Vector3d &origin, double stamp_s,
                                                    bool allow_free_clear, double min_range,
                                                    double max_range, int skip_pixel,
                                                    const std::string &source_id)
{
    if (skip_pixel < 0)
    {
        throw std::invalid_argument("skip_pixel must be >= 0 (0 uses configured default)");
    }
    if (!std::isfinite(min_range) || !std::isfinite(max_range))
    {
        throw std::invalid_argument("min_range and max_range must be finite");
    }

    auto computeParams = [&](const DepthLayerParams &params, bool hasSourceModel, const DepthSourceModel &model,
                             int &outSkip, double &outEffMinRange, double &outEffectiveMaxRange) {
        outSkip = (skip_pixel > 0) ? skip_pixel : params.skip_pixel;
        if (skip_pixel == 0 && model.target_points_per_axis > 0 && width > 0 && height > 0)
        {
            outSkip = std::max(1, std::min(width, height) / model.target_points_per_axis);
        }
        outEffMinRange = (min_range >= 0.0) ? min_range : params.min_range;
        double defaultMaxRange =
            hasSourceModel
                ? model.max_range
                : ((params.depth_max_range_m > 0.0) ? std::min(params.max_range, params.depth_max_range_m)
                                                    : params.max_range);
        if (hasSourceModel && model.profile == DepthSourceProfile::Gt && params.depth_max_range_m > 0.0)
        {
            defaultMaxRange = std::min(defaultMaxRange, params.depth_max_range_m);
        }
        outEffectiveMaxRange = (max_range > 0.0) ? max_range : defaultMaxRange;
        if (!std::isfinite(outEffMinRange) || !std::isfinite(outEffectiveMaxRange) ||
            outEffMinRange < 0.0 || outEffectiveMaxRange <= outEffMinRange)
        {
            throw std::invalid_argument("need finite 0 <= min_range < max_range");
        }
    };

    using Clock = std::chrono::steady_clock;

    // Snapshot config under shared_lock so preprocessing runs lock-free outside unique_lock.
    std::uint64_t snapGen = 0;
    DepthLayerParams snapParams;
    bool hasSourceModel = false;
    DepthSourceModel model = DepthSourceModel::fromProfile(DepthSourceProfile::Gt);
    const Clock::time_point sharedReq = Clock::now();
    Clock::time_point sharedLocked;
    {
        std::shared_lock<std::shared_mutex> sharedLock(mutex_);
        sharedLocked = Clock::now();
        if (!depthLayerEnabled()) throw std::logic_error("enableDepthLayer must be called before integrateDepth");
        snapGen = configGen_;
        snapParams = params_;
        const auto modelIt = depthSourceModels_.find(source_id);
        hasSourceModel = (modelIt != depthSourceModels_.end());
        if (hasSourceModel)
        {
            model = modelIt->second;
        }
    }

    int skip = 1;
    double effMinRange = 0.0;
    double effectiveMaxRange = 0.0;
    computeParams(snapParams, hasSourceModel, model, skip, effMinRange, effectiveMaxRange);

    std::vector<float> filteredDepth;
    std::vector<float> coarseZ;
    const Clock::time_point prepStart = Clock::now();
    preprocessDepthFrame(depth, width, height, fx, fy, effMinRange, effectiveMaxRange, model.spatial_filter,
                         skip, filteredDepth, coarseZ);
    const Clock::time_point prepEnd = Clock::now();

    DepthIntegrationStats stats;
    stats.prep_s = std::chrono::duration<double>(prepEnd - prepStart).count();

    const Clock::time_point requested = Clock::now();
    std::unique_lock<std::shared_mutex> lock(mutex_);
    const Clock::time_point locked = Clock::now();
    stats.lock_wait_s = std::chrono::duration<double>((sharedLocked - sharedReq) + (locked - requested)).count();
    if (!depthLayerEnabled()) throw std::logic_error("enableDepthLayer must be called before integrateDepth");

    // Fallback: if config changed while lock-free preprocessing ran, recompute under unique_lock.
    if (configGen_ != snapGen)
    {
        const auto modelIt = depthSourceModels_.find(source_id);
        hasSourceModel = (modelIt != depthSourceModels_.end());
        model = hasSourceModel ? modelIt->second : DepthSourceModel::fromProfile(DepthSourceProfile::Gt);
        computeParams(params_, hasSourceModel, model, skip, effMinRange, effectiveMaxRange);
        preprocessDepthFrame(depth, width, height, fx, fy, effMinRange, effectiveMaxRange, model.spatial_filter,
                             skip, filteredDepth, coarseZ);
    }

    const bool effAllowFreeClear = allow_free_clear && (!hasSourceModel || model.allow_free_clear);
    const float srcLogHit = hasSourceModel ? logit(model.p_hit) : logHit_;
    const float srcLogMiss = hasSourceModel ? logit(model.p_miss) : logMiss_;
    const double preMissExemptM = hasSourceModel ? model.pre_miss_exempt_m : 0.0;
    const double farClearM = hasSourceModel ? model.far_clear_m : 0.0;
    const double backThicknessM = hasSourceModel ? model.back_thickness_m : 0.0;

    const bool hasStamp = std::isfinite(stamp_s) && stamp_s >= 0.0;
    const std::uint64_t nowMs = hasStamp ? static_cast<std::uint64_t>(std::llround(stamp_s * 1000.0)) : 0ull;
    if (hasStamp)
    {
        lastDepthStampMs_ = std::max(lastDepthStampMs_, nowMs);
    }

    if (hasSourceModel && shouldSkipDa3FrontalCloseWall(origin, rotation, model))
    {
        stats.integrate_s = std::chrono::duration<double>(Clock::now() - locked).count();
        lastIntegrationTiming_ = {stats.lock_wait_s, stats.integrate_s};
        lastIntegrationPrepS_ = stats.prep_s;
        lastIntegrationSourceId_ = source_id;
        lastIntegrationStatsBySource_[source_id] = stats;
        return stats;
    }

    // Update 40x40 coarse z-buffer for this source_id.
    if (width > 0 && height > 0 && fx > 0.0 && fy > 0.0)
    {
        SourceCameraObservation &obs = sourceObservations_[source_id];
        obs.valid = true;
        obs.width = width;
        obs.height = height;
        obs.fx = fx;
        obs.fy = fy;
        obs.cx = cx;
        obs.cy = cy;
        obs.rotation = rotation;
        obs.origin = origin;
        obs.min_range = effMinRange;
        obs.max_range = effectiveMaxRange;
        obs.stamp_ms = nowMs;
        const auto tIt = sourceTimeoutMs_.find(source_id);
        if (tIt != sourceTimeoutMs_.end())
        {
            obs.timeout_ms = tIt->second;
        }
        obs.coarse_z = std::move(coarseZ);
    }

    castDepthRaysLocked(filteredDepth, width, height, fx, fy, cx, cy, rotation, origin,
                        skip, effectiveMaxRange, effAllowFreeClear, preMissExemptM, farClearM,
                        backThicknessM, hasSourceModel, model, stats);
    commitTouchedCellsLocked(model, srcLogHit, srcLogMiss, hasStamp, nowMs, stats);

    stats.integrate_s = std::chrono::duration<double>(Clock::now() - locked).count();
    lastIntegrationTiming_ = {stats.lock_wait_s, stats.integrate_s};
    lastIntegrationPrepS_ = stats.prep_s;
    lastIntegrationSourceId_ = source_id;
    lastIntegrationStatsBySource_[source_id] = stats;
    return stats;
}

}  // namespace sobits_intball2_gnc::mapping
