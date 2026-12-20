#pragma once

#include "sobits_intball2_gnc_cpp/mapping/esdf_view.hpp"

#include <Eigen/Eigen>

#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sobits_intball2_gnc::mapping
{

struct DepthLayerParams
{
    double p_hit = 0.65;
    double p_miss = 0.35;
    double p_min = 0.12;
    double p_max = 0.90;
    double p_occ = 0.80;
    double min_range = 0.25;
    double max_range = 3.0;
    int skip_pixel = 1;
    bool init_unknown = false;
    double depth_ttl_s = 0.0;
    double depth_max_range_m = 0.0;
    double near_out_of_fov_keep_radius_m = 0.0;
    double near_out_of_fov_max_ttl_s = 0.0;
    // Absolute max lifetime cap (s) when hold/resume is repeated without real observation.
    // 0.0 means auto: max(depth_ttl_s, near_out_of_fov_max_ttl_s) if near_out_of_fov_max_ttl_s > 0 else 3 * depth_ttl_s.
    double depth_max_lifetime_s = 0.0;
};

enum class DepthSourceProfile : std::uint8_t
{
    Gt = 0,
    Stereo = 1,
    Da3 = 2,
};

inline constexpr std::uint8_t kSourceMaskGt = 1u << 0;
inline constexpr std::uint8_t kSourceMaskStereo = 1u << 1;
inline constexpr std::uint8_t kSourceMaskDa3 = 1u << 2;

inline std::uint8_t depthSourceProfileMask(DepthSourceProfile profile)
{
    switch (profile)
    {
        case DepthSourceProfile::Gt:
            return kSourceMaskGt;
        case DepthSourceProfile::Stereo:
            return kSourceMaskStereo;
        case DepthSourceProfile::Da3:
            return kSourceMaskDa3;
    }
    return kSourceMaskGt;
}

struct WallGateConfig
{
    bool enabled = false;
    double tol_hard_m = 0.12;
    double tol_soft_m = 0.20;
    double keep_cell_m = 0.15;
};

struct DepthSourceModel
{
    DepthSourceProfile profile = DepthSourceProfile::Gt;
    double p_hit = 0.65;
    double p_miss = 0.35;
    bool spatial_filter = false;
    bool ratio_voting = false;
    double pre_miss_exempt_m = 0.0;
    double back_thickness_m = 0.0;
    bool allow_free_clear = true;
    double far_clear_m = 0.0;
    double max_range = 3.0;
    int target_points_per_axis = 0;
    WallGateConfig wall_gate;
    bool frontal_close_wall_skip = false;
    double frontal_wall_max_angle_deg = 45.0;
    double frontal_wall_max_dist_m = 0.45;

    static DepthSourceProfile parseProfile(const std::string &name);
    static DepthSourceModel fromProfile(DepthSourceProfile profile);
    static DepthSourceModel fromProfileName(const std::string &name);
};

struct WallGateStats
{
    std::uint64_t total_rays = 0;
    std::uint64_t blocked_wall_hits = 0;
    std::uint64_t anchor_kept_hits = 0;
    std::uint64_t direct_hits = 0;
    std::uint64_t unmasked_hits = 0;
};

struct DepthIntegrationStats
{
    int points = 0;
    int cells_updated = 0;
    int cells_flipped = 0;
    int cells_expired = 0;
    double lock_wait_s = 0.0;
    double integrate_s = 0.0;
    double prep_s = 0.0;
    int wall_gate_total_rays = 0;
    int wall_gate_blocked = 0;
    int wall_gate_anchor_kept = 0;
};

enum class EndVote : std::uint8_t
{
    Miss = 0,  // Vote miss on endpoint cell (free ray).
    Hit = 1,   // Vote hit on endpoint cell (unless clipped at dense box boundary).
    None = 2,  // Vote miss on free prefix only; vote neither hit nor miss on endpoint cell.
};

// Two layers, cube-inflated by ceil(static_inflation/resolution) and
// ceil(depth_inflation/resolution) cells respectively: a sparse static layer
// (addPoint/addBox, never cleared) and an optional dense log-odds layer fed by depth images
// inside a fixed box. Outside everything added, cells are free.
//
// Queries (inflatedOccupied, depthOccupied, ...) do not lock, so callers that may run
// concurrently with a writer hold readLock() for the whole query batch.
class OccupancyGrid
{
public:
    OccupancyGrid(double resolution, double inflation);
    OccupancyGrid(double resolution, double static_inflation, double depth_inflation, bool sphere_inflation = false);

    void addPoint(const Eigen::Vector3d &p);
    void addBox(const Eigen::Vector3d &center, const Eigen::Vector3d &halfExtent);
    bool staticOccupied(const Eigen::Vector3d &p) const;
    bool staticRawOccupied(const Eigen::Vector3d &p) const;
    bool inflatedOccupied(const Eigen::Vector3d &p) const;
    double resolution() const { return resolution_; }
    double staticInflation() const { return staticInflation_; }
    double depthInflation() const { return depthInflation_; }
    int staticInflationCells() const { return staticInflationCells_; }
    int depthInflationCells() const { return depthInflationCells_; }
    bool sphereInflation() const { return sphereInflation_; }

    void enableDepthLayer(const Eigen::Vector3d &lower, const Eigen::Vector3d &upper,
                          const DepthLayerParams &params = DepthLayerParams());
    bool depthLayerEnabled() const { return !logOdds_.empty(); }
    void clearDepthLayer();
    // Initialize UNKNOWN cells within radius_m of center to KNOWN_FREE (logMin_).
    // Never overwrites static-occupied cells; preserves depth-occupied cells when preserve_occupied is true.
    std::size_t clearSphereKnownFree(const Eigen::Vector3d &center, double radius_m, bool preserve_occupied = true);
    // Pause/resume TTL-based expiry of depth-occupied cells (miss rays still clear).
    // Calls nest via a reference count; when the final hold ends and
    // refresh_timestamps is true, pre-hold occupied cells' timestamps are
    // refreshed to now_s (or the latest integrated stamp if now_s < 0).
    void holdDepthTtl(double now_s = -1.0);
    void resumeDepthTtl(double now_s = -1.0, bool refresh_timestamps = true);
    bool depthTtlHeld() const;
    // Expire depth-occupied cells whose TTL has elapsed at now_s, independent of integrateDepth.
    int expireDepth(double now_s);

    // Source-id-keyed DepthSourceModel configuration (Pillar 4b-1 / 4b-2).
    void setDepthSourceModel(const std::string &source_id, const DepthSourceModel &model);
    void setDepthSourceProfile(const std::string &source_id, const std::string &profile);
    void setDepthSourceTimeoutMs(const std::string &source_id, double timeout_ms);
    void invalidateDepthSourceObservation(const std::string &source_id);
    DepthSourceModel depthSourceModel(const std::string &source_id) const;
    bool hasDepthSourceModel(const std::string &source_id) const;

    // 2-band ESDF wall gate configuration (default OFF).
    void setWallGateConfig(const WallGateConfig &config);
    WallGateConfig wallGateConfig() const;
    void setWallGateEsdf(const EsdfView &view);
    void setWallGateEsdf(std::shared_ptr<const EsdfStorage> storage);
    void clearWallGateEsdf();
    WallGateStats wallGateStats() const;
    WallGateStats lastWallGateStats() const;
    void resetWallGateStats();

    // depth: row-major z-depth [m] (REP 117: -inf too close, +inf nothing within range, NaN invalid).
    // rotation: optical frame -> grid frame, origin: camera position in grid frame.
    DepthIntegrationStats integrateDepth(const float *depth, int width, int height, double fx, double fy,
                                         double cx, double cy, const Eigen::Matrix3d &rotation,
                                         const Eigen::Vector3d &origin, double stamp_s = -1.0,
                                         bool allow_free_clear = true, double min_range = -1.0,
                                         double max_range = -1.0, int skip_pixel = 0,
                                         const std::string &source_id = "primary");
    bool depthOccupied(const Eigen::Vector3d &p) const;
    // Depth-layer state of the cell containing p: 0=FREE (logMin_ <= v < logOcc_),
    // 1=UNKNOWN (v < logMin_ or outside dense box), 2=OCCUPIED (v >= logOcc_).
    int depthState(const Eigen::Vector3d &p) const;
    // Raycast along unit(dir) from origin up to max_range, returning distance to the
    // first occupied cell (or UNKNOWN cell when stop_at_unknown is true).
    // When unknown_gap_tolerance_cells > 0 and stop_at_unknown is true, tolerates
    // up to unknown_gap_tolerance_cells consecutive UNKNOWN cells only when
    // bracketed by KNOWN_FREE on both sides (never skips occupied cells or
    // leading UNKNOWN at origin).
    double visibleFreeDistance(const Eigen::Vector3d &origin, const Eigen::Vector3d &dir,
                               double max_range, bool stop_at_unknown = true,
                               bool check_inflated = false,
                               int unknown_gap_tolerance_cells = 0) const;
    // Raw log-odds value of the dense depth cell containing p, or NaN if outside / disabled.
    float depthLogOdds(const Eigen::Vector3d &p) const;
    std::size_t occupiedSetSize() const { return occupiedSet_.size(); }
    // (lock_wait_s, integrate_s) of the last integrateDepth, for diagnosing writer starvation.
    std::pair<double, double> lastIntegrationTiming() const { return lastIntegrationTiming_; }
    double lastIntegrationPrepS() const { return lastIntegrationPrepS_; }
    // Full DepthIntegrationStats for source_id (or the most recently integrated source when empty).
    DepthIntegrationStats lastIntegrationStats(const std::string &source_id = "") const;
    std::vector<Eigen::Vector3d> depthOccupiedCellCenters() const;
    std::pair<std::vector<Eigen::Vector3d>, std::vector<std::uint8_t>> depthOccupiedCellsWithSourceMasks() const;

    std::shared_lock<std::shared_mutex> readLock() const { return std::shared_lock<std::shared_mutex>(mutex_); }
    // Consistent copy for a long read (a planner solve) so writers are not blocked meanwhile.
    // The static layer and ESDF storage are shared until mutated.
    std::unique_ptr<OccupancyGrid> snapshot() const;

private:
    static int computeInflationCells(double inflation, double resolution);
    Eigen::Vector3i cellOf(const Eigen::Vector3d &p) const;
    OccupancyGrid(const OccupancyGrid &other, std::shared_lock<std::shared_mutex> &);
    void addCell(const Eigen::Vector3i &cell);
    void ownStaticLayer();
    static std::int64_t key(const Eigen::Vector3i &cell);

    bool denseIndex(const Eigen::Vector3i &cell, std::size_t &index) const;
    Eigen::Vector3i denseCell(std::size_t index) const;
    void traverse(const Eigen::Vector3d &from, const Eigen::Vector3d &to, EndVote endVote,
                  double pre_miss_exempt_m = 0.0, double far_clear_m = 0.0);
    void vote(std::size_t index, bool hit);
    void inflateDense(std::size_t index, int delta);
    int expireDepthLocked(std::uint64_t nowMs);
    bool shouldSkipDa3FrontalCloseWall(const Eigen::Vector3d &origin, const Eigen::Matrix3d &rotation,
                                      const DepthSourceModel &model) const;
    void preprocessDepthFrame(const float *depth, int width, int height, double fx, double fy,
                              double effMinRange, double effectiveMaxRange, bool spatialFilter,
                              int skip, std::vector<float> &filteredDepth, std::vector<float> &coarseZ) const;
    void castDepthRaysLocked(const std::vector<float> &filteredDepth, int width, int height,
                             double fx, double fy, double cx, double cy,
                             const Eigen::Matrix3d &rotation, const Eigen::Vector3d &origin,
                             int skip, double effectiveMaxRange, bool effAllowFreeClear,
                             double preMissExemptM, double farClearM, double backThicknessM,
                             bool hasSourceModel, const DepthSourceModel &model,
                             DepthIntegrationStats &stats);
    void commitTouchedCellsLocked(const DepthSourceModel &model, float srcLogHit, float srcLogMiss,
                                  bool hasStamp, std::uint64_t nowMs, DepthIntegrationStats &stats);

    struct SourceCameraObservation
    {
        static constexpr int kCoarseSize = 40;
        bool valid = false;
        int width = 0;
        int height = 0;
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
        Eigen::Vector3d origin = Eigen::Vector3d::Zero();
        double min_range = 0.25;
        double max_range = 2.5;
        std::uint64_t stamp_ms = 0;
        double timeout_ms = 0.0;
        std::vector<float> coarse_z;
    };

    double resolution_;
    double staticInflation_;
    double depthInflation_;
    int staticInflationCells_;
    int depthInflationCells_;
    bool sphereInflation_ = false;
    std::vector<Eigen::Vector3i> depthSphereOffsets_;
    std::shared_ptr<std::unordered_set<std::int64_t>> inflated_;
    std::shared_ptr<std::unordered_set<std::int64_t>> staticRaw_;
    std::pair<double, double> lastIntegrationTiming_{0.0, 0.0};
    double lastIntegrationPrepS_ = 0.0;
    std::string lastIntegrationSourceId_;
    std::unordered_map<std::string, DepthIntegrationStats> lastIntegrationStatsBySource_;
    std::uint64_t configGen_ = 0;

    DepthLayerParams params_;
    float logHit_ = 0.0f, logMiss_ = 0.0f, logMin_ = 0.0f, logMax_ = 0.0f, logOcc_ = 0.0f, logUnknown_ = 0.0f;
    Eigen::Vector3i denseLo_ = Eigen::Vector3i::Zero(), denseSize_ = Eigen::Vector3i::Zero();
    std::vector<float> logOdds_;
    std::vector<std::int32_t> inflationCount_;
    std::vector<std::uint16_t> hitVotes_, missVotes_;
    std::vector<std::uint64_t> lastSeenMs_;
    std::vector<std::uint64_t> lastRealSeenMs_;
    std::vector<std::uint8_t> sourceMask_;
    std::unordered_set<std::size_t> occupiedSet_;
    std::vector<std::size_t> touched_;
    int depthTtlHoldCount_ = 0;
    std::uint64_t lastDepthStampMs_ = 0;
    std::uint64_t holdStartMs_ = 0;
    std::unordered_map<std::string, DepthSourceModel> depthSourceModels_;
    std::unordered_map<std::string, SourceCameraObservation> sourceObservations_;
    std::unordered_map<std::string, double> sourceTimeoutMs_;

    WallGateConfig wallGateConfig_;
    std::shared_ptr<const EsdfStorage> esdfStorage_;
    WallGateStats wallGateStats_;
    WallGateStats lastWallGateStats_;
    std::unordered_set<std::int64_t> anchorCells_;
    std::vector<Eigen::Vector3d> midBandHits_;

    mutable std::shared_mutex mutex_;
};

}  // namespace sobits_intball2_gnc::mapping
