#pragma once

#include <string>
#include <vector>

namespace sobits_intball2_gnc::mapping
{

// Centers of the occupied voxels, coarse (pruned) leaves expanded to the finest resolution.
std::vector<double> octomapOccupiedPoints(const std::string &path, double &resolution);

}  // namespace sobits_intball2_gnc::mapping
