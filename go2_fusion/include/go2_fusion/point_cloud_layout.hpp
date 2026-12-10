#pragma once

#include <algorithm>
#include <cstdint>

#include "sensor_msgs/msg/point_cloud2.hpp"

namespace go2_fusion {

inline bool hasPackedXyz(const sensor_msgs::msg::PointCloud2& cloud) {
  // Both tf2 and the point iterators read consecutive native float records.
  if (cloud.width == 0 || cloud.height == 0 || cloud.is_bigendian ||
      cloud.point_step < sizeof(float) || cloud.point_step % alignof(float) != 0 ||
      static_cast<std::uint64_t>(cloud.width) * cloud.point_step != cloud.row_step ||
      static_cast<std::uint64_t>(cloud.row_step) * cloud.height != cloud.data.size()) {
    return false;
  }
  for (const char* name : {"x", "y", "z"}) {
    const auto field = std::find_if(cloud.fields.begin(), cloud.fields.end(),
        [name](const auto& f) { return f.name == name; });
    if (field == cloud.fields.end() ||
        field->datatype != sensor_msgs::msg::PointField::FLOAT32 || field->count != 1 ||
        field->offset % alignof(float) != 0 || field->offset > cloud.point_step - sizeof(float)) {
      return false;
    }
  }
  return true;
}

}  // namespace go2_fusion
