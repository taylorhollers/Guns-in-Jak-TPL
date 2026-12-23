#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

namespace scatter_hud {

inline std::atomic<int> ammo{-1};
inline std::atomic<std::int64_t> last_update{0};

inline std::int64_t now_ms() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline std::uint64_t publish(std::int64_t value) {
  ammo.store(static_cast<std::int32_t>(value));
  last_update.store(now_ms());
  return 0;
}

}
