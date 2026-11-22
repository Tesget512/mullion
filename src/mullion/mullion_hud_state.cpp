#include "mullion_hud_state.hpp"
#include "Metal.hpp"
#include "log/log.hpp"
#include "util_env.hpp"
#include <algorithm>
#include <cstdlib>
#include <string>

namespace mullion {

bool
HUDState::hudEnabled() {
  static const bool enabled = env::getEnvVar("MTL_HUD_ENABLED") == "1";
  return enabled;
}

bool
HUDState::logEnabled() {
  static const bool enabled = env::getEnvVar("MULLION_HUD_LOG") == "1";
  return enabled;
}

bool
HUDState::extendedEnabled() {
  static const bool enabled = (hudEnabled() || logEnabled()) && env::getEnvVar("MULLION_HUD_EXTENDED") != "0";
  return enabled;
}

void
HUDState::initialize(const std::string &heading) {
  using namespace WMT;
  heading_ = heading;
  last_update_ = std::chrono::steady_clock::now();
  frames_since_update_ = 0;
  if (!hud_.handle)
    return;
  auto pool = MakeAutoreleasePool();
  auto str_mullion_version = MakeString("com.github.3shain.mullion-version", WMTUTF8StringEncoding);
  hud_.addLabel(str_mullion_version, String::string("com.apple.hud-graph.default", WMTUTF8StringEncoding));
  hud_.updateLabel(str_mullion_version, String::string(heading.c_str(), WMTUTF8StringEncoding));
  line_labels_.push_back(std::move(str_mullion_version));
}

bool
HUDState::shouldUpdate(double &avg_fps, double &avg_frame_ms) {
  if (!extendedEnabled())
    return false;
  frames_since_update_ += 1;
  static const int interval_ms = [] {
    auto v = env::getEnvVar("MULLION_HUD_INTERVAL_MS");
    if (v.empty())
      return 250;
    return std::clamp(std::atoi(v.c_str()), 50, 5000);
  }();
  auto now = std::chrono::steady_clock::now();
  if (last_update_ == std::chrono::steady_clock::time_point{}) {
    last_update_ = now;
    return false;
  }
  auto elapsed_ms = std::chrono::duration<double, std::milli>(now - last_update_).count();
  if (elapsed_ms < double(interval_ms))
    return false;
  double count = double(frames_since_update_);
  avg_fps = (elapsed_ms > 0.0) ? (count * 1000.0 / elapsed_ms) : 0.0;
  avg_frame_ms = (count > 0.0) ? (elapsed_ms / count) : 0.0;
  frames_since_update_ = 0;
  last_update_ = now;
  return true;
}

void
HUDState::begin() {
  if (!extendedEnabled())
    return;
  pending_lines_.clear();
  if (hud_.handle)
    pool_ = WMT::MakeAutoreleasePool();
  current_line_ = 1;
}

void
HUDState::printLine(const char *c_str) {
  if (!extendedEnabled())
    return;
  if (logEnabled() && c_str)
    pending_lines_.emplace_back(c_str);
  if (!hud_.handle)
    return;
  using namespace WMT;
  while (current_line_ >= line_labels_.size()) {
    String prev = line_labels_.back();
    line_labels_.push_back(MakeString(
        ("com.github.3shain.mullion-line" + std::to_string(line_labels_.size())).c_str(), WMTUTF8StringEncoding
    ));
    hud_.addLabel(line_labels_.back(), prev);
  }
  hud_.updateLabel(line_labels_[current_line_], String::string(c_str, WMTUTF8StringEncoding));
  current_line_++;
}

void
HUDState::end() {
  if (!extendedEnabled())
    return;
  if (logEnabled() && !pending_lines_.empty()) {
    std::string summary;
    for (size_t i = 0; i < pending_lines_.size(); i++) {
      if (i > 0)
        summary += " || ";
      summary += pending_lines_[i];
    }
    Logger::info("HUD[" + heading_ + "]: " + summary);
    pending_lines_.clear();
  }
  if (hud_.handle) {
    while (line_labels_.size() > current_line_) {
      hud_.remove(line_labels_.back());
      line_labels_.pop_back();
    }
    pool_ = nullptr;
  }
}

} // namespace mullion