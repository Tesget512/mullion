#pragma once

#include "Metal.hpp"
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace mullion {

class HUDState {
public:
  static bool hudEnabled();
  static bool logEnabled();
  static bool extendedEnabled();

  void initialize(const std::string &heading);

  bool shouldUpdate(double &avg_fps, double &avg_frame_ms);

  void begin();

  void
  printLine(const std::string &str) {
    printLine(str.c_str());
  }

  void printLine(const char *c_str);

  void end();

  HUDState(WMT::DeveloperHUDProperties hud) : hud_(hud) {};

private:
  WMT::DeveloperHUDProperties hud_;
  std::string heading_;
  std::vector<WMT::Reference<WMT::String>> line_labels_;
  std::vector<std::string> pending_lines_;
  WMT::Reference<WMT::Object> pool_;
  std::chrono::steady_clock::time_point last_update_{};
  uint64_t frames_since_update_ = 0;
  unsigned current_line_ = 1;
};

} // namespace mullion