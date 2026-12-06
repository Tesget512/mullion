#pragma once

#include "Metal.hpp"
#include "log/log.hpp"
#include "util_env.hpp"

#include <string>

namespace mullion {

// Centralized runtime driver/hardware quirk table for x86_64 Metal 3 GPUs
// (Apple AMD RDNA1/2, community RDNA3/4, NullMoth NVIDIA AIR->SPIR-V->NVK, Intel Xe).
// Keep device/driver workarounds here instead of scattering vendor or !Apple7 checks
// through D3D12 translation code. Override via D3DM_X86_QUIRKS (comma/semicolon-separated,
// e.g. "none", "+srgb_msaa_resolve_not_linear", "-srgb_msaa_resolve_not_linear").
struct GpuQuirks {
  // AMDRadeonX6000MTLDriver averages sRGB multisample resolve attachments in encoded sRGB
  // space (0x80) rather than D3D12 linear space (0xbc). Force shader resolve for sRGB formats.
  bool srgb_msaa_resolve_not_linear = false;

  // AMDRadeonX6000MTLDriver leaves MSAA CMASK fast-clear (MTLLoadActionClear) unexpanded on
  // untouched tiles (empty clear / discard / sample_mask == 0) when subsequently read via
  // bindless argument buffers (gpuResourceID + useResource:), returning stale pre-clear VRAM
  // data. Clear MSAA RTVs via a full-view draw pass so CB writes every sample tile directly.
  bool msaa_fast_clear_bindless_hazard = false;
};

inline GpuQuirks
DetectGpuQuirks(WMT::Device device) {
  GpuQuirks quirks{};
  const bool is_apple_gpu = device.supportsFamily(WMTGPUFamilyApple7);
  const std::string name = device.name() ? device.name().getUTF8String() : std::string();

  // Only enable verified AMDRadeonX6000MTLDriver quirks on non-Apple AMD Radeon devices;
  // never enable on Apple Silicon, NVIDIA/NullMoth, or Intel GPUs.
  if (!is_apple_gpu && name.find("AMD Radeon") != std::string::npos) {
    quirks.srgb_msaa_resolve_not_linear = true;
    quirks.msaa_fast_clear_bindless_hazard = true;
  }

  const std::string override_str = env::getEnvVar("D3DM_X86_QUIRKS");
  if (!override_str.empty()) {
    size_t pos = 0;
    while (pos < override_str.size()) {
      size_t end = override_str.find_first_of(",; \t", pos);
      if (end == std::string::npos)
        end = override_str.size();
      std::string tok = override_str.substr(pos, end - pos);
      pos = end + 1;
      if (tok.empty())
        continue;

      if (tok == "none" || tok == "0") {
        quirks = GpuQuirks{};
        continue;
      }

      bool enable = true;
      if (tok[0] == '+') {
        tok.erase(0, 1);
      } else if (tok[0] == '-') {
        enable = false;
        tok.erase(0, 1);
      } else if (tok.rfind("no_", 0) == 0) {
        enable = false;
        tok.erase(0, 3);
      }

      if (tok == "srgb_msaa_resolve_not_linear") {
        quirks.srgb_msaa_resolve_not_linear = enable;
      } else if (tok == "msaa_fast_clear_bindless_hazard") {
        quirks.msaa_fast_clear_bindless_hazard = enable;
      } else {
        WARN("D3DM_X86_QUIRKS: unknown quirk token '", tok, "'");
      }
    }
  }

  if (quirks.srgb_msaa_resolve_not_linear || quirks.msaa_fast_clear_bindless_hazard || !override_str.empty()) {
    Logger::info(str::format(
        "GpuQuirks (", name, "): srgb_msaa_resolve_not_linear=",
        quirks.srgb_msaa_resolve_not_linear ? 1 : 0,
        " msaa_fast_clear_bindless_hazard=",
        quirks.msaa_fast_clear_bindless_hazard ? 1 : 0,
        override_str.empty() ? "" : " (override=" + override_str + ")"
    ));
  }

  return quirks;
}

} // namespace mullion
