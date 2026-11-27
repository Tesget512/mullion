#pragma once

#include "airconv_public.h"
#include <windows.h>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace mullion {

struct VaryingSignatureParam {
  std::string semantic_name;
  uint32_t semantic_index = 0;
  uint32_t register_index = 0;
  uint32_t system_value = 0;
  uint32_t component_type = 0;
  uint8_t mask = 0;
  uint8_t rw_mask = 0;
};

bool ParseShaderOutputSignature(const void *bytecode, std::vector<VaryingSignatureParam> &out);
bool ParseShaderInputSignature(const void *bytecode, std::vector<VaryingSignatureParam> &out);

HRESULT BuildVertexPixelUserLayout(
    std::span<const VaryingSignatureParam> outputs,
    std::span<const VaryingSignatureParam> inputs,
    SM50_SHADER_VARYING_LAYOUT_DATA &layout,
    bool pack,
    uint32_t scalar_registers,
    uint32_t clip_distances,
    uint32_t clip_varyings,
    uint32_t cull_varyings,
    bool &may_exceed_budget,
    bool validate_semantics = true
);

HRESULT BuildVertexPixelUserLayoutFromDXBC(
    const void *vs_bytecode,
    const void *ps_bytecode,
    SM50_SHADER_VARYING_LAYOUT_DATA &layout,
    bool pack,
    uint32_t scalar_registers,
    uint32_t clip_distances,
    uint32_t clip_varyings,
    uint32_t cull_varyings,
    bool &may_exceed_budget,
    bool validate_semantics = true
);

} // namespace mullion
