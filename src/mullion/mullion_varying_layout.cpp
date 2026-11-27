#include "mullion_varying_layout.hpp"

#include "DXBCParser/BlobContainer.h"
#include "DXBCParser/DXBCUtils.h"
#include "DXBCParser/d3d12tokenizedprogramformat.hpp"
#include "log/log.hpp"
#include <array>
#include <bit>
#include <strings.h>
#include <utility>

namespace mullion {

namespace {

void PopulateSignatureParams(const microsoft::CSignatureParser &parser, bool is_output, std::vector<VaryingSignatureParam> &out) {
  out.clear();
  const microsoft::D3D11_SIGNATURE_PARAMETER *params = nullptr;
  const uint32_t count = parser.GetParameters(&params);
  out.reserve(count);
  for (uint32_t i = 0; i < count; i++) {
    const auto &p = params[i];
    out.push_back(VaryingSignatureParam{
        p.SemanticName ? std::string(p.SemanticName) : std::string(),
        p.SemanticIndex,
        p.Register,
        uint32_t(p.SystemValue),
        uint32_t(p.ComponentType),
        p.Mask,
        is_output ? p.NeverWrites_Mask : p.AlwaysReads_Mask,
    });
  }
}

} // namespace

bool
ParseShaderOutputSignature(const void *bytecode, std::vector<VaryingSignatureParam> &out) {
  out.clear();
  if (!bytecode)
    return false;
  microsoft::CSignatureParser parser;
  if (FAILED(microsoft::DXBCGetOutputSignature(bytecode, &parser)))
    return false;
  PopulateSignatureParams(parser, true, out);
  return true;
}

bool
ParseShaderInputSignature(const void *bytecode, std::vector<VaryingSignatureParam> &out) {
  out.clear();
  if (!bytecode)
    return false;
  microsoft::CSignatureParser parser;
  if (FAILED(microsoft::DXBCGetInputSignature(bytecode, &parser)))
    return false;
  PopulateSignatureParams(parser, false, out);
  return true;
}

// User values in a traditional stage interface keep their D3D register and lanes. Metal's field names are not a
// substitute for validating that those lanes carry the declared semantic on D3D12, while D3D11 links by register.
HRESULT
BuildVertexPixelUserLayout(
    std::span<const VaryingSignatureParam> outputs,
    std::span<const VaryingSignatureParam> inputs,
    SM50_SHADER_VARYING_LAYOUT_DATA &layout,
    bool pack,
    uint32_t scalar_registers,
    uint32_t clip_distances,
    uint32_t clip_varyings,
    uint32_t cull_varyings,
    bool &may_exceed_budget,
    bool validate_semantics
) {
  using namespace microsoft;
  for (const auto &input : inputs) {
    if (input.system_value != D3D10_SB_NAME_UNDEFINED) {
      if (input.register_index < std::size(layout.masks)) {
        scalar_registers |= 1u << input.register_index;
        if (input.system_value == D3D10_SB_NAME_CLIP_DISTANCE ||
            input.system_value == D3D10_SB_NAME_CULL_DISTANCE)
          layout.masks[input.register_index] |= input.mask;
      }
      continue;
    }
    if (input.register_index == ~0u || input.register_index >= std::size(layout.masks))
      continue;

    bool compatible_for_pack = false;
    if (validate_semantics) {
      bool matched = false;
      for (const auto &output : outputs) {
        if (output.system_value == D3D10_SB_NAME_UNDEFINED && output.register_index == input.register_index &&
            output.semantic_index == input.semantic_index &&
            !strcasecmp(output.semantic_name.c_str(), input.semantic_name.c_str()) &&
            output.component_type == input.component_type && (output.mask & input.mask) == input.mask &&
            !(output.rw_mask & input.rw_mask & input.mask)) {
          matched = true;
          break;
        }
      }
      if (!matched) {
        ERR("CreatePipelineState: incompatible VS output for PS input ", input.semantic_name, "[",
            input.semantic_index, "] at register ", input.register_index, ", mask ", uint32_t(input.mask));
        return E_INVALIDARG;
      }
      compatible_for_pack = true;
    } else if (pack) {
      uint8_t matching_out_mask = 0;
      for (const auto &output : outputs) {
        if (output.system_value == D3D10_SB_NAME_UNDEFINED && output.register_index == input.register_index &&
            output.component_type == input.component_type && !(output.rw_mask & input.rw_mask & input.mask)) {
          matching_out_mask |= output.mask;
        }
      }
      compatible_for_pack = (matching_out_mask & input.mask) == input.mask;
    }

    // AlwaysReads is not a may-read mask. Keep declared lanes used by explicit evaluation too.
    layout.masks[input.register_index] |= input.mask;
    if (!pack)
      continue;
    if (!compatible_for_pack) {
      scalar_registers |= 1u << input.register_index;
      continue;
    }
    switch (input.component_type) {
    case D3D10_SB_REGISTER_COMPONENT_FLOAT32:
      layout.vectors[input.register_index][0] |= input.mask;
      break;
    case D3D10_SB_REGISTER_COMPONENT_SINT32:
    case D3D10_SB_REGISTER_COMPONENT_UINT32:
      layout.vectors[input.register_index][1] |= input.mask;
      break;
    default:
      scalar_registers |= 1u << input.register_index;
      break;
    }
  }

  uint32_t fields = 0, components = 0;
  bool counted_position = false, counted_rt_index = false, counted_vp_index = false;
  for (const auto &out : outputs) {
    if (out.system_value == D3D10_SB_NAME_UNDEFINED)
      continue;
    if (out.register_index < std::size(layout.masks)) {
      scalar_registers |= 1u << out.register_index;
      if (out.system_value == D3D12_SB_NAME_SHADINGRATE)
        layout.masks[out.register_index] = 0xf;
    }
    switch (out.system_value) {
    case D3D10_SB_NAME_POSITION:
      if (!std::exchange(counted_position, true)) {
        ++fields;
        components += 4;
      }
      break;
    case D3D10_SB_NAME_RENDER_TARGET_ARRAY_INDEX:
      if (!std::exchange(counted_rt_index, true)) {
        ++fields;
        ++components;
      }
      break;
    case D3D10_SB_NAME_VIEWPORT_ARRAY_INDEX:
      if (!std::exchange(counted_vp_index, true)) {
        ++fields;
        ++components;
      }
      break;
    default:
      break;
    }
  }
  if (clip_varyings) {
    fields += clip_varyings;
    components += clip_varyings;
  } else if (clip_distances) {
    ++fields;
    components += clip_distances;
  }
  if (cull_varyings) {
    fields += cull_varyings;
    components += cull_varyings;
  }
  // D3D11.3 16.4: the pixel shader interpolates a register one way. Never pack system values or special access modes.
  for (uint32_t reg = 0; reg < std::size(layout.vectors); reg++) {
    const uint32_t reg_components = std::popcount(layout.masks[reg]);
    components += reg_components;
    fields += reg_components;
    for (auto &group : layout.vectors[reg]) {
      const uint32_t width = std::popcount(group);
      if ((scalar_registers >> reg & 1) || width < 2)
        group = 0;
      else
        fields -= width - 1;
    }
  }
  // Estimate selects synchronous Metal linking on non-Apple7 GPUs; Metal decides final validity.
  may_exceed_budget = pack && (fields > 32 || components > 124);
  return S_OK;
}

HRESULT
BuildVertexPixelUserLayoutFromDXBC(
    const void *vs_bytecode,
    const void *ps_bytecode,
    SM50_SHADER_VARYING_LAYOUT_DATA &layout,
    bool pack,
    uint32_t scalar_registers,
    uint32_t clip_distances,
    uint32_t clip_varyings,
    uint32_t cull_varyings,
    bool &may_exceed_budget,
    bool validate_semantics
) {
  std::vector<VaryingSignatureParam> outputs, inputs;
  if (!ParseShaderOutputSignature(vs_bytecode, outputs) ||
      !ParseShaderInputSignature(ps_bytecode, inputs)) {
    ERR("CreatePipelineState: could not read VS output or PS input signature");
    return E_INVALIDARG;
  }
  return BuildVertexPixelUserLayout(
      outputs, inputs, layout, pack, scalar_registers, clip_distances, clip_varyings, cull_varyings,
      may_exceed_budget, validate_semantics
  );
}

} // namespace mullion
