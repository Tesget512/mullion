#include "Metal.hpp"
#include "d3d11_private.h"
#include "d3d11_pipeline.hpp"
#include "d3d11_device.hpp"
#include "d3d11_shader.hpp"
#include "mullion_varying_layout.hpp"
#include "log/log.hpp"
#include <algorithm>
#include <atomic>

namespace mullion {

class MTLCompiledGraphicsPipelineImpl
    : public MTLCompiledGraphicsPipeline {
public:
  MTLCompiledGraphicsPipelineImpl(MTLD3D11Device *pDevice,
                              MTL_GRAPHICS_PIPELINE_DESC *pDesc)
      : num_rtvs(pDesc->NumColorAttachments),
        depth_stencil_format(pDesc->DepthStencilFormat),
        topology_class(pDesc->TopologyClass), device_(pDevice),
        pBlendState(pDesc->BlendState),
        RasterizationEnabled(pDesc->RasterizationEnabled),
        SampleCount(pDesc->SampleCount) {
    uint32_t unorm_output_reg_mask = 0;
    for (unsigned i = 0; i < num_rtvs; i++) {
      rtv_formats[i] = pDesc->ColorAttachmentFormats[i];
      unorm_output_reg_mask |= (uint32_t(IsUnorm8RenderTargetFormat(pDesc->ColorAttachmentFormats[i])) << i);
    }

    ShaderVaryingLayout vs_layout{};
    ShaderVaryingLayout ps_layout{};
    const auto vs_out_sig = pDesc->VertexShader->output_signature();
    const auto ps_in_sig = pDesc->PixelShader ? pDesc->PixelShader->input_signature()
                                              : std::span<const VaryingSignatureParam>{};
    const bool pack_varyings = pDesc->PixelShader && pDesc->GSPassthrough == ~0u &&
                               !vs_out_sig.empty() && !ps_in_sig.empty() &&
                               !pDevice->GetMTLDevice().supportsFamily(WMTGPUFamilyApple7);
    if (pack_varyings) {
      const uint32_t samples = std::max<uint32_t>(pDesc->SampleCount, 1u);
      const uint32_t all_samples = samples >= 32 ? ~0u : (1u << samples) - 1u;
      const auto &vs_refl = pDesc->VertexShader->reflection();
      const auto &ps_refl = pDesc->PixelShader->reflection();
      const uint32_t scalar_registers =
          ps_refl.PixelShader.ScalarVaryingInputs |
          ((pDesc->SampleMask & all_samples) != all_samples ? ps_refl.PixelShader.CentroidVaryingInputs : 0u);
      SM50_SHADER_VARYING_LAYOUT_DATA layout{};
      layout.type = SM50_SHADER_VARYING_LAYOUT;
      bool may_exceed_budget = false;
      if (SUCCEEDED(BuildVertexPixelUserLayout(
              vs_out_sig, ps_in_sig, layout, true, scalar_registers, vs_refl.ClipDistances, pDesc->ClipDistances, 0,
              may_exceed_budget, false))) {
        vs_layout.enabled = true;
        std::copy(std::begin(layout.masks), std::end(layout.masks), vs_layout.masks.begin());
        for (size_t reg = 0; reg < vs_layout.vectors.size(); reg++) {
          vs_layout.vectors[reg][0] = layout.vectors[reg][0];
          vs_layout.vectors[reg][1] = layout.vectors[reg][1];
        }
        const bool packed = std::any_of(std::begin(layout.vectors), std::end(layout.vectors),
                                        [](const auto &groups) { return groups[0] || groups[1]; });
        if (packed)
          ps_layout = vs_layout;
      }
    }

    VertexShader = pDesc->VertexShader->get_shader(ShaderVariantVertex{
        pDesc->InputLayout, pDesc->GSPassthrough, !pDesc->RasterizationEnabled, pDesc->ClipDistances != 0,
        vs_layout});

    if (pDesc->PixelShader) {
      PixelShader = pDesc->PixelShader->get_pixel_shader(
          ShaderVariantPixel{
              .sample_mask = pDesc->SampleMask,
              .dual_source_blending = pDesc->BlendState->IsDualSourceBlending(),
              .disable_depth_output = depth_stencil_format == WMTPixelFormatInvalid,
              .unorm_output_reg_mask = unorm_output_reg_mask,
              .pipeline_statistics = pDesc->PipelineStatistics,
              .alpha_to_coverage = pDesc->BlendState->IsAlphaToCoverage(),
              .centered_samples = pDesc->CenteredSamples,
              .single_raster_sample = pDesc->SingleRasterSample,
              .paired_samples = pDesc->PairedSamples,
              .clip_distances = pDesc->ClipDistances,
              .unorm24_depth = pDesc->DepthUnorm24,
              .varying_layout = ps_layout
          },
          {rtv_formats, num_rtvs}, pDesc->BlendState, pDesc->PixelMinMaxFiltering
      );
      ps_valid_render_targets = pDesc->PixelShader->reflection().PSValidRenderTargets;
    } else {
      PixelShader = nullptr;
      ps_valid_render_targets = 0;
    }
  }

  void GetPipeline(MTL_COMPILED_GRAPHICS_PIPELINE *pPipeline, bool statistics) final {
    if (statistics && description->PixelShader && !description->PipelineStatistics) {
      auto desc = *description;
      desc.PipelineStatistics = true;
      MTLCompiledGraphicsPipeline *pipeline;
      device_->CreateGraphicsPipeline(&desc, &pipeline);
      return pipeline->GetPipeline(pPipeline);
    }
    ready_.wait(false, std::memory_order_acquire);
    *pPipeline = {state_};
  }

  ThreadpoolWork *RunThreadpoolWork() {

    TRACE("Start compiling 1 PSO");

    WMT::Reference<WMT::Error> err;
    MTL_COMPILED_SHADER vs, ps;
    if (!VertexShader->GetShader(&vs)) {
      return VertexShader;
    }
    if (PixelShader && !PixelShader->GetShader(&ps)) {
      return PixelShader;
    }

    WMTRenderPipelineInfo info;
    WMT::InitializeRenderPipelineInfo(info);

    info.vertex_function = vs.Function;

    if (PixelShader) {
      info.fragment_function = ps.Function;
    }
    info.rasterization_enabled = RasterizationEnabled;

    for (unsigned i = 0; i < num_rtvs; i++) {
      if (rtv_formats[i] == WMTPixelFormatInvalid)
        continue;
      info.colors[i].pixel_format = rtv_formats[i];
    }

    if (depth_stencil_format != WMTPixelFormatInvalid) {
      info.depth_pixel_format = depth_stencil_format;
    }
    if (DepthStencilPlanarFlags(depth_stencil_format) & 2) {
      info.stencil_pixel_format = depth_stencil_format;
    }

    if (pBlendState) {
      pBlendState->SetupMetalPipelineDescriptor((WMTRenderPipelineBlendInfo *)&info, num_rtvs, ps_valid_render_targets);
    }
    // explicit shader coverage disables A2C (D3D11.3 17.18)
    if (description->PixelShader && description->PixelShader->reflection().PixelShader.HasCoverageOutput)
      info.alpha_to_coverage_enabled = false;

    info.input_primitive_topology = topology_class;
    info.raster_sample_count = SampleCount;
    info.immutable_vertex_buffers = (1 << 16) | (1 << 29) | (1 << 30);
    info.immutable_fragment_buffers = (1 << 29) | (1 << 30);

    state_ = device_->GetMTLDevice().newRenderPipelineState(info, err);

    if (state_ == nullptr) {
      ERR("Failed to create PSO: ", err.description().getUTF8String());
      return this;
    }

    TRACE("Compiled 1 PSO");

    return this;
  }

  bool GetIsDone() { return ready_; }

  void SetIsDone(bool state) {
    ready_.store(state);
    ready_.notify_all();
  }

private:
  UINT num_rtvs;
  UINT ps_valid_render_targets;
  WMTPixelFormat rtv_formats[8];
  WMTPixelFormat depth_stencil_format;
  WMTPrimitiveTopologyClass topology_class;
  MTLD3D11Device *device_;
  std::atomic_bool ready_;
  CompiledShader *VertexShader;
  CompiledShader *PixelShader;
  IMTLD3D11BlendState *pBlendState;
  WMT::Reference<WMT::RenderPipelineState> state_;
  bool RasterizationEnabled;
  UINT SampleCount;
};

std::unique_ptr<MTLCompiledGraphicsPipeline>
CreateGraphicsPipeline(MTLD3D11Device *pDevice,
                       MTL_GRAPHICS_PIPELINE_DESC *pDesc) {
  return std::make_unique<MTLCompiledGraphicsPipelineImpl>(pDevice, pDesc);
}

class MTLCompiledComputePipelineImpl
    : public MTLCompiledComputePipeline {
public:
  MTLCompiledComputePipelineImpl(MTLD3D11Device *pDevice, ManagedShader shader)
      : device_(pDevice) {
    ComputeShader = shader->get_shader(ShaderVariantDefault{});
    uint32_t total_tgsize = shader->reflection().ThreadgroupSize[0] *
                            shader->reflection().ThreadgroupSize[1] *
                            shader->reflection().ThreadgroupSize[2];
    // FIXME: might be different on AMD GPU, if it's ever supported
    tgsize_is_multiple_of_sgwidth = (total_tgsize % 32) == 0;
  }

  void GetPipeline(MTL_COMPILED_COMPUTE_PIPELINE *pPipeline) final {
    ready_.wait(false, std::memory_order_acquire);
    *pPipeline = {state_};
  }

  ThreadpoolWork *RunThreadpoolWork() {

    TRACE("Start compiling 1 PSO");

    WMT::Reference<WMT::Error> err;
    MTL_COMPILED_SHADER cs;
    if (!ComputeShader->GetShader(&cs)) {
      return ComputeShader;
    }

    WMTComputePipelineInfo info;
    WMT::InitializeComputePipelineInfo(info);

    info.compute_function = cs.Function;
    info.tgsize_is_multiple_of_sgwidth = tgsize_is_multiple_of_sgwidth;
    info.immutable_buffers = (1 << 29) | (1 << 30);

    state_ = device_->GetMTLDevice().newComputePipelineState(info, err);

    if (!state_) {
      ERR("Failed to create compute PSO: ", err.description().getUTF8String());
      return this;
    }

    TRACE("Compiled 1 PSO");

    return this;
  }

  bool GetIsDone() { return ready_; }

  void SetIsDone(bool state) {
    ready_.store(state);
    ready_.notify_all();
  }

private:
  MTLD3D11Device *device_;
  std::atomic_bool ready_;
  CompiledShader *ComputeShader;
  WMT::Reference<WMT::ComputePipelineState> state_;
  bool tgsize_is_multiple_of_sgwidth;
};

std::unique_ptr<MTLCompiledComputePipeline>
CreateComputePipeline(MTLD3D11Device *pDevice, ManagedShader ComputeShader) {
  return std::make_unique<MTLCompiledComputePipelineImpl>(pDevice, ComputeShader);
}

} // namespace mullion
