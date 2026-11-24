// contract: placed writable resources on non-UMA / fallback-residency GPUs must remain valid and decompressed
// across separate command lists and encoders: render targets on LoadActionLoad read-modify-write chains, depth
// stencil targets across passes, placed UAV textures, and placed UAV buffers accessed through descriptor tables,
// while read-only placed textures remain heap-resident via useHeaps: and transient placed resources teardown cleanly.
#include "d3d12_test.hpp"
#include <cstdint>

static constexpr UINT kRtSide = 1024;
static constexpr UINT kUavSide = 128;

static const char hlsl[] = R"hlsl(
cbuffer Args : register(b0) { float depth; float scale; float2 pad; };
Texture2D<float4> src_rt : register(t0);

Texture2D<uint> ro_u32 : register(t0);
RWTexture2D<uint> uav_tex : register(u0);
RWStructuredBuffer<uint> uav_buf : register(u1);

Texture2D<uint> check_tex : register(t0);
StructuredBuffer<uint> check_buf : register(t1);
RWStructuredBuffer<uint> result_buf : register(u0);

float4 vs(uint id : SV_VertexID) : SV_Position {
  float2 uv = float2((id << 1) & 2, id & 2);
  return float4(uv * float2(2, -2) + float2(-1, 1), depth, 1);
}

float4 ps_pattern(float4 pos : SV_Position) : SV_Target {
  uint ix = uint(pos.x);
  uint iy = uint(pos.y);
  return float4(((ix & 15u) + 1u) / 255.0,
                ((iy & 15u) + 1u) / 255.0,
                (((ix ^ iy) & 15u) + 1u) / 255.0,
                1.0);
}

float4 ps_sample(float4 pos : SV_Position) : SV_Target {
  float4 v = src_rt.Load(int3(int2(pos.xy), 0));
  return float4(v.rgb * scale, 1.0);
}

float4 ps_constant(float4 pos : SV_Position) : SV_Target {
  return float4(200.0 / 255.0, 200.0 / 255.0, 200.0 / 255.0, 1.0);
}

[numthreads(8, 8, 1)]
void cs_uav_write(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= 128u || tid.y >= 128u)
    return;
  uint idx = tid.y * 128u + tid.x;
  uint v = ro_u32.Load(int3(tid.xy, 0));
  uav_tex[tid.xy] = v ^ 0xA5A50001u;
  uav_buf[idx] = v ^ 0x5A5A0002u;
}

[numthreads(8, 8, 1)]
void cs_uav_readback(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= 128u || tid.y >= 128u)
    return;
  uint idx = tid.y * 128u + tid.x;
  result_buf[idx] = check_tex.Load(int3(tid.xy, 0));
  result_buf[128u * 128u + idx] = check_buf[idx];
}
)hlsl";

static UINT64
align_up(UINT64 v, UINT64 a) {
  return (v + a - 1) & ~(a - 1);
}

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler)) {
    printf("skipped: dxcompiler.dll not found\n");
    return 77;
  }

  auto vs = compiler.compile(hlsl, "vs", "vs");
  auto ps_pattern = compiler.compile(hlsl, "ps_pattern", "ps");
  auto ps_sample = compiler.compile(hlsl, "ps_sample", "ps");
  auto ps_constant = compiler.compile(hlsl, "ps_constant", "ps");
  auto cs_uav_write = compiler.compile(hlsl, "cs_uav_write", "cs");
  auto cs_uav_readback = compiler.compile(hlsl, "cs_uav_readback", "cs");
  if (!expect(!vs.empty() && !ps_pattern.empty() && !ps_sample.empty() && !ps_constant.empty() &&
              !cs_uav_write.empty() && !cs_uav_readback.empty(), "HLSL compiled"))
    return verdict();

  ComPtr<ID3D12Device> device;
  CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  ComPtr<ID3D12CommandQueue> queue;
  const D3D12_COMMAND_QUEUE_DESC qdesc{D3D12_COMMAND_LIST_TYPE_DIRECT};
  CHECK(device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&queue)));
  ComPtr<ID3D12CommandAllocator> alloc;
  CHECK(device->CreateCommandAllocator(qdesc.Type, IID_PPV_ARGS(&alloc)));
  ComPtr<ID3D12GraphicsCommandList> list;
  CHECK(device->CreateCommandList(0, qdesc.Type, alloc.Get(), nullptr, IID_PPV_ARGS(&list)));
  CHECK(list->Close());

  // --- Root signatures ---
  D3D12_DESCRIPTOR_RANGE gfx_srv_range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0};
  D3D12_ROOT_PARAMETER gfx_params[2] = {{D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS},
                                        {D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE}};
  gfx_params[0].Constants = {0, 0, 4};
  gfx_params[1].DescriptorTable = {1, &gfx_srv_range};
  auto gfx_rs = root_signature(device.Get(), {2, gfx_params});
  CHECK(gfx_rs ? S_OK : E_FAIL);

  D3D12_DESCRIPTOR_RANGE cs1_ranges[2] = {{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0},
                                          {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0}};
  D3D12_ROOT_PARAMETER cs1_params[2] = {{D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE},
                                        {D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE}};
  cs1_params[0].DescriptorTable = {1, &cs1_ranges[0]};
  cs1_params[1].DescriptorTable = {1, &cs1_ranges[1]};
  auto cs1_rs = root_signature(device.Get(), {2, cs1_params});
  CHECK(cs1_rs ? S_OK : E_FAIL);

  D3D12_DESCRIPTOR_RANGE cs2_srv_range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0};
  D3D12_ROOT_PARAMETER cs2_params[2] = {{D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE},
                                        {D3D12_ROOT_PARAMETER_TYPE_UAV}};
  cs2_params[0].DescriptorTable = {1, &cs2_srv_range};
  cs2_params[1].Descriptor = {0, 0};
  auto cs2_rs = root_signature(device.Get(), {2, cs2_params});
  CHECK(cs2_rs ? S_OK : E_FAIL);

  // --- Graphics PSOs ---
  auto make_gpso = [&](const std::string &ps, bool depth_test, bool additive, ComPtr<ID3D12PipelineState> &out) {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{gfx_rs.Get(), bytecode(vs), bytecode(ps)};
    d.SampleMask = ~0u;
    d.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    d.SampleDesc = {1, 0};
    auto &rt0 = d.BlendState.RenderTarget[0];
    rt0.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    if (additive) {
      rt0.BlendEnable = TRUE;
      rt0.SrcBlend = D3D12_BLEND_ONE;
      rt0.DestBlend = D3D12_BLEND_ONE;
      rt0.BlendOp = D3D12_BLEND_OP_ADD;
      rt0.SrcBlendAlpha = D3D12_BLEND_ONE;
      rt0.DestBlendAlpha = D3D12_BLEND_ZERO;
      rt0.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    if (depth_test) {
      d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
      d.DepthStencilState.DepthEnable = TRUE;
      d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
      d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
    }
    return device->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&out));
  };

  ComPtr<ID3D12PipelineState> pso_pattern, pso_depth_sample, pso_depth_const, pso_add_sample;
  CHECK(make_gpso(ps_pattern, false, false, pso_pattern));
  CHECK(make_gpso(ps_sample, true, false, pso_depth_sample));
  CHECK(make_gpso(ps_constant, true, false, pso_depth_const));
  CHECK(make_gpso(ps_sample, false, true, pso_add_sample));

  ComPtr<ID3D12PipelineState> pso_cs_write, pso_cs_readback;
  D3D12_COMPUTE_PIPELINE_STATE_DESC cdesc1{cs1_rs.Get(), bytecode(cs_uav_write)};
  D3D12_COMPUTE_PIPELINE_STATE_DESC cdesc2{cs2_rs.Get(), bytecode(cs_uav_readback)};
  CHECK(device->CreateComputePipelineState(&cdesc1, IID_PPV_ARGS(&pso_cs_write)));
  CHECK(device->CreateComputePipelineState(&cdesc2, IID_PPV_ARGS(&pso_cs_readback)));

  // =========================================================================
  // Subtest A: Placed RT Cross-Encoder LoadActionLoad + Placed DS + SRV Table
  // =========================================================================
  step("Subtest A: Placed RT LoadActionLoad RMW + Placed DS across encoders");
  D3D12_RESOURCE_DESC rt_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, kRtSide, kRtSide, 1, 1,
                              DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                              D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  D3D12_RESOURCE_DESC ds_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, kRtSide, kRtSide, 1, 1,
                              DXGI_FORMAT_D32_FLOAT, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                              D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL};
  auto rt_info = device->GetResourceAllocationInfo(0, 1, &rt_desc);
  auto ds_info = device->GetResourceAllocationInfo(0, 1, &ds_desc);
  UINT64 off_rt0 = 0;
  UINT64 off_rt1 = align_up(off_rt0 + rt_info.SizeInBytes, rt_info.Alignment);
  UINT64 off_ds = align_up(off_rt1 + rt_info.SizeInBytes, ds_info.Alignment);
  UINT64 rt_heap_size = align_up(off_ds + ds_info.SizeInBytes, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);

  D3D12_HEAP_DESC rt_heap_desc{rt_heap_size, {D3D12_HEAP_TYPE_DEFAULT}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES};
  ComPtr<ID3D12Heap> rt_heap;
  CHECK(device->CreateHeap(&rt_heap_desc, IID_PPV_ARGS(&rt_heap)));

  ComPtr<ID3D12Resource> rt0, rt1, ds;
  CHECK(device->CreatePlacedResource(rt_heap.Get(), off_rt0, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr,
                                     IID_PPV_ARGS(&rt0)));
  CHECK(device->CreatePlacedResource(rt_heap.Get(), off_rt1, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr,
                                     IID_PPV_ARGS(&rt1)));
  CHECK(device->CreatePlacedResource(rt_heap.Get(), off_ds, &ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, nullptr,
                                     IID_PPV_ARGS(&ds)));

  ComPtr<ID3D12DescriptorHeap> rtv_heap, dsv_heap, cbv_srv_uav_heap;
  D3D12_DESCRIPTOR_HEAP_DESC rtv_hdesc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2};
  D3D12_DESCRIPTOR_HEAP_DESC dsv_hdesc{D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1};
  D3D12_DESCRIPTOR_HEAP_DESC srv_hdesc{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 8,
                                       D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  CHECK(device->CreateDescriptorHeap(&rtv_hdesc, IID_PPV_ARGS(&rtv_heap)));
  CHECK(device->CreateDescriptorHeap(&dsv_hdesc, IID_PPV_ARGS(&dsv_heap)));
  CHECK(device->CreateDescriptorHeap(&srv_hdesc, IID_PPV_ARGS(&cbv_srv_uav_heap)));

  const UINT rtv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  const UINT srv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  D3D12_CPU_DESCRIPTOR_HANDLE rtv0 = rtv_heap->GetCPUDescriptorHandleForHeapStart();
  D3D12_CPU_DESCRIPTOR_HANDLE rtv1{rtv0.ptr + rtv_inc};
  D3D12_CPU_DESCRIPTOR_HANDLE dsv = dsv_heap->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(rt0.Get(), nullptr, rtv0);
  device->CreateRenderTargetView(rt1.Get(), nullptr, rtv1);
  device->CreateDepthStencilView(ds.Get(), nullptr, dsv);

  auto cpu_slot = [&](UINT i) {
    auto h = cbv_srv_uav_heap->GetCPUDescriptorHandleForHeapStart();
    h.ptr += i * srv_inc;
    return h;
  };
  auto gpu_slot = [&](UINT i) {
    auto h = cbv_srv_uav_heap->GetGPUDescriptorHandleForHeapStart();
    h.ptr += i * srv_inc;
    return h;
  };
  device->CreateShaderResourceView(rt0.Get(), nullptr, cpu_slot(0));

  D3D12_VIEWPORT vp{0, 0, float(kRtSide), float(kRtSide), 0, 1};
  D3D12_RECT sc{0, 0, LONG(kRtSide), LONG(kRtSide)};
  ID3D12DescriptorHeap *descs[] = {cbv_srv_uav_heap.Get()};

  // Pass 1: Draw spatial pattern into Placed RT0
  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), pso_pattern.Get()));
  const float zero[4] = {0, 0, 0, 1};
  list->ClearRenderTargetView(rtv0, zero, 0, nullptr);
  list->OMSetRenderTargets(1, &rtv0, FALSE, nullptr);
  list->RSSetViewports(1, &vp);
  list->RSSetScissorRects(1, &sc);
  list->SetGraphicsRootSignature(gfx_rs.Get());
  list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  float args[4] = {0.0f, 1.0f, 0.0f, 0.0f};
  list->SetGraphicsRoot32BitConstants(0, 4, args, 0);
  list->DrawInstanced(3, 1, 0, 0);
  transition(list.Get(), rt0.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  // Pass 2: Clear RT1 + DS (0.5), write RT1 at z=0.25 reading RT0 via SRV table
  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), pso_depth_sample.Get()));
  list->ClearRenderTargetView(rtv1, zero, 0, nullptr);
  list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0.5f, 0, 0, nullptr);
  list->OMSetRenderTargets(1, &rtv1, FALSE, &dsv);
  list->RSSetViewports(1, &vp);
  list->RSSetScissorRects(1, &sc);
  list->SetDescriptorHeaps(1, descs);
  list->SetGraphicsRootSignature(gfx_rs.Get());
  list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  args[0] = 0.25f;
  args[1] = 1.0f;
  list->SetGraphicsRoot32BitConstants(0, 4, args, 0);
  list->SetGraphicsRootDescriptorTable(1, gpu_slot(0));
  list->DrawInstanced(3, 1, 0, 0);
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  // Pass 2b: Separate submission with placed DS at z=0.75 (must FAIL depth test and NOT overwrite RT1!)
  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), pso_depth_const.Get()));
  list->OMSetRenderTargets(1, &rtv1, FALSE, &dsv);
  list->RSSetViewports(1, &vp);
  list->RSSetScissorRects(1, &sc);
  list->SetGraphicsRootSignature(gfx_rs.Get());
  list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  args[0] = 0.75f;
  list->SetGraphicsRoot32BitConstants(0, 4, args, 0);
  list->DrawInstanced(3, 1, 0, 0);
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  // Pass 3 & Pass 4: Separate submissions using LoadActionLoad (no Clear) + additive blend reading Placed RT0
  for (int round = 0; round < 2; round++) {
    CHECK(alloc->Reset());
    CHECK(list->Reset(alloc.Get(), pso_add_sample.Get()));
    list->OMSetRenderTargets(1, &rtv1, FALSE, nullptr);
    list->RSSetViewports(1, &vp);
    list->RSSetScissorRects(1, &sc);
    list->SetDescriptorHeaps(1, descs);
    list->SetGraphicsRootSignature(gfx_rs.Get());
    list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    args[0] = 0.0f;
    args[1] = 1.0f;
    list->SetGraphicsRoot32BitConstants(0, 4, args, 0);
    list->SetGraphicsRootDescriptorTable(1, gpu_slot(0));
    list->DrawInstanced(3, 1, 0, 0);
    CHECK(submit(device.Get(), queue.Get(), list.Get()));
  }

  D3D12_PLACED_SUBRESOURCE_FOOTPRINT rt_fp;
  UINT64 rt_bytes;
  device->GetCopyableFootprints(&rt_desc, 0, 1, 0, &rt_fp, nullptr, nullptr, &rt_bytes);
  auto rt_readback = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, rt_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
  CHECK(forget(rt_readback.Get()));
  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), nullptr));
  transition(list.Get(), rt1.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
  D3D12_TEXTURE_COPY_LOCATION rt_src{rt1.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  D3D12_TEXTURE_COPY_LOCATION rt_dst{rt_readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  rt_dst.PlacedFootprint = rt_fp;
  list->CopyTextureRegion(&rt_dst, 0, 0, 0, &rt_src, nullptr);
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  const BYTE *rb_bytes;
  CHECK(rt_readback->Map(0, nullptr, (void **)&rb_bytes));
  UINT rt_mismatches = 0;
  for (UINT y = 0; y < kRtSide; y++) {
    const BYTE *row = rb_bytes + y * rt_fp.Footprint.RowPitch;
    for (UINT x = 0; x < kRtSide; x++) {
      UINT exp_r = 3u * ((x & 15u) + 1u);
      UINT exp_g = 3u * ((y & 15u) + 1u);
      UINT exp_b = 3u * (((x ^ y) & 15u) + 1u);
      UINT got_r = row[x * 4 + 0];
      UINT got_g = row[x * 4 + 1];
      UINT got_b = row[x * 4 + 2];
      UINT got_a = row[x * 4 + 3];
      if (got_r != exp_r || got_g != exp_g || got_b != exp_b || got_a != 255u) {
        if (rt_mismatches < 8)
          printf("RT mismatch at (%u,%u): got=(%u,%u,%u,%u) exp=(%u,%u,%u,255)\n", x, y, got_r, got_g, got_b, got_a,
                 exp_r, exp_g, exp_b);
        rt_mismatches++;
      }
    }
  }
  rt_readback->Unmap(0, nullptr);
  expect(rt_mismatches == 0, "Subtest A: %u / %u pixel mismatches on Placed RT RMW chain", rt_mismatches,
         kRtSide * kRtSide);

  // =========================================================================
  // Subtest B: Placed Read-Only Texture + Placed UAV Texture + Placed UAV Buffer
  // =========================================================================
  step("Subtest B: Placed RO Texture + Placed UAV Texture + Placed UAV Buffer");
  D3D12_RESOURCE_DESC ro_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, kUavSide, kUavSide, 1, 1,
                              DXGI_FORMAT_R32_UINT, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
  D3D12_RESOURCE_DESC uav_tdesc = ro_desc;
  uav_tdesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  auto ro_info = device->GetResourceAllocationInfo(0, 1, &ro_desc);
  auto ut_info = device->GetResourceAllocationInfo(0, 1, &uav_tdesc);
  UINT64 off_ro = 0;
  UINT64 off_ut = align_up(ro_info.SizeInBytes, ut_info.Alignment);
  UINT64 nonrt_heap_size = align_up(off_ut + ut_info.SizeInBytes, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);

  D3D12_HEAP_DESC nonrt_hdesc{nonrt_heap_size, {D3D12_HEAP_TYPE_DEFAULT}, 0,
                              D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES};
  ComPtr<ID3D12Heap> nonrt_heap;
  CHECK(device->CreateHeap(&nonrt_hdesc, IID_PPV_ARGS(&nonrt_heap)));
  ComPtr<ID3D12Resource> ro_tex, uav_tex;
  CHECK(device->CreatePlacedResource(nonrt_heap.Get(), off_ro, &ro_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                     IID_PPV_ARGS(&ro_tex)));
  CHECK(device->CreatePlacedResource(nonrt_heap.Get(), off_ut, &uav_tdesc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                     nullptr, IID_PPV_ARGS(&uav_tex)));

  constexpr UINT kUavCount = kUavSide * kUavSide;
  D3D12_RESOURCE_DESC uav_bdesc{D3D12_RESOURCE_DIMENSION_BUFFER, 0, kUavCount * sizeof(UINT), 1, 1, 1,
                                DXGI_FORMAT_UNKNOWN, {1, 0}, D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
  auto ub_info = device->GetResourceAllocationInfo(0, 1, &uav_bdesc);
  D3D12_HEAP_DESC buf_hdesc{align_up(ub_info.SizeInBytes, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT),
                            {D3D12_HEAP_TYPE_DEFAULT}, 0, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS};
  ComPtr<ID3D12Heap> buf_heap;
  CHECK(device->CreateHeap(&buf_hdesc, IID_PPV_ARGS(&buf_heap)));
  ComPtr<ID3D12Resource> uav_buf;
  CHECK(device->CreatePlacedResource(buf_heap.Get(), 0, &uav_bdesc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                     IID_PPV_ARGS(&uav_buf)));

  D3D12_PLACED_SUBRESOURCE_FOOTPRINT uav_fp;
  UINT64 uav_up_bytes;
  device->GetCopyableFootprints(&ro_desc, 0, 1, 0, &uav_fp, nullptr, nullptr, &uav_up_bytes);
  auto up_buf = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, uav_up_bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
  BYTE *up_bytes;
  CHECK(up_buf->Map(0, nullptr, (void **)&up_bytes));
  for (UINT y = 0; y < kUavSide; y++) {
    UINT *row = (UINT *)(up_bytes + y * uav_fp.Footprint.RowPitch);
    for (UINT x = 0; x < kUavSide; x++)
      row[x] = 0x30000000u + y * kUavSide + x;
  }
  up_buf->Unmap(0, nullptr);

  // Descriptor slots 1..5:
  // 1: ro_tex SRV, 2: uav_tex UAV, 3: uav_buf UAV, 4: uav_tex SRV, 5: uav_buf SRV
  device->CreateShaderResourceView(ro_tex.Get(), nullptr, cpu_slot(1));
  device->CreateUnorderedAccessView(uav_tex.Get(), nullptr, nullptr, cpu_slot(2));
  D3D12_UNORDERED_ACCESS_VIEW_DESC uav_bview{DXGI_FORMAT_UNKNOWN, D3D12_UAV_DIMENSION_BUFFER};
  uav_bview.Buffer = {0, kUavCount, sizeof(UINT), 0, D3D12_BUFFER_UAV_FLAG_NONE};
  device->CreateUnorderedAccessView(uav_buf.Get(), nullptr, &uav_bview, cpu_slot(3));
  device->CreateShaderResourceView(uav_tex.Get(), nullptr, cpu_slot(4));
  D3D12_SHADER_RESOURCE_VIEW_DESC srv_bview{DXGI_FORMAT_UNKNOWN, D3D12_SRV_DIMENSION_BUFFER,
                                            D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING};
  srv_bview.Buffer = {0, kUavCount, sizeof(UINT), D3D12_BUFFER_SRV_FLAG_NONE};
  device->CreateShaderResourceView(uav_buf.Get(), &srv_bview, cpu_slot(5));

  auto res_out = buffer(device.Get(), D3D12_HEAP_TYPE_DEFAULT, 2 * kUavCount * sizeof(UINT),
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto res_rb = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, 2 * kUavCount * sizeof(UINT),
                       D3D12_RESOURCE_STATE_COPY_DEST);
  CHECK(forget(res_rb.Get()));

  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), pso_cs_write.Get()));
  D3D12_TEXTURE_COPY_LOCATION ro_dst{ro_tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  D3D12_TEXTURE_COPY_LOCATION ro_src{up_buf.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  ro_src.PlacedFootprint = uav_fp;
  list->CopyTextureRegion(&ro_dst, 0, 0, 0, &ro_src, nullptr);
  transition(list.Get(), ro_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  list->SetDescriptorHeaps(1, descs);
  list->SetComputeRootSignature(cs1_rs.Get());
  list->SetComputeRootDescriptorTable(0, gpu_slot(1));
  list->SetComputeRootDescriptorTable(1, gpu_slot(2));
  list->Dispatch(kUavSide / 8, kUavSide / 8, 1);
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), pso_cs_readback.Get()));
  transition(list.Get(), uav_tex.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  transition(list.Get(), uav_buf.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
             D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
  list->SetDescriptorHeaps(1, descs);
  list->SetComputeRootSignature(cs2_rs.Get());
  list->SetComputeRootDescriptorTable(0, gpu_slot(4));
  list->SetComputeRootUnorderedAccessView(1, res_out->GetGPUVirtualAddress());
  list->Dispatch(kUavSide / 8, kUavSide / 8, 1);
  transition(list.Get(), res_out.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  list->CopyResource(res_rb.Get(), res_out.Get());
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  const UINT *uav_got;
  CHECK(res_rb->Map(0, nullptr, (void **)&uav_got));
  UINT uav_mismatches = 0;
  for (UINT i = 0; i < kUavCount; i++) {
    UINT base = 0x30000000u + i;
    UINT exp_t = base ^ 0xA5A50001u;
    UINT exp_b = base ^ 0x5A5A0002u;
    if (uav_got[i] != exp_t || uav_got[kUavCount + i] != exp_b) {
      if (uav_mismatches < 8)
        printf("UAV mismatch #%u: tex=%08x(want %08x) buf=%08x(want %08x)\n", i, uav_got[i], exp_t,
               uav_got[kUavCount + i], exp_b);
      uav_mismatches++;
    }
  }
  res_rb->Unmap(0, nullptr);
  expect(uav_mismatches == 0, "Subtest B: %u / %u mismatches on Placed UAV tex/buf", uav_mismatches, kUavCount);

  // =========================================================================
  // Subtest C: Placed RDG Churn Lifecycle (32 iterations create -> use -> release)
  // =========================================================================
  step("Subtest C: 32-iteration Placed RT + DS + UAV Buffer churn");
  for (UINT iter = 0; iter < 32; iter++) {
    ComPtr<ID3D12Resource> tmp_rt, tmp_ds, tmp_ub;
    CHECK(device->CreatePlacedResource(rt_heap.Get(), off_rt0, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr,
                                       IID_PPV_ARGS(&tmp_rt)));
    CHECK(device->CreatePlacedResource(rt_heap.Get(), off_ds, &ds_desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, nullptr,
                                       IID_PPV_ARGS(&tmp_ds)));
    CHECK(device->CreatePlacedResource(buf_heap.Get(), 0, &uav_bdesc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                       IID_PPV_ARGS(&tmp_ub)));
    device->CreateRenderTargetView(tmp_rt.Get(), nullptr, rtv0);
    device->CreateDepthStencilView(tmp_ds.Get(), nullptr, dsv);
    device->CreateShaderResourceView(ro_tex.Get(), nullptr, cpu_slot(6));
    device->CreateUnorderedAccessView(tmp_ub.Get(), nullptr, &uav_bview, cpu_slot(7));
    CHECK(alloc->Reset());
    CHECK(list->Reset(alloc.Get(), nullptr));
    const float c[4] = {(iter % 10) / 10.0f, 0.2f, 0.3f, 1.0f};
    list->ClearRenderTargetView(rtv0, c, 0, nullptr);
    list->ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 1.0f, 0, 0, nullptr);
    if (iter & 1) {
      CHECK(list->Close());
      ID3D12CommandList *lists[] = {list.Get()};
      queue->ExecuteCommandLists(1, lists);
      tmp_rt.Reset();
      tmp_ds.Reset();
      tmp_ub.Reset();
      ComPtr<ID3D12Fence> fence;
      CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
      auto ev = CreateEventA(nullptr, FALSE, FALSE, nullptr);
      CHECK(queue->Signal(fence.Get(), 1));
      CHECK(fence->SetEventOnCompletion(1, ev));
      WaitForSingleObject(ev, INFINITE);
      CloseHandle(ev);
    } else {
      CHECK(submit(device.Get(), queue.Get(), list.Get()));
    }
  }
  expect(SUCCEEDED(device->GetDeviceRemovedReason()), "Subtest C: device alive after 32 placed churn iterations");

  return verdict();
}
