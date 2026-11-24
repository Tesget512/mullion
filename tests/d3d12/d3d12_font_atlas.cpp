// contract: non-RT placed 2D textures (e.g. A8_UNORM and R8_UNORM atlases created with
// D3D12_RESOURCE_FLAG_NONE on ALLOW_ONLY_NON_RT_DS_TEXTURES heaps reusing prior heap ranges) must not
// incur speculative render-target DCC metadata or 64-row sampling corruption across full and incremental
// CopyTextureRegion uploads and multiple render submissions, and ResolveSubresource / ResolveSubresourceRegion
// must still succeed when targeting a placed non-RT single-sampled color texture.
#include "d3d12_test.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

static const char hlsl[] = R"hlsl(
Texture2D<float4> tex_a8 : register(t0);
Texture2D<float4> tex_r8 : register(t1);
SamplerState smp : register(s0);

float4 vs(uint id : SV_VertexID) : SV_Position {
  float2 uv = float2((id << 1) & 2, id & 2);
  return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}

float4 ps_sample(float4 pos : SV_Position) : SV_Target {
  float2 uv = pos.xy / 2048.0;
  float a = tex_a8.SampleLevel(smp, uv, 0).a;
  float r = tex_r8.SampleLevel(smp, uv, 0).r;
  return float4(a, r, 0.0, 1.0);
}

float4 ps_msaa(float4 pos : SV_Position, uint s : SV_SampleIndex) : SV_Target {
  uint2 p = uint2(pos.xy);
  uint base = ((p.x + p.y * 3u) & 63u) * 2u + 16u;
  uint v0 = base + s * 4u;
  uint v1 = (base >> 1) + s * 8u;
  return float4(v0 / 255.0, v1 / 255.0, 64.0 / 255.0, 1.0);
}
)hlsl";

static UINT64
align_up(UINT64 v, UINT64 a) {
  return (v + a - 1) & ~(a - 1);
}

static uint8_t
texel_a8(UINT x, UINT y, UINT gen) {
  return uint8_t((((x * 3u + y * 5u + gen * 19u + 17u) & 0x7fu) | 0x80u));
}

static uint8_t
texel_r8(UINT x, UINT y, UINT gen) {
  return uint8_t((((x * 7u + y * 11u + gen * 23u + 9u) & 0x7fu) | 0x80u));
}

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler)) {
    printf("skipped: dxcompiler.dll not found\n");
    return 77;
  }

  auto vs = compiler.compile(hlsl, "vs", "vs");
  auto ps_sample = compiler.compile(hlsl, "ps_sample", "ps");
  auto ps_msaa = compiler.compile(hlsl, "ps_msaa", "ps");
  if (!expect(!vs.empty() && !ps_sample.empty() && !ps_msaa.empty(), "HLSL compiled"))
    return verdict();

  ComPtr<ID3D12Device> device;
  CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  D3D12_FEATURE_DATA_ARCHITECTURE arch{};
  CHECK(device->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch, sizeof(arch)));

  ComPtr<ID3D12CommandQueue> queue;
  const D3D12_COMMAND_QUEUE_DESC qdesc{D3D12_COMMAND_LIST_TYPE_DIRECT};
  CHECK(device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&queue)));
  ComPtr<ID3D12CommandAllocator> alloc;
  CHECK(device->CreateCommandAllocator(qdesc.Type, IID_PPV_ARGS(&alloc)));
  ComPtr<ID3D12GraphicsCommandList> list;
  CHECK(device->CreateCommandList(0, qdesc.Type, alloc.Get(), nullptr, IID_PPV_ARGS(&list)));
  CHECK(list->Close());

  ComPtr<ID3D12GraphicsCommandList1> list1;
  CHECK(list.As(&list1));

  // Root signature with 2 SRVs + static point-clamp sampler
  D3D12_DESCRIPTOR_RANGE srv_range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0};
  D3D12_ROOT_PARAMETER param{D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE};
  param.DescriptorTable = {1, &srv_range};
  D3D12_STATIC_SAMPLER_DESC sampler{D3D12_FILTER_MIN_MAG_MIP_POINT,
                                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                    D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                                    0.0f,
                                    1,
                                    D3D12_COMPARISON_FUNC_NEVER,
                                    D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK,
                                    0.0f,
                                    D3D12_FLOAT32_MAX,
                                    0,
                                    0,
                                    D3D12_SHADER_VISIBILITY_PIXEL};
  D3D12_ROOT_SIGNATURE_DESC rs_desc{1, &param, 1, &sampler};
  auto rs = root_signature(device.Get(), rs_desc);
  CHECK(rs ? S_OK : E_FAIL);

  D3D12_GRAPHICS_PIPELINE_STATE_DESC sample_pso_desc{rs.Get(), bytecode(vs), bytecode(ps_sample)};
  sample_pso_desc.SampleMask = ~0u;
  sample_pso_desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
  sample_pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  sample_pso_desc.NumRenderTargets = 1;
  sample_pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
  sample_pso_desc.SampleDesc = {1, 0};
  sample_pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  ComPtr<ID3D12PipelineState> pso_sample;
  CHECK(device->CreateGraphicsPipelineState(&sample_pso_desc, IID_PPV_ARGS(&pso_sample)));

  D3D12_GRAPHICS_PIPELINE_STATE_DESC msaa_pso_desc{rs.Get(), bytecode(vs), bytecode(ps_msaa)};
  msaa_pso_desc.SampleMask = ~0u;
  msaa_pso_desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
  msaa_pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  msaa_pso_desc.NumRenderTargets = 1;
  msaa_pso_desc.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
  msaa_pso_desc.SampleDesc = {4, 0};
  msaa_pso_desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  ComPtr<ID3D12PipelineState> pso_msaa;
  CHECK(device->CreateGraphicsPipelineState(&msaa_pso_desc, IID_PPV_ARGS(&pso_msaa)));

  // Non-RT/DS placed heap (D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES = DENY_BUFFERS | DENY_RT_DS_TEXTURES).
  D3D12_HEAP_DESC heap_desc{32ull * 1024ull * 1024ull,
                            {D3D12_HEAP_TYPE_DEFAULT},
                            D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT,
                            D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES};
  ComPtr<ID3D12Heap> non_rt_heap;
  CHECK(device->CreateHeap(&heap_desc, IID_PPV_ARGS(&non_rt_heap)));

  // Check allocation info of 2048x2048 A8_UNORM flags=0 (non-Apple7/discrete must not inflate with DCC metadata).
  const UINT kAtlasSide = 2048;
  D3D12_RESOURCE_DESC a8_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, kAtlasSide, kAtlasSide, 1, 1,
                              DXGI_FORMAT_A8_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
  D3D12_RESOURCE_DESC r8_desc = a8_desc;
  r8_desc.Format = DXGI_FORMAT_R8_UNORM;
  auto a8_info = device->GetResourceAllocationInfo(0, 1, &a8_desc);
  auto r8_info = device->GetResourceAllocationInfo(0, 1, &r8_desc);
  printf("AllocationInfo 2048x2048 A8_UNORM: size=%llu align=%llu (UMA=%d)\n",
         (unsigned long long)a8_info.SizeInBytes, (unsigned long long)a8_info.Alignment, (int)arch.UMA);
  expect(arch.UMA || a8_info.SizeInBytes == UINT64(kAtlasSide) * kAtlasSide,
         "Discrete GPU non-RT 2048x2048 A8_UNORM SizeInBytes == 4194304 (got %llu)",
         (unsigned long long)a8_info.SizeInBytes);

  // Step 1: Populate and release a placed BC3_UNORM texture overlapping the future A8/R8 placement offsets.
  D3D12_RESOURCE_DESC bc3_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 4096, 1152, 1, 1,
                               DXGI_FORMAT_BC3_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE};
  auto bc3_info = device->GetResourceAllocationInfo(0, 1, &bc3_desc);
  ComPtr<ID3D12Resource> prior_bc3;
  CHECK(device->CreatePlacedResource(non_rt_heap.Get(), 0, &bc3_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                     IID_PPV_ARGS(&prior_bc3)));
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT bc3_fp{};
  UINT64 bc3_total = 0;
  device->GetCopyableFootprints(&bc3_desc, 0, 1, 0, &bc3_fp, nullptr, nullptr, &bc3_total);
  auto bc3_up = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, bc3_total, D3D12_RESOURCE_STATE_GENERIC_READ);
  {
    void *p = nullptr;
    CHECK(bc3_up->Map(0, nullptr, &p));
    memset(p, 0x55, bc3_total);
    bc3_up->Unmap(0, nullptr);
  }
  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), nullptr));
  D3D12_TEXTURE_COPY_LOCATION bc3_dst{prior_bc3.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  D3D12_TEXTURE_COPY_LOCATION bc3_src{bc3_up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  bc3_src.PlacedFootprint = bc3_fp;
  list->CopyTextureRegion(&bc3_dst, 0, 0, 0, &bc3_src, nullptr);
  transition(list.Get(), prior_bc3.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  CHECK(submit(device.Get(), queue.Get(), list.Get()));
  prior_bc3.Reset();
  bc3_up.Reset();

  // Step 2: Place A8_UNORM and R8_UNORM on the same heap overlapping the freed BC3 range (non-zero offset).
  UINT64 off_a8 = align_up(512ull * 1024ull, a8_info.Alignment);
  UINT64 off_r8 = align_up(off_a8 + a8_info.SizeInBytes, r8_info.Alignment);
  if (!expect(off_r8 + r8_info.SizeInBytes <= bc3_info.SizeInBytes + 8ull * 1024ull * 1024ull &&
                  off_r8 + r8_info.SizeInBytes <= heap_desc.SizeInBytes,
              "Heap offsets fit within non-RT heap"))
    return verdict();

  ComPtr<ID3D12Resource> a8_tex, r8_tex;
  CHECK(device->CreatePlacedResource(non_rt_heap.Get(), off_a8, &a8_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                     IID_PPV_ARGS(&a8_tex)));
  CHECK(device->CreatePlacedResource(non_rt_heap.Get(), off_r8, &r8_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                     IID_PPV_ARGS(&r8_tex)));

  const UINT kSampleSide = 256;
  D3D12_HEAP_PROPERTIES def_props{D3D12_HEAP_TYPE_DEFAULT};
  D3D12_RESOURCE_DESC rt_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, kSampleSide, kSampleSide, 1, 1,
                              DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                              D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  ComPtr<ID3D12Resource> out_rt;
  CHECK(device->CreateCommittedResource(&def_props, D3D12_HEAP_FLAG_NONE, &rt_desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                        nullptr, IID_PPV_ARGS(&out_rt)));

  D3D12_DESCRIPTOR_HEAP_DESC srv_hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE};
  D3D12_DESCRIPTOR_HEAP_DESC rtv_hd{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 4, D3D12_DESCRIPTOR_HEAP_FLAG_NONE};
  ComPtr<ID3D12DescriptorHeap> srv_heap, rtv_heap;
  CHECK(device->CreateDescriptorHeap(&srv_hd, IID_PPV_ARGS(&srv_heap)));
  CHECK(device->CreateDescriptorHeap(&rtv_hd, IID_PPV_ARGS(&rtv_heap)));
  UINT srv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  UINT rtv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  auto srv0 = srv_heap->GetCPUDescriptorHandleForHeapStart();
  auto srv1 = srv0;
  srv1.ptr += srv_inc;
  device->CreateShaderResourceView(a8_tex.Get(), nullptr, srv0);
  device->CreateShaderResourceView(r8_tex.Get(), nullptr, srv1);
  auto rtv0 = rtv_heap->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(out_rt.Get(), nullptr, rtv0);

  D3D12_PLACED_SUBRESOURCE_FOOTPRINT atlas_fp{}, out_fp{};
  UINT64 atlas_up_bytes = 0, out_rb_bytes = 0;
  device->GetCopyableFootprints(&a8_desc, 0, 1, 0, &atlas_fp, nullptr, nullptr, &atlas_up_bytes);
  device->GetCopyableFootprints(&rt_desc, 0, 1, 0, &out_fp, nullptr, nullptr, &out_rb_bytes);
  auto up_a8 = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, atlas_up_bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto up_r8 = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, atlas_up_bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto out_rb = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, out_rb_bytes, D3D12_RESOURCE_STATE_COPY_DEST);

  std::vector<uint8_t> exp_a8(kSampleSide * kSampleSide, 0);
  std::vector<uint8_t> exp_r8(kSampleSide * kSampleSide, 0);
  {
    uint8_t *pa = nullptr, *pr = nullptr;
    CHECK(up_a8->Map(0, nullptr, (void **)&pa));
    CHECK(up_r8->Map(0, nullptr, (void **)&pr));
    memset(pa, 0, atlas_up_bytes);
    memset(pr, 0, atlas_up_bytes);
    for (UINT y = 0; y < kSampleSide; y++) {
      for (UINT x = 0; x < kSampleSide; x++) {
        uint8_t va = texel_a8(x, y, 0);
        uint8_t vr = texel_r8(x, y, 0);
        pa[y * atlas_fp.Footprint.RowPitch + x] = va;
        pr[y * atlas_fp.Footprint.RowPitch + x] = vr;
        exp_a8[y * kSampleSide + x] = va;
        exp_r8[y * kSampleSide + x] = vr;
      }
    }
    up_a8->Unmap(0, nullptr);
    up_r8->Unmap(0, nullptr);
  }

  // Upload full 2048x2048 A8 and R8, then sample immediately in the same submission + readback
  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), nullptr));
  D3D12_TEXTURE_COPY_LOCATION a8_dst{a8_tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  D3D12_TEXTURE_COPY_LOCATION a8_src{up_a8.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  a8_src.PlacedFootprint = atlas_fp;
  D3D12_TEXTURE_COPY_LOCATION r8_dst{r8_tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  D3D12_TEXTURE_COPY_LOCATION r8_src{up_r8.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  r8_src.PlacedFootprint = atlas_fp;
  list->CopyTextureRegion(&a8_dst, 0, 0, 0, &a8_src, nullptr);
  list->CopyTextureRegion(&r8_dst, 0, 0, 0, &r8_src, nullptr);
  transition(list.Get(), a8_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  transition(list.Get(), r8_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

  D3D12_VIEWPORT vp{0, 0, float(kSampleSide), float(kSampleSide), 0, 1};
  D3D12_RECT sc{0, 0, LONG(kSampleSide), LONG(kSampleSide)};
  ID3D12DescriptorHeap *descs[] = {srv_heap.Get()};
  const float clr[4] = {0, 0, 0, 0};
  list->ClearRenderTargetView(rtv0, clr, 0, nullptr);
  list->OMSetRenderTargets(1, &rtv0, FALSE, nullptr);
  list->RSSetViewports(1, &vp);
  list->RSSetScissorRects(1, &sc);
  list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  list->SetDescriptorHeaps(1, descs);
  list->SetGraphicsRootSignature(rs.Get());
  list->SetPipelineState(pso_sample.Get());
  list->SetGraphicsRootDescriptorTable(0, srv_heap->GetGPUDescriptorHandleForHeapStart());
  list->DrawInstanced(3, 1, 0, 0);
  transition(list.Get(), out_rt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
  D3D12_TEXTURE_COPY_LOCATION rb_dst{out_rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  rb_dst.PlacedFootprint = out_fp;
  D3D12_TEXTURE_COPY_LOCATION rb_src{out_rt.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  list->CopyTextureRegion(&rb_dst, 0, 0, 0, &rb_src, nullptr);
  transition(list.Get(), out_rt.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
  CHECK(forget(out_rb.Get()));
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  auto check_bands = [&](const char *label) {
    const uint8_t *got = nullptr;
    CHECK(out_rb->Map(0, nullptr, (void **)&got));
    UINT band_err_a8[4] = {}, band_err_r8[4] = {};
    UINT total_err = 0;
    for (UINT y = 0; y < kSampleSide; y++) {
      for (UINT x = 0; x < kSampleSide; x++) {
        const uint8_t *px = got + y * out_fp.Footprint.RowPitch + x * 4;
        uint8_t ea = exp_a8[y * kSampleSide + x];
        uint8_t er = exp_r8[y * kSampleSide + x];
        if (px[0] != ea) {
          band_err_a8[y / 64]++;
          total_err++;
        }
        if (px[1] != er) {
          band_err_r8[y / 64]++;
          total_err++;
        }
      }
    }
    out_rb->Unmap(0, nullptr);
    expect(total_err == 0,
           "%s: mismatches=%u a8_by_64=[%u,%u,%u,%u] r8_by_64=[%u,%u,%u,%u]",
           label, total_err,
           band_err_a8[0], band_err_a8[1], band_err_a8[2], band_err_a8[3],
           band_err_r8[0], band_err_r8[1], band_err_r8[2], band_err_r8[3]);
    return 0;
  };
  step("Subtest A1: Full 2048x2048 placed A8/R8 upload & bindless sample");
  check_bands("Subtest A1");

  // Step 3: Incremental sub-rect CopyTextureRegion (256B aligned RowPitch) spanning 64-row boundaries,
  // including hoisted copy before an open render pass, and later-frame sampling.
  const UINT sub_w = 192, sub_h = 32;
  const UINT sub_pitch = 256;
  const UINT sub_ys[4] = {48, 112, 176, 224};
  auto sub_up_a8 = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, sub_pitch * sub_h * 4, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto sub_up_r8 = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, sub_pitch * sub_h * 4, D3D12_RESOURCE_STATE_GENERIC_READ);
  {
    uint8_t *pa = nullptr, *pr = nullptr;
    CHECK(sub_up_a8->Map(0, nullptr, (void **)&pa));
    CHECK(sub_up_r8->Map(0, nullptr, (void **)&pr));
    memset(pa, 0, sub_pitch * sub_h * 4);
    memset(pr, 0, sub_pitch * sub_h * 4);
    for (UINT b = 0; b < 4; b++) {
      UINT dst_y0 = sub_ys[b];
      for (UINT dy = 0; dy < sub_h; dy++) {
        for (UINT dx = 0; dx < sub_w; dx++) {
          UINT x = 16 + dx, y = dst_y0 + dy;
          uint8_t va = texel_a8(x, y, b + 2);
          uint8_t vr = texel_r8(x, y, b + 2);
          pa[(b * sub_h + dy) * sub_pitch + dx] = va;
          pr[(b * sub_h + dy) * sub_pitch + dx] = vr;
          exp_a8[y * kSampleSide + x] = va;
          exp_r8[y * kSampleSide + x] = vr;
        }
      }
    }
    sub_up_a8->Unmap(0, nullptr);
    sub_up_r8->Unmap(0, nullptr);
  }

  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), nullptr));
  transition(list.Get(), a8_tex.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
  transition(list.Get(), r8_tex.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
  for (UINT b = 0; b < 4; b++) {
    D3D12_TEXTURE_COPY_LOCATION s_a8{sub_up_a8.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    s_a8.PlacedFootprint = {UINT64(b) * sub_h * sub_pitch, {DXGI_FORMAT_A8_UNORM, sub_w, sub_h, 1, sub_pitch}};
    D3D12_TEXTURE_COPY_LOCATION s_r8{sub_up_r8.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    s_r8.PlacedFootprint = {UINT64(b) * sub_h * sub_pitch, {DXGI_FORMAT_R8_UNORM, sub_w, sub_h, 1, sub_pitch}};
    D3D12_BOX box{0, 0, 0, sub_w, sub_h, 1};
    list->CopyTextureRegion(&a8_dst, 16, sub_ys[b], 0, &s_a8, &box);
    list->CopyTextureRegion(&r8_dst, 16, sub_ys[b], 0, &s_r8, &box);
  }
  transition(list.Get(), a8_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  transition(list.Get(), r8_tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  // Separate submission sampling the incrementally updated atlases
  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), nullptr));
  list->ClearRenderTargetView(rtv0, clr, 0, nullptr);
  list->OMSetRenderTargets(1, &rtv0, FALSE, nullptr);
  list->RSSetViewports(1, &vp);
  list->RSSetScissorRects(1, &sc);
  list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  list->SetDescriptorHeaps(1, descs);
  list->SetGraphicsRootSignature(rs.Get());
  list->SetPipelineState(pso_sample.Get());
  list->SetGraphicsRootDescriptorTable(0, srv_heap->GetGPUDescriptorHandleForHeapStart());
  list->DrawInstanced(3, 1, 0, 0);
  transition(list.Get(), out_rt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
  list->CopyTextureRegion(&rb_dst, 0, 0, 0, &rb_src, nullptr);
  transition(list.Get(), out_rt.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
  CHECK(forget(out_rb.Get()));
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  step("Subtest A2: Incremental 256B-pitch sub-rect updates across all 64-row bands");
  check_bands("Subtest A2");

  // =========================================================================
  // Subtest B: ResolveSubresource (AVERAGE) & ResolveSubresourceRegion (MAX) into
  // placed D3D12_RESOURCE_FLAG_NONE single-sampled color textures on non-RT heap.
  // =========================================================================
  step("Subtest B: Resolve AVERAGE & MAX into placed D3D12_RESOURCE_FLAG_NONE targets");
  const UINT kResSide = 64;
  D3D12_RESOURCE_DESC msaa_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, kResSide, kResSide, 1, 1,
                                DXGI_FORMAT_R8G8B8A8_UNORM, {4, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  D3D12_RESOURCE_DESC res_dst_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, kResSide, kResSide, 1, 1,
                                   DXGI_FORMAT_R8G8B8A8_UNORM, {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                                   D3D12_RESOURCE_FLAG_NONE};
  auto res_dst_info = device->GetResourceAllocationInfo(0, 1, &res_dst_desc);
  UINT64 off_avg = align_up(off_r8 + r8_info.SizeInBytes, res_dst_info.Alignment);
  UINT64 off_max = align_up(off_avg + res_dst_info.SizeInBytes, res_dst_info.Alignment);
  ComPtr<ID3D12Resource> msaa_rt, placed_avg, placed_max;
  CHECK(device->CreateCommittedResource(&def_props, D3D12_HEAP_FLAG_NONE, &msaa_desc, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                        nullptr, IID_PPV_ARGS(&msaa_rt)));
  CHECK(device->CreatePlacedResource(non_rt_heap.Get(), off_avg, &res_dst_desc, D3D12_RESOURCE_STATE_RESOLVE_DEST,
                                     nullptr, IID_PPV_ARGS(&placed_avg)));
  CHECK(device->CreatePlacedResource(non_rt_heap.Get(), off_max, &res_dst_desc, D3D12_RESOURCE_STATE_COPY_DEST,
                                     nullptr, IID_PPV_ARGS(&placed_max)));

  auto rtv_msaa = rtv_heap->GetCPUDescriptorHandleForHeapStart();
  rtv_msaa.ptr += rtv_inc;
  device->CreateRenderTargetView(msaa_rt.Get(), nullptr, rtv_msaa);

  D3D12_PLACED_SUBRESOURCE_FOOTPRINT res_fp{};
  UINT64 res_bytes = 0;
  device->GetCopyableFootprints(&res_dst_desc, 0, 1, 0, &res_fp, nullptr, nullptr, &res_bytes);
  auto sentinel_up = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, res_bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto avg_rb = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, res_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
  auto max_rb = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, res_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
  {
    uint8_t *ps = nullptr;
    CHECK(sentinel_up->Map(0, nullptr, (void **)&ps));
    for (UINT y = 0; y < kResSide; y++) {
      for (UINT x = 0; x < kResSide; x++) {
        uint8_t *q = ps + y * res_fp.Footprint.RowPitch + x * 4;
        q[0] = 0x11; q[1] = 0x22; q[2] = 0x33; q[3] = 0xFF;
      }
    }
    sentinel_up->Unmap(0, nullptr);
  }

  D3D12_RECT max_src_rect{4, 4, 24, 20};
  const UINT max_dst_x = 28, max_dst_y = 12;

  CHECK(alloc->Reset());
  CHECK(list->Reset(alloc.Get(), nullptr));
  // Initialize placed_max with sentinel pattern so partial resolve preserves outside pixels
  D3D12_TEXTURE_COPY_LOCATION max_init_dst{placed_max.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  D3D12_TEXTURE_COPY_LOCATION max_init_src{sentinel_up.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  max_init_src.PlacedFootprint = res_fp;
  list->CopyTextureRegion(&max_init_dst, 0, 0, 0, &max_init_src, nullptr);
  transition(list.Get(), placed_max.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_RESOLVE_DEST);

  D3D12_VIEWPORT rvp{0, 0, float(kResSide), float(kResSide), 0, 1};
  D3D12_RECT rsc{0, 0, LONG(kResSide), LONG(kResSide)};
  list->OMSetRenderTargets(1, &rtv_msaa, FALSE, nullptr);
  list->RSSetViewports(1, &rvp);
  list->RSSetScissorRects(1, &rsc);
  list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  list->SetGraphicsRootSignature(rs.Get());
  list->SetPipelineState(pso_msaa.Get());
  list->DrawInstanced(3, 1, 0, 0);

  transition(list.Get(), msaa_rt.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
  list->ResolveSubresource(placed_avg.Get(), 0, msaa_rt.Get(), 0, DXGI_FORMAT_R8G8B8A8_UNORM);
  list1->ResolveSubresourceRegion(placed_max.Get(), 0, max_dst_x, max_dst_y, msaa_rt.Get(), 0, &max_src_rect,
                                  DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOLVE_MODE_MAX);

  transition(list.Get(), placed_avg.Get(), D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
  transition(list.Get(), placed_max.Get(), D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
  D3D12_TEXTURE_COPY_LOCATION avg_rd_dst{avg_rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  avg_rd_dst.PlacedFootprint = res_fp;
  D3D12_TEXTURE_COPY_LOCATION avg_rd_src{placed_avg.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  D3D12_TEXTURE_COPY_LOCATION max_rd_dst{max_rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
  max_rd_dst.PlacedFootprint = res_fp;
  D3D12_TEXTURE_COPY_LOCATION max_rd_src{placed_max.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  list->CopyTextureRegion(&avg_rd_dst, 0, 0, 0, &avg_rd_src, nullptr);
  list->CopyTextureRegion(&max_rd_dst, 0, 0, 0, &max_rd_src, nullptr);
  CHECK(forget(avg_rb.Get()));
  CHECK(forget(max_rb.Get()));
  CHECK(submit(device.Get(), queue.Get(), list.Get()));

  const uint8_t *got_avg = nullptr, *got_max = nullptr;
  CHECK(avg_rb->Map(0, nullptr, (void **)&got_avg));
  CHECK(max_rb->Map(0, nullptr, (void **)&got_max));
  UINT avg_err = 0, max_err = 0;
  for (UINT y = 0; y < kResSide; y++) {
    for (UINT x = 0; x < kResSide; x++) {
      UINT base = ((x + y * 3u) & 63u) * 2u + 16u;
      UINT exp_avg_r = base + 6u;       // avg(0,4,8,12) = 6
      UINT exp_avg_g = (base >> 1) + 12u; // avg(0,8,16,24) = 12
      const uint8_t *pa = got_avg + y * res_fp.Footprint.RowPitch + x * 4;
      if (abs(int(pa[0]) - int(exp_avg_r)) > 1 || abs(int(pa[1]) - int(exp_avg_g)) > 1 ||
          pa[2] != 64 || pa[3] != 255)
        avg_err++;

      bool inside = x >= max_dst_x && x < max_dst_x + UINT(max_src_rect.right - max_src_rect.left) &&
                    y >= max_dst_y && y < max_dst_y + UINT(max_src_rect.bottom - max_src_rect.top);
      const uint8_t *pm = got_max + y * res_fp.Footprint.RowPitch + x * 4;
      if (inside) {
        UINT sx = max_src_rect.left + (x - max_dst_x);
        UINT sy = max_src_rect.top + (y - max_dst_y);
        UINT sbase = ((sx + sy * 3u) & 63u) * 2u + 16u;
        UINT em_r = sbase + 12u;
        UINT em_g = (sbase >> 1) + 24u;
        if (pm[0] != em_r || pm[1] != em_g || pm[2] != 64 || pm[3] != 255)
          max_err++;
      } else {
        if (pm[0] != 0x11 || pm[1] != 0x22 || pm[2] != 0x33 || pm[3] != 0xFF)
          max_err++;
      }
    }
  }
  avg_rb->Unmap(0, nullptr);
  max_rb->Unmap(0, nullptr);
  expect(avg_err == 0 && max_err == 0,
         "Subtest B resolve into placed non-RT: avg_err=%u max_err=%u", avg_err, max_err);

  return verdict();
}
