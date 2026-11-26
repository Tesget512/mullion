// contract: narrowing extracts from vector compute system-value inputs (SV_GroupID, SV_DispatchThreadID) to 16-bit
// (even and odd lanes) and 8-bit sub-lanes produce exact values and compile into valid compute pipelines without
// backend compiler failures.
#include "d3d12_test.hpp"
#include <cstdint>

static const char hlsl[] = R"hlsl(
struct ShortOut {
  uint16_t gx, gy, gz, w;
};
RWStructuredBuffer<ShortOut> short_out : register(u0);
RWStructuredBuffer<uint2> wide_out : register(u1);

[numthreads(4, 2, 2)]
void cs_even(uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID, uint flat : SV_GroupIndex) {
  uint16_t3 g16 = (uint16_t3)gid;
  uint16_t3 d16 = (uint16_t3)dtid;
  uint group_linear = (gid.z * 3 + gid.y) * 4 + gid.x;
  uint idx = group_linear * 16 + flat;
  ShortOut s;
  s.gx = g16.x;
  s.gy = g16.y;
  s.gz = g16.z;
  s.w = d16.x ^ (d16.y << 4) ^ (d16.z << 8);
  short_out[idx] = s;
}

[numthreads(64, 1, 1)]
void cs_odd_and_byte(uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID) {
  uint16_t3 g_hi = (uint16_t3)(gid >> 16);
  uint16_t3 d_hi = (uint16_t3)(dtid >> 16);
  uint b0 = dtid.x & 0xffu;
  uint b1 = (dtid.x >> 8) & 0xffu;
  uint b2 = (dtid.x >> 16) & 0xffu;
  uint b3 = (dtid.x >> 24) & 0xffu;
  uint packed_bytes = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  uint packed_hi = uint(d_hi.x) | (uint(d_hi.y) << 8) | (uint(d_hi.z) << 12) |
                   (uint(g_hi.x) << 16) | (uint(g_hi.y) << 20) | (uint(g_hi.z) << 24) |
                   (((gid.x >> 8) & 0xfu) << 28);
  uint idx = ((dtid.z * 2 + dtid.y) * (1025u * 64u)) + dtid.x;
  wide_out[idx] = uint2(packed_bytes, packed_hi);
}
)hlsl";

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler)) {
    printf("skipped: dxcompiler.dll not found\n");
    return 77;
  }
  if (!compiler.dxc) {
    printf("skipped: native 16-bit types require SM 6.2 DXIL\n");
    return 77;
  }

  auto cs_even = compiler.compile(hlsl, "cs_even", "cs_6_2", {}, {L"-enable-16bit-types"});
  auto cs_odd = compiler.compile(hlsl, "cs_odd_and_byte", "cs_6_2", {}, {L"-enable-16bit-types"});
  if (cs_even.empty() || cs_odd.empty()) {
    printf("failed: HLSL did not compile\n");
    return 1;
  }

  ComPtr<ID3D12Device> device;
  CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  D3D12_FEATURE_DATA_D3D12_OPTIONS4 options{};
  CHECK(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options, sizeof(options)));
  if (!options.Native16BitShaderOpsSupported) {
    printf("skipped: native 16-bit shader operations not reported\n");
    return 77;
  }

  D3D12_ROOT_PARAMETER params[2]{};
  params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  params[0].Descriptor = {0, 0};
  params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
  params[1].Descriptor = {1, 0};
  auto rs = root_signature(device.Get(), {(UINT)std::size(params), params});

  ComPtr<ID3D12PipelineState> pso_even, pso_odd;
  {
    D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = rs.Get();
    desc.CS = bytecode(cs_even);
    CHECK(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso_even)));
    desc.CS = bytecode(cs_odd);
    CHECK(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso_odd)));
  }

  struct ShortOut {
    uint16_t gx, gy, gz, w;
  };
  const UINT even_groups_x = 4, even_groups_y = 3, even_groups_z = 2, even_threads = 16;
  const UINT even_count = even_groups_x * even_groups_y * even_groups_z * even_threads;
  const UINT64 even_bytes = even_count * sizeof(ShortOut);

  const UINT odd_groups_x = 1025, odd_groups_y = 2, odd_groups_z = 2, odd_threads = 64;
  const UINT odd_count = odd_groups_x * odd_threads * odd_groups_y * odd_groups_z;
  const UINT64 odd_bytes = odd_count * sizeof(UINT) * 2;

  auto short_gpu = buffer(device.Get(), D3D12_HEAP_TYPE_DEFAULT, even_bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto short_rb = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, even_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
  auto wide_gpu = buffer(device.Get(), D3D12_HEAP_TYPE_DEFAULT, odd_bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
  auto wide_rb = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, odd_bytes, D3D12_RESOURCE_STATE_COPY_DEST);

  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> list;
  D3D12_COMMAND_QUEUE_DESC qdesc{D3D12_COMMAND_LIST_TYPE_DIRECT};
  CHECK(device->CreateCommandQueue(&qdesc, IID_PPV_ARGS(&queue)));
  CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
  CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), pso_even.Get(), IID_PPV_ARGS(&list)));

  step("dispatching narrow compute system-value extractors");
  list->SetComputeRootSignature(rs.Get());
  list->SetComputeRootUnorderedAccessView(0, short_gpu->GetGPUVirtualAddress());
  list->SetComputeRootUnorderedAccessView(1, wide_gpu->GetGPUVirtualAddress());
  list->Dispatch(even_groups_x, even_groups_y, even_groups_z);
  list->SetPipelineState(pso_odd.Get());
  list->Dispatch(odd_groups_x, odd_groups_y, odd_groups_z);
  transition(list.Get(), short_gpu.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  transition(list.Get(), wide_gpu.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
  list->CopyResource(short_rb.Get(), short_gpu.Get());
  list->CopyResource(wide_rb.Get(), wide_gpu.Get());
  HRESULT ran = submit(device.Get(), queue.Get(), list.Get());
  if (!expect(ran == S_OK, "compute dispatches failed: %08lx", ran))
    return verdict();

  step("checking 16-bit SV_GroupID and SV_DispatchThreadID lanes");
  const ShortOut *got_short = nullptr;
  CHECK(short_rb->Map(0, nullptr, (void **)&got_short));
  unsigned wrong_short = 0;
  for (UINT gz = 0; gz < even_groups_z; gz++)
    for (UINT gy = 0; gy < even_groups_y; gy++)
      for (UINT gx = 0; gx < even_groups_x; gx++)
        for (UINT tz = 0; tz < 2; tz++)
          for (UINT ty = 0; ty < 2; ty++)
            for (UINT tx = 0; tx < 4; tx++) {
              UINT flat = (tz * 2 + ty) * 4 + tx;
              UINT group_linear = (gz * even_groups_y + gy) * even_groups_x + gx;
              UINT idx = group_linear * 16 + flat;
              uint16_t want_w = uint16_t((gx * 4 + tx) ^ ((gy * 2 + ty) << 4) ^ ((gz * 2 + tz) << 8));
              const auto &g = got_short[idx];
              if ((g.gx != gx || g.gy != gy || g.gz != gz || g.w != want_w) && wrong_short++ < 8)
                expect(false, "even[%u] = (%u,%u,%u,%#x), want (%u,%u,%u,%#x)", idx, g.gx, g.gy, g.gz, g.w, gx, gy, gz, want_w);
            }
  expect(wrong_short <= 8, "and %u more even-lane mismatches", wrong_short - 8);
  short_rb->Unmap(0, nullptr);

  step("checking odd 16-bit and 8-bit SV_DispatchThreadID/SV_GroupID lanes");
  const UINT *got_wide = nullptr;
  CHECK(wide_rb->Map(0, nullptr, (void **)&got_wide));
  unsigned wrong_wide = 0;
  for (UINT dz = 0; dz < odd_groups_z; dz++)
    for (UINT dy = 0; dy < odd_groups_y; dy++)
      for (UINT dx = 0; dx < odd_groups_x * odd_threads; dx++) {
        UINT gx = dx / odd_threads;
        UINT idx = ((dz * odd_groups_y + dy) * (odd_groups_x * odd_threads)) + dx;
        UINT want0 = dx;
        UINT want1 = ((dx >> 16) & 0xffu) | (((dy >> 16) & 0xfu) << 8) | (((dz >> 16) & 0xfu) << 12) |
                     (((gx >> 16) & 0xfu) << 16) | (((dy >> 16) & 0xfu) << 20) | (((dz >> 16) & 0xfu) << 24) |
                     (((gx >> 8) & 0xfu) << 28);
        UINT got0 = got_wide[idx * 2 + 0];
        UINT got1 = got_wide[idx * 2 + 1];
        if ((got0 != want0 || got1 != want1) && wrong_wide++ < 8)
          expect(false, "odd[%u] (%u,%u,%u) = (%#x,%#x), want (%#x,%#x)", idx, dx, dy, dz, got0, got1, want0, want1);
      }
  expect(wrong_wide <= 8, "and %u more odd/byte-lane mismatches", wrong_wide - 8);
  wide_rb->Unmap(0, nullptr);

  return verdict();
}
