// contract: a vertex shader's outputs reach the pixel shader by register and component, whatever elements either
// declares there (D3D11.3 4.4: signatures; 16.4: one interpolation mode per register):
// - as many scalar elements as the registers hold, each with its own value;
// - floats and integers of either sign side by side, their bits unchanged;
// - an element the pixel shader declares narrower than the vertex shader writes it;
// - two elements of one register, each evaluated at its own offset (EvaluateAttributeSnapped: 1/16 pixel steps from
//   the pixel center, D3D11.3 22.3.25);
// - clip and cull distances, read as inputs (15.4.3).
// every case draws one triangle over the target and is scissored to a column of its own.
// argv[2] selects one case; the field and component boundary probes run only when selected.
#include "d3d12_test.hpp"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <iterator>

static const char hlsl[] = R"hlsl(
// the whole target, and each pixel's own position as an attribute would have it
float4 corner(uint id) { return float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1); }
float2 pixels(float4 pos) { return (pos.xy * float2(0.5, -0.5) + 0.5) * SIZE; }

struct Many { float4 pos : SV_Position; MANY_FIELDS };
Many vs_many(uint id : SV_VertexID) {
  Many v;
  v.pos = corner(id);
  MANY_SET
  return v;
}
float4 ps_many(Many v) : SV_Target { return float4(MANY_SUM, 0, 0, 0); }
float4 ps_budget(Many v) : SV_Target { return float4(MANY_SUM, v.pos.xy, v.pos.z + v.pos.w); }

struct Kinds {
  float4 pos : SV_Position;
  nointerpolation float f : F;
  nointerpolation uint u : U;
  nointerpolation int i : I;
  nointerpolation float g : G;
};
Kinds vs_kinds(uint id : SV_VertexID) {
  Kinds v;
  v.pos = corner(id);
  v.f = F_VALUE;
  v.u = U_VALUE;
  v.i = I_VALUE;
  v.g = G_VALUE;
  return v;
}
float4 ps_kinds(Kinds v) : SV_Target { return float4(v.f, v.u == U_VALUE, v.i == I_VALUE, v.g); }

struct Wide { float4 pos : SV_Position; float3 before : BEFORE; float4 wide : WIDE; };
Wide vs_wide(uint id : SV_VertexID) {
  Wide v;
  v.pos = corner(id);
  v.before = float3(7, 8, 9);
  v.wide = float4(1, 2, 3, 4);
  return v;
}
float4 ps_narrow(float4 pos : SV_Position, float3 before : BEFORE, float2 wide : WIDE) : SV_Target {
  return float4(wide, before.xz);
}
float4 ps_bad_semantic(float4 pos : SV_Position, float3 before : BEFORE, float2 wide : MISMATCH) : SV_Target {
  return float4(wide, before.xz);
}

struct Pair { float4 pos : SV_Position; float2 a : A; float2 b : B; };
Pair vs_pair(uint id : SV_VertexID) {
  Pair v;
  v.pos = corner(id);
  v.a = pixels(v.pos);
  v.b = 2 * pixels(v.pos) + 1;
  return v;
}
float4 ps_pair(Pair v) : SV_Target {
  return float4(EvaluateAttributeSnapped(v.a, int2(A_OFFSET)), EvaluateAttributeSnapped(v.b, int2(B_OFFSET)));
}

// Unequal clip-space w distinguishes the two vector interpolation modes.
struct Packed {
  float4 pos : SV_Position;
  float2 perspective : P;
  noperspective float3 window : W;
  nointerpolation float f : F;
  nointerpolation uint u : U;
  nointerpolation int i : I;
  nointerpolation float g : G;
};
Packed vs_packed(uint id : SV_VertexID) {
  Packed v;
  float4 p = corner(id);
  float2 xy = pixels(p);
  v.pos = p * (id == 1 ? 2 : id == 2 ? 4 : 1);
  v.perspective = float2(id == 1 ? 2 : 0, id == 2 ? 4 : 0);
  v.window = float3(xy, xy.x + 2 * xy.y);
  v.f = F_VALUE;
  v.u = U_VALUE;
  v.i = I_VALUE;
  v.g = G_VALUE;
  return v;
}
float4 ps_packed(Packed v) : SV_Target {
  if (v.f != F_VALUE || v.u != U_VALUE || v.i != I_VALUE || v.g != G_VALUE)
    return float4(-1, -1, -1, -1);
  return float4(v.perspective, v.window.x + 0.25 * v.window.z, v.window.y);
}

// a register of clip distances and one of cull distances
struct Distances { float4 pos : SV_Position; float4 clip : SV_ClipDistance; float2 cull : SV_CullDistance; };
Distances vs_distances(uint id : SV_VertexID) {
  Distances v;
  v.pos = corner(id);
  v.clip = float4(3, 4, 7, 8);
  v.cull = float2(5, 6);
  return v;
}
float4 ps_distances(Distances v) : SV_Target { return float4(v.clip.xw, v.cull); }

struct CentroidPacked {
  float4 pos : SV_Position;
  centroid float4 c0 : C0; centroid float4 c1 : C1; centroid float4 c2 : C2; centroid float4 c3 : C3; centroid float4 c4 : C4;
  sample float4 s0 : S0; sample float4 s1 : S1; sample float4 s2 : S2; sample float4 s3 : S3; sample float4 s4 : S4;
};
CentroidPacked vs_centroid_packed(uint id : SV_VertexID) {
  CentroidPacked v;
  v.pos = corner(id);
  v.c0 = float4(1, 2, 3, 4);     v.c1 = float4(5, 6, 7, 8);
  v.c2 = float4(9, 10, 11, 12);  v.c3 = float4(13, 14, 15, 16);
  v.c4 = float4(17, 18, 19, 20);
  v.s0 = float4(21, 22, 23, 24); v.s1 = float4(25, 26, 27, 28);
  v.s2 = float4(29, 30, 31, 32); v.s3 = float4(33, 34, 35, 36);
  v.s4 = float4(37, 38, 39, 40);
  return v;
}
float4 ps_centroid_packed(CentroidPacked v) : SV_Target {
  return v.c0 * 1 + v.c1 * 2 + v.c2 * 3 + v.c3 * 4 + v.c4 * 5 +
         v.s0 * 6 + v.s1 * 7 + v.s2 * 8 + v.s3 * 9 + v.s4 * 10;
}

struct ClipPacked {
  float4 pos : SV_Position;
  float4 u0 : U0; float4 u1 : U1; float4 u2 : U2; float4 u3 : U3; float4 u4 : U4;
  float4 u5 : U5; float4 u6 : U6; float4 u7 : U7; float4 u8 : U8; float4 u9 : U9;
  float4 clip : SV_ClipDistance;
};
ClipPacked vs_clip_packed(uint id : SV_VertexID) {
  ClipPacked v;
  v.pos = corner(id);
  v.clip = float4(3, 4, 7, 8);
  v.u0 = float4(1, 2, 3, 4);     v.u1 = float4(5, 6, 7, 8);
  v.u2 = float4(9, 10, 11, 12);  v.u3 = float4(13, 14, 15, 16);
  v.u4 = float4(17, 18, 19, 20); v.u5 = float4(21, 22, 23, 24);
  v.u6 = float4(25, 26, 27, 28); v.u7 = float4(29, 30, 31, 32);
  v.u8 = float4(33, 34, 35, 36); v.u9 = float4(37, 38, 39, 40);
  return v;
}
float4 ps_clip_packed(
  float4 pos : SV_Position,
  float4 u0 : U0, float4 u1 : U1, float4 u2 : U2, float4 u3 : U3, float4 u4 : U4,
  float4 u5 : U5, float4 u6 : U6, float4 u7 : U7, float4 u8 : U8, float4 u9 : U9
) : SV_Target {
  return u0 * 1 + u1 * 2 + u2 * 3 + u3 * 4 + u4 * 5 +
         u5 * 6 + u6 * 7 + u7 * 8 + u8 * 9 + u9 * 10;
}

struct CentroidMask {
  float4 pos : SV_Position;
  centroid float4 c0 : C0; centroid float4 c1 : C1; centroid float4 c2 : C2; centroid float4 c3 : C3;
};
CentroidMask vs_centroid_mask(uint id : SV_VertexID) {
  CentroidMask v;
  v.pos = corner(id);
  v.c0 = float4(1, 2, 3, 4);    v.c1 = float4(5, 6, 7, 8);
  v.c2 = float4(9, 10, 11, 12); v.c3 = float4(13, 14, 15, 16);
  return v;
}
float4 ps_centroid_mask(CentroidMask v) : SV_Target {
  return v.c0 * 1 + v.c1 * 2 + v.c2 * 3 + v.c3 * 4;
}
)hlsl";

struct Pixel {
  float v[4];
};
// what the cases' expectations are made of
struct Context {
  float many_sum, f, g;
  const int *a, *b;
};

int
main(int argc, char **argv) {
  Compiler compiler;
  if (!front_end(argc, argv, compiler)) {
    printf("skipped: dxcompiler.dll not found\n");
    return 77;
  }
  // The largest signatures have 31 user registers and one position register.
  const UINT size = 20, many = 124, column = 4;
  const char *selected = argc > 2 ? argv[2] : nullptr;
  // Backend-specific acceptance mode; these are valid D3D signatures on other devices.
  const bool expect_budget_rejection = argc == 4 && !strcmp(argv[3], "expect-metal-budget-rejection");
  if (argc > 3 && (!expect_budget_rejection || (strcmp(selected, "component-over") && strcmp(selected, "many")))) {
    printf("invalid varying expectation\n");
    return 2;
  }
  struct Budget {
    const char *name;
    UINT fields, lanes;
    const char *modifier = "";
  };
  const Budget budgets[] = {
      {"field-fit", 31, 1}, {"field-over", 32, 1}, {"field-centroid-over", 32, 1, "centroid "},
      {"component-fit", 30, 4}, {"component-over", 31, 4},
  };
  const Budget *budget = nullptr;
  for (const auto &b : budgets)
    if (selected && !strcmp(selected, b.name))
      budget = &b;
  const UINT field_count = budget ? budget->fields : many;
  const UINT lanes = budget ? budget->lanes : 1;
  const int a_offset[2] = {4, -8}, b_offset[2] = {-8, 4};
  const float f_value = 1.5f, g_value = -2.25f;
  std::string fields, set, sum = "0";
  UINT many_sum = 0;
  for (UINT field = 0; field < field_count; field++) {
    auto name = "a" + std::to_string(field);
    if (budget)
      fields += budget->modifier;
    fields += (lanes == 4 ? "float4 " : "float ") + name + " : A" + std::to_string(field) + "; ";
    set += "v." + name + " = " + (lanes == 4 ? "float4(" : "");
    for (UINT lane = 0; lane < lanes; lane++) {
      const UINT n = field * lanes + lane, value = (n * 7) % 13 + (budget ? 1 : 0);
      if (lane)
        set += ", ";
      set += std::to_string(value);
      auto ref = "v." + name;
      if (lanes == 4)
        ref += std::string(".") + "xyzw"[lane];
      sum += " + " + ref + " * " + std::to_string(n + 1);
      many_sum += value * (n + 1);
    }
    set += lanes == 4 ? "); " : "; ";
  }
  auto pair = [](const int *v) { return std::to_string(v[0]) + ", " + std::to_string(v[1]); };
  std::vector<std::string> defines = {
      "SIZE=" + std::to_string(size), "MANY_FIELDS=" + fields, "MANY_SET=" + set,    "MANY_SUM=" + sum,
      "F_VALUE=" + std::to_string(f_value), "G_VALUE=" + std::to_string(g_value),
      // an unsigned value that is a NaN's bits as a float, and a negative integer
      "U_VALUE=0xffc00001", "I_VALUE=-7", "A_OFFSET=" + pair(a_offset),              "B_OFFSET=" + pair(b_offset),
  };
  const Context context{(float)many_sum, f_value, g_value, a_offset, b_offset};
  // a value that is the same at every vertex arrives within a few units of its last place; one interpolated across
  // `size` pixels keeps this much less
  const float constant = 8 * FLT_EPSILON, interpolated = 64 * FLT_EPSILON * size;
  struct Case {
    const char *name, *vs, *ps;
    float tolerance;
    Pixel (*want)(float x, float y, const Context &c);
    ComPtr<ID3D12PipelineState> pso;
    UINT sample_mask = ~0u;
  };
  std::vector<Case> cases = {
      {"many", "vs_many", "ps_many", constant, [](float, float, const Context &c) { return Pixel{{c.many_sum, 0, 0, 0}}; }},
      {"kinds", "vs_kinds", "ps_kinds", constant, [](float, float, const Context &c) { return Pixel{{c.f, 1, 1, c.g}}; }},
      {"narrow", "vs_wide", "ps_narrow", constant, [](float, float, const Context &) { return Pixel{{1, 2, 7, 9}}; }},
      // x and y are the pixel's center, and an offset is in sixteenths of a pixel
      {"pair", "vs_pair", "ps_pair", interpolated,
       [](float x, float y, const Context &c) {
         return Pixel{{x + c.a[0] / 16.f, y + c.a[1] / 16.f, 2 * (x + c.b[0] / 16.f) + 1, 2 * (y + c.b[1] / 16.f) + 1}};
       }},
      {"distances", "vs_distances", "ps_distances", constant, [](float, float, const Context &) { return Pixel{{3, 8, 5, 6}}; }},
  };
  if (budget) {
    cases = {{budget->name, "vs_many", "ps_budget", constant,
              [](float x, float y, const Context &c) { return Pixel{{c.many_sum, x, y, 1}}; }}};
  } else if (selected && !strcmp(selected, "packed")) {
    cases = {{"packed", "vs_packed", "ps_packed", interpolated,
              [](float x, float y, const Context &) {
                constexpr float extent = 2.f * size;
                const float u = x / extent, v = y / extent;
                const float reciprocal_w = 1.f - 0.5f * u - 0.75f * v;
                return Pixel{{u / reciprocal_w, v / reciprocal_w, x + 0.25f * (x + 2 * y), y}};
              }}};
  } else if (selected && !strcmp(selected, "centroid-packed")) {
    cases = {{"centroid-packed", "vs_centroid_packed", "ps_centroid_packed", constant,
              [](float, float, const Context &) { return Pixel{{1375, 1430, 1485, 1540}}; }}};
  } else if (selected && !strcmp(selected, "clip-packed")) {
    cases = {{"clip-packed", "vs_clip_packed", "ps_clip_packed", constant,
              [](float, float, const Context &) { return Pixel{{1375, 1430, 1485, 1540}}; }}};
  } else if (selected && !strcmp(selected, "centroid-sample-mask")) {
    cases = {{"centroid-sample-mask", "vs_centroid_mask", "ps_centroid_mask", constant,
              [](float, float, const Context &) { return Pixel{{90, 100, 110, 120}}; }, {}, 0x1u}};
  } else if (selected && !strcmp(selected, "bad-semantic")) {
    cases = {{"bad-semantic", "vs_wide", "ps_bad_semantic", 0, nullptr}};
  } else if (selected) {
    auto match = std::find_if(cases.begin(), cases.end(), [&](const Case &c) { return !strcmp(selected, c.name); });
    if (match == cases.end()) {
      printf("unknown varying case: %s\n", selected);
      return 2;
    }
    Case one = *match;
    cases.assign(1, one);
  }

  ComPtr<ID3D12Device> device;
  CHECK(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)));
  auto rs = root_signature(device.Get(), {});
  for (auto &c : cases) {
    auto vs = compiler.compile(hlsl, c.vs, "vs", defines), ps = compiler.compile(hlsl, c.ps, "ps", defines);
    if (vs.empty() || ps.empty()) {
      printf("failed: %s HLSL compile (VS=%zu, PS=%zu bytes)\n", c.name, vs.size(), ps.size());
      return 1;
    }
    printf("%s: %s shaders compiled (VS=%zu, PS=%zu bytes)\n", c.name, compiler.dxc ? "DXIL" : "DXBC", vs.size(), ps.size());
    fflush(stdout);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC desc{};
    desc.pRootSignature = rs.Get();
    desc.VS = bytecode(vs);
    desc.PS = bytecode(ps);
    desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    desc.SampleMask = c.sample_mask;
    desc.RasterizerState = {D3D12_FILL_MODE_SOLID, D3D12_CULL_MODE_NONE};
    desc.RasterizerState.DepthClipEnable = TRUE;
    desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.NumRenderTargets = 1;
    desc.RTVFormats[0] = DXGI_FORMAT_R32G32B32A32_FLOAT;
    desc.SampleDesc.Count = 1;
    const HRESULT hr = device->CreateGraphicsPipelineState(&desc, IID_PPV_ARGS(&c.pso));
    if (!c.want || expect_budget_rejection) {
      const HRESULT expected = expect_budget_rejection ? E_FAIL : E_INVALIDARG;
      const bool rejected = hr == expected && !c.pso;
      printf("%s: %s CreateGraphicsPipelineState hr=0x%08lx; no draw; PSO %s\n", c.name,
             rejected ? "expected rejection" : "unexpected result", (unsigned long)hr, c.pso ? "non-null" : "null");
      return rejected ? 0 : 1;
    }
    if (FAILED(hr)) {
      printf("failed: %s CreateGraphicsPipelineState hr=0x%08lx; no draw\n", c.name, (unsigned long)hr);
      return 1;
    }
  }

  // The actual triangle is in slots 0, 2, 4. Treating the first three slots as a triangle gives degenerate coverage.
  const uint16_t indices[] = {0, 3, 1, 3, 2, 3};
  ComPtr<ID3D12Resource> index_buffer;
  D3D12_INDEX_BUFFER_VIEW index_view{};
  const auto indexed_pair = [](const Case &c) { return !strcmp(c.name, "narrow") || !strcmp(c.name, "packed"); };
  if (std::any_of(cases.begin(), cases.end(), indexed_pair)) {
    index_buffer = buffer(device.Get(), D3D12_HEAP_TYPE_UPLOAD, sizeof(indices), D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!index_buffer) {
      printf("failed: create index buffer\n");
      return 1;
    }
    const D3D12_RANGE no_read{0, 0}, written{0, sizeof(indices)};
    void *mapped;
    CHECK(index_buffer->Map(0, &no_read, &mapped));
    memcpy(mapped, indices, sizeof(indices));
    index_buffer->Unmap(0, &written);
    index_view = {index_buffer->GetGPUVirtualAddress(), sizeof(indices), DXGI_FORMAT_R16_UINT};
  }

  const UINT64 row = (size * sizeof(Pixel) + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) &
                     ~(UINT64)(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1);
  ComPtr<ID3D12Resource> target;
  D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
  D3D12_RESOURCE_DESC target_desc{D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, size, size, 1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT,
                                  {1, 0}, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET};
  CHECK(device->CreateCommittedResource(
      &heap, D3D12_HEAP_FLAG_NONE, &target_desc, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&target)
  ));
  auto readback = buffer(device.Get(), D3D12_HEAP_TYPE_READBACK, row * size, D3D12_RESOURCE_STATE_COPY_DEST);
  ComPtr<ID3D12DescriptorHeap> rtvs;
  D3D12_DESCRIPTOR_HEAP_DESC rtv_desc{D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1};
  CHECK(device->CreateDescriptorHeap(&rtv_desc, IID_PPV_ARGS(&rtvs)));
  auto rtv = rtvs->GetCPUDescriptorHandleForHeapStart();
  device->CreateRenderTargetView(target.Get(), nullptr, rtv);

  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> commands;
  D3D12_COMMAND_QUEUE_DESC queue_desc{D3D12_COMMAND_LIST_TYPE_DIRECT};
  CHECK(device->CreateCommandQueue(&queue_desc, IID_PPV_ARGS(&queue)));
  CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
  CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&commands)));
  commands->SetGraphicsRootSignature(rs.Get());
  D3D12_VIEWPORT viewport{0, 0, (float)size, (float)size, 0, 1};
  commands->RSSetViewports(1, &viewport);
  commands->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
  const float clear[] = {-100.f, -100.f, -100.f, -100.f};
  commands->ClearRenderTargetView(rtv, clear, 0, nullptr);
  struct Draw {
    UINT test, left, right;
    bool adjacency;
  };
  std::vector<Draw> draws;
  for (UINT c = 0; c < cases.size(); c++) {
    const UINT count = indexed_pair(cases[c]) ? 2 : 1;
    const UINT width = column / count;
    commands->SetPipelineState(cases[c].pso.Get());
    for (UINT i = 0; i < count; i++) {
      const Draw draw{c, c * column + i * width, c * column + (i + 1) * width, i == 1};
      D3D12_RECT scissor{(LONG)draw.left, 0, (LONG)draw.right, (LONG)size};
      commands->RSSetScissorRects(1, &scissor);
      if (draw.adjacency) {
        commands->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ);
        commands->IASetIndexBuffer(&index_view);
        commands->DrawIndexedInstanced((UINT)std::size(indices), 1, 0, 0, 0);
      } else {
        commands->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        commands->DrawInstanced(3, 1, 0, 0);
      }
      draws.push_back(draw);
    }
  }
  transition(commands.Get(), target.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
  D3D12_TEXTURE_COPY_LOCATION dst{readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT},
      src{target.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
  dst.PlacedFootprint = {0, {DXGI_FORMAT_R32G32B32A32_FLOAT, size, size, 1, (UINT)row}};
  commands->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  CHECK(forget(readback.Get()));
  printf("submitting %zu draw(s)\n", draws.size());
  fflush(stdout);
  CHECK(submit(device.Get(), queue.Get(), commands.Get()));
  uint8_t *pixels;
  CHECK(readback->Map(0, nullptr, (void **)&pixels));

  unsigned failures = 0;
  for (const auto &draw : draws) {
    const auto &c = cases[draw.test];
    const char *path = draw.adjacency ? "indexed-adjacency" : "ordinary";
    unsigned wrong_pixels = 0;
    const UINT total = size * (draw.right - draw.left);
    for (UINT y = 0; y < size; y++)
      for (UINT x = draw.left; x < draw.right; x++) {
        const auto &got = reinterpret_cast<const Pixel *>(pixels + row * y)[x];
        const auto want = c.want(x + 0.5f, y + 0.5f, context);
        bool wrong = false;
        for (UINT i = 0; i < 4; i++)
          wrong |= !(std::fabs(got.v[i] - want.v[i]) <= c.tolerance * std::max(1.f, std::fabs(want.v[i])));
        if ((!y && x == draw.left) || (wrong && wrong_pixels < 2))
          printf("%s %s at %u,%u: %g %g %g %g, want %g %g %g %g\n", c.name, path, x, y, got.v[0], got.v[1],
                 got.v[2], got.v[3], want.v[0], want.v[1], want.v[2], want.v[3]);
        wrong_pixels += wrong;
      }
    printf("%s %s: %u/%u pixels matched\n", c.name, path, total - wrong_pixels, total);
    failures += wrong_pixels;
  }
  const D3D12_RANGE no_write{0, 0};
  readback->Unmap(0, &no_write);
  if (failures) {
    printf("failed: %u wrong pixels\n", failures);
    return 1;
  }
  printf("passed: %zu case(s)\n", cases.size());
  return 0;
}
