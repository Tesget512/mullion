// contract: D3D11 VS->PS interfaces link by register across packed Metal vector slots on non-Apple7 GPUs even when
// scalar varying counts exceed Metal's 32-attribute limit, when PS semantic names differ from VS outputs, when PS reads
// fewer components than VS writes, and when clip distances accompany >32 scalar user varyings.
#include "d3d11_test.hpp"
#include <array>
#include <cmath>
#include <cstring>

static const char hlsl[] = R"hlsl(
float4 corner(uint id) { return float4(id == 1 ? 3 : -1, id == 2 ? -3 : 1, 0, 1); }

struct Many {
  float4 pos : SV_Position;
  float4 t[16] : TEXCOORD0;
};
Many vs_many(uint id : SV_VertexID) {
  Many o;
  o.pos = corner(id);
  [unroll] for (uint i = 0; i < 16; i++)
    o.t[i] = float4(i + 1.0, (i + 1.0) * 0.5, (i + 1.0) * 0.25, 1.0);
  return o;
}
float4 ps_many(Many v) : SV_Target {
  float4 sum = 0;
  [unroll] for (uint i = 0; i < 16; i++)
    sum += v.t[i];
  return sum;
}

struct RenamedIn {
  float4 pos : SV_Position;
  float4 c[16] : COLOR0;
};
float4 ps_renamed(RenamedIn v) : SV_Target {
  float4 sum = 0;
  [unroll] for (uint i = 0; i < 16; i++)
    sum += v.c[i];
  return sum;
}

struct NarrowIn {
  float4 pos : SV_Position;
  float2 t[16] : TEXCOORD0;
};
float4 ps_narrow(NarrowIn v) : SV_Target {
  float2 sum = 0;
  [unroll] for (uint i = 0; i < 16; i++)
    sum += v.t[i];
  return float4(v.t[0], sum);
}

struct Kinds {
  float4 pos : SV_Position;
  nointerpolation float f : F0;
  nointerpolation uint u : U0;
  nointerpolation int s : S0;
  nointerpolation float g : G0;
  float4 extra[14] : TEXCOORD0;
};
Kinds vs_kinds(uint id : SV_VertexID) {
  Kinds o;
  o.pos = corner(id);
  o.f = 3.25f;
  o.u = 0x12345678u;
  o.s = -424242;
  o.g = -7.5f;
  [unroll] for (uint i = 0; i < 14; i++)
    o.extra[i] = float4(1.0, 2.0, 3.0, 4.0);
  return o;
}
float4 ps_kinds(Kinds v) : SV_Target {
  float extra_sum = 0;
  [unroll] for (uint i = 0; i < 14; i++)
    extra_sum += v.extra[i].x + v.extra[i].w;
  return float4(v.f + extra_sum, asfloat(v.u), asfloat(v.s), v.g);
}

struct ClipMany {
  float4 pos : SV_Position;
  float clip : SV_ClipDistance0;
  float4 t[13] : TEXCOORD0;
};
ClipMany vs_clip(uint id : SV_VertexID) {
  ClipMany o;
  o.pos = corner(id);
  o.clip = o.pos.x;
  [unroll] for (uint i = 0; i < 13; i++)
    o.t[i] = float4(0.5, 1.0, 1.5, 2.0);
  return o;
}
float4 ps_clip(ClipMany v) : SV_Target {
  float4 sum = 0;
  [unroll] for (uint i = 0; i < 13; i++)
    sum += v.t[i];
  return sum;
}
)hlsl";

namespace {

std::array<float, 4>
read_pixel(ID3D11Device *device, ID3D11DeviceContext *context, ID3D11Texture2D *tex, UINT x, UINT y) {
  D3D11_TEXTURE2D_DESC td;
  tex->GetDesc(&td);
  td.Usage = D3D11_USAGE_STAGING;
  td.BindFlags = 0;
  td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  ComPtr<ID3D11Texture2D> staging;
  if (FAILED(device->CreateTexture2D(&td, nullptr, &staging)))
    return {};
  context->CopyResource(staging.Get(), tex);
  D3D11_MAPPED_SUBRESOURCE mapped{};
  if (FAILED(context->Map(staging.Get(), 0, D3D11_MAP_READ, 0, &mapped)))
    return {};
  std::array<float, 4> out{};
  memcpy(out.data(), (const char *)mapped.pData + y * mapped.RowPitch + x * 16, 16);
  context->Unmap(staging.Get(), 0);
  return out;
}

bool
near_eq(float a, float b) {
  return std::fabs(a - b) <= 1e-3f;
}

} // namespace

int
main() {
  ComPtr<ID3D11Device> device;
  ComPtr<ID3D11DeviceContext> context;
  const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_0;
  CHECK(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &level, 1, D3D11_SDK_VERSION, &device,
                          nullptr, &context));

  const UINT width = 8, height = 8;
  D3D11_TEXTURE2D_DESC td{width, height, 1, 1, DXGI_FORMAT_R32G32B32A32_FLOAT, {1, 0},
                          D3D11_USAGE_DEFAULT, D3D11_BIND_RENDER_TARGET};
  ComPtr<ID3D11Texture2D> rt;
  ComPtr<ID3D11RenderTargetView> rtv;
  CHECK(device->CreateTexture2D(&td, nullptr, &rt));
  CHECK(device->CreateRenderTargetView(rt.Get(), nullptr, &rtv));

  D3D11_RASTERIZER_DESC rd{D3D11_FILL_SOLID, D3D11_CULL_NONE};
  rd.DepthClipEnable = TRUE;
  ComPtr<ID3D11RasterizerState> rs;
  CHECK(device->CreateRasterizerState(&rd, &rs));

  D3D11_VIEWPORT vp{0.0f, 0.0f, float(width), float(height), 0.0f, 1.0f};
  context->OMSetRenderTargets(1, rtv.GetAddressOf(), nullptr);
  context->RSSetViewports(1, &vp);
  context->RSSetState(rs.Get());
  context->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);

  auto draw_case = [&](const char *vs_entry, const char *ps_entry) -> bool {
    auto vs_blob = compile(hlsl, vs_entry, "vs");
    auto ps_blob = compile(hlsl, ps_entry, "ps");
    if (!expect(vs_blob && ps_blob, "compile %s/%s", vs_entry, ps_entry))
      return false;
    ComPtr<ID3D11VertexShader> vs;
    ComPtr<ID3D11PixelShader> ps;
    if (FAILED(device->CreateVertexShader(vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, &vs)) ||
        FAILED(device->CreatePixelShader(ps_blob->GetBufferPointer(), ps_blob->GetBufferSize(), nullptr, &ps)))
      return expect(false, "create shaders %s/%s", vs_entry, ps_entry);
    const float clear[4] = {0, 0, 0, 0};
    context->ClearRenderTargetView(rtv.Get(), clear);
    context->VSSetShader(vs.Get(), nullptr, 0);
    context->PSSetShader(ps.Get(), nullptr, 0);
    context->Draw(3, 0);
    return true;
  };

  step("many_64: 16 float4 varyings (68 scalar attributes before packing)");
  if (draw_case("vs_many", "ps_many")) {
    auto p = read_pixel(device.Get(), context.Get(), rt.Get(), 4, 4);
    expect(near_eq(p[0], 136.0f) && near_eq(p[1], 68.0f) && near_eq(p[2], 34.0f) && near_eq(p[3], 16.0f),
           "got (%g, %g, %g, %g), want (136, 68, 34, 16)", p[0], p[1], p[2], p[3]);
  }

  step("renamed_semantic: TEXCOORD0..15 linked by register to COLOR0..15");
  if (draw_case("vs_many", "ps_renamed")) {
    auto p = read_pixel(device.Get(), context.Get(), rt.Get(), 4, 4);
    expect(near_eq(p[0], 136.0f) && near_eq(p[1], 68.0f) && near_eq(p[2], 34.0f) && near_eq(p[3], 16.0f),
           "got (%g, %g, %g, %g), want (136, 68, 34, 16)", p[0], p[1], p[2], p[3]);
  }

  step("narrow: PS reads float2 subsets from 16-register VS output");
  if (draw_case("vs_many", "ps_narrow")) {
    auto p = read_pixel(device.Get(), context.Get(), rt.Get(), 4, 4);
    expect(near_eq(p[0], 1.0f) && near_eq(p[1], 0.5f) && near_eq(p[2], 136.0f) && near_eq(p[3], 68.0f),
           "got (%g, %g, %g, %g), want (1, 0.5, 136, 68)", p[0], p[1], p[2], p[3]);
  }

  step("kinds_packed: mixed float/uint/int nointerpolation alongside 14 packed float4 varyings");
  if (draw_case("vs_kinds", "ps_kinds")) {
    auto p = read_pixel(device.Get(), context.Get(), rt.Get(), 4, 4);
    uint32_t u_bits = 0;
    int32_t s_bits = 0;
    memcpy(&u_bits, &p[1], 4);
    memcpy(&s_bits, &p[2], 4);
    expect(near_eq(p[0], 73.25f) && u_bits == 0x12345678u && s_bits == -424242 && near_eq(p[3], -7.5f),
           "got f=%g u=0x%08x s=%d g=%g", p[0], u_bits, s_bits, p[3]);
  }

  step("clip_packed: SV_ClipDistance0 alongside 13 packed float4 varyings");
  if (draw_case("vs_clip", "ps_clip")) {
    auto left = read_pixel(device.Get(), context.Get(), rt.Get(), 1, 4);
    auto right = read_pixel(device.Get(), context.Get(), rt.Get(), 6, 4);
    expect(near_eq(left[0], 0.0f) && near_eq(left[3], 0.0f),
           "clipped left pixel should be 0, got (%g, %g, %g, %g)", left[0], left[1], left[2], left[3]);
    expect(near_eq(right[0], 6.5f) && near_eq(right[1], 13.0f) && near_eq(right[2], 19.5f) && near_eq(right[3], 26.0f),
           "kept right pixel got (%g, %g, %g, %g), want (6.5, 13, 19.5, 26)", right[0], right[1], right[2], right[3]);
  }

  return verdict();
}
