// ucr_texture_bilinear (kernel/scene/texture_sample.h) for CPUs with AVX2 (UCR_CPU_SIMD): the four channels
// at once, and the format looked at once a lookup, not once a texel. The same products and sums in the
// same order, so the same numbers to the bit.
//
// Included by texture_sample.h, whose function it stands in for.
#pragma once

template <uint32_t Format>
ucr_device_inline_fn __m128 ucr_texel_sse(const uint8_t* bytes, const float* srgb, size_t texel)
{
    if (Format == UCR_TEXELS_RGBA32_FLOAT)
        return _mm_loadu_ps(reinterpret_cast<const float*>(bytes + texel * 16));
    if (Format == UCR_TEXELS_RGBA16_FLOAT)
        return _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes + texel * 8)));
    if (Format == UCR_TEXELS_RGBA8)
    {
        int32_t four;
        memcpy(&four, bytes + texel * 4, 4);
        return _mm_div_ps(_mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(four))), _mm_set1_ps(255.0f));
    }
    if (Format == UCR_TEXELS_RGBA8_SRGB)
    {
        const uint8_t* at = bytes + texel * 4;
        return _mm_setr_ps(srgb[at[0]], srgb[at[1]], srgb[at[2]], ucr_texel_byte(at, 3));
    }
    float out[4];
    ucr_texel_fetch(Format, bytes, srgb, 1, int(texel), 0, out);
    return _mm_loadu_ps(out);
}

template <uint32_t Format>
ucr_device_inline_fn __m128 ucr_blend_texels_sse(const uint8_t* bytes, const float* srgb, const size_t* at,
                                                 const float* weights)
{
    __m128 sum = _mm_setzero_ps();
    for (int k = 0; k < 4; ++k)
        sum = _mm_add_ps(sum, _mm_mul_ps(ucr_texel_sse<Format>(bytes, srgb, at[k]), _mm_set1_ps(weights[k])));
    return sum;
}

ucr_device_inline_fn float ucr_floor_sse(float x)
{
    const __m128 v = _mm_set_ss(x);
    return _mm_cvtss_f32(_mm_floor_ss(v, v));
}

template <typename Image>
ucr_device_fn void ucr_texture_bilinear_sse(const Image& image, const float* srgb, int level, float u, float v,
                                            uint32_t edges, float* out)
{
    const int w = image.levelWidth(level), h = image.levelHeight(level);
    const float x = u * float(w) - 0.5f, y = v * float(h) - 0.5f;
    const float floorX = ucr_floor_sse(x), floorY = ucr_floor_sse(y);
    const float fx = x - floorX, fy = y - floorY;
    const int64_t x0 = int64_t(floorX), y0 = int64_t(floorY);
    const size_t left = size_t(ucr_wrap_texel(x0, w, edges)), right = size_t(ucr_wrap_texel(x0 + 1, w, edges));
    const size_t low = size_t(ucr_wrap_texel(y0, h, edges)) * size_t(w);
    const size_t high = size_t(ucr_wrap_texel(y0 + 1, h, edges)) * size_t(w);
    const size_t at[4] = {low + left, low + right, high + left, high + right};
    const float weights[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy};
    const uint8_t* bytes = image.levelTexels(level);
    __m128 sum = _mm_setzero_ps();
#define UCR_BLEND_FORMAT(format) \
    case format: sum = ucr_blend_texels_sse<format>(bytes, srgb, at, weights); break;
    switch (image.texelFormat())
    {
        UCR_BLEND_FORMAT(UCR_TEXELS_R8)
        UCR_BLEND_FORMAT(UCR_TEXELS_R8_SRGB)
        UCR_BLEND_FORMAT(UCR_TEXELS_RG8)
        UCR_BLEND_FORMAT(UCR_TEXELS_RGBA8)
        UCR_BLEND_FORMAT(UCR_TEXELS_RGBA8_SRGB)
        UCR_BLEND_FORMAT(UCR_TEXELS_R16_FLOAT)
        UCR_BLEND_FORMAT(UCR_TEXELS_RG16_FLOAT)
        UCR_BLEND_FORMAT(UCR_TEXELS_RGBA16_FLOAT)
        UCR_BLEND_FORMAT(UCR_TEXELS_RGBA32_FLOAT)
    default: break;
    }
#undef UCR_BLEND_FORMAT
    _mm_storeu_ps(out, sum);
}
