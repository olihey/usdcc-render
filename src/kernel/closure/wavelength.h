// Per-path stochastic RGB wavelength sampling for dispersion and thin-film iridescence.
//
// Each RGB channel draws a wavelength (in nm) from its normalized positive CIE 1931 2-degree
// color-matching sensitivity curve weighted by the CIE D65 illuminant and transformed to linear
// Rec.709 / sRGB. Over many paths this integrates spectral refraction and thin-film interference
// smoothly across the visible spectrum (producing continuous red-orange-yellow-green-cyan-blue-
// violet rainbows and neutral thick thin-films) while preserving exact white balance for
// achromatic light and zero overhead on scenes without dispersion or thin-film via the
// ucr_feature_wavelengths Metal function constant.
//
// Red has two disjoint positive lobes in linear sRGB (the short-wavelength violet lobe around
// 400-459 nm and the main red lobe around 554-699 nm); sampling them via separate inverse-CDF
// tables avoids interpolating across the zero-density green gap between them.
#pragma once

#include "kernel/compat/compat.h"

#if defined(__METAL_VERSION__)
constant bool ucr_feature_wavelengths_fc [[function_constant(16)]];
constant bool ucr_feature_wavelengths =
    is_function_constant_defined(ucr_feature_wavelengths_fc) ? ucr_feature_wavelengths_fc : true;
#define UCR_WAVELENGTH_TABLE static constexpr constant
#else
#ifndef ucr_feature_wavelengths
#define ucr_feature_wavelengths true
#endif
#define UCR_WAVELENGTH_TABLE static constexpr
#endif

// Inverse-CDF lookup tables (wavelength in nm) for u in [0, 1], generated from the positive lobes
// of D65 * CIE1931_2deg -> linear sRGB (Wyman, Sloan & Shirley 2013 analytic CMFs + CIE D65 SPD).
#define UCR_WAVELENGTH_RED_VIOLET_WEIGHT 0.052066f

UCR_WAVELENGTH_TABLE float ucr_wavelength_red_violet_nm[17] = {
    399.66f, 414.37f, 419.70f, 423.88f, 427.60f, 430.96f, 433.79f, 436.17f,
    438.23f, 440.09f, 441.89f, 443.73f, 445.66f, 447.73f, 450.06f, 452.95f,
    459.01f
};

UCR_WAVELENGTH_TABLE float ucr_wavelength_red_main_nm[65] = {
    554.11f, 561.54f, 565.25f, 568.10f, 570.51f, 572.63f, 574.54f, 576.30f,
    577.94f, 579.49f, 580.96f, 582.38f, 583.75f, 585.09f, 586.40f, 587.67f,
    588.93f, 590.16f, 591.37f, 592.55f, 593.71f, 594.84f, 595.96f, 597.06f,
    598.14f, 599.21f, 600.27f, 601.32f, 602.37f, 603.41f, 604.44f, 605.48f,
    606.52f, 607.55f, 608.59f, 609.64f, 610.69f, 611.75f, 612.82f, 613.91f,
    615.01f, 616.13f, 617.27f, 618.43f, 619.62f, 620.84f, 622.09f, 623.39f,
    624.73f, 626.13f, 627.59f, 629.12f, 630.74f, 632.44f, 634.25f, 636.17f,
    638.24f, 640.49f, 643.00f, 645.86f, 649.23f, 653.38f, 658.83f, 667.18f,
    698.54f
};

UCR_WAVELENGTH_TABLE float ucr_wavelength_green_nm[65] = {
    470.15f, 481.94f, 487.73f, 492.13f, 495.73f, 498.80f, 501.51f, 503.94f,
    506.17f, 508.22f, 510.13f, 511.92f, 513.62f, 515.24f, 516.78f, 518.27f,
    519.71f, 521.10f, 522.44f, 523.75f, 525.02f, 526.26f, 527.47f, 528.67f,
    529.85f, 531.01f, 532.18f, 533.34f, 534.50f, 535.66f, 536.82f, 537.98f,
    539.15f, 540.32f, 541.50f, 542.68f, 543.86f, 545.05f, 546.25f, 547.46f,
    548.67f, 549.90f, 551.15f, 552.41f, 553.70f, 555.02f, 556.36f, 557.74f,
    559.15f, 560.61f, 562.11f, 563.66f, 565.27f, 566.95f, 568.70f, 570.55f,
    572.50f, 574.56f, 576.78f, 579.19f, 581.87f, 584.98f, 588.81f, 594.04f,
    605.26f
};

UCR_WAVELENGTH_TABLE float ucr_wavelength_blue_nm[65] = {
    389.09f, 411.73f, 416.98f, 420.23f, 422.70f, 424.76f, 426.56f, 428.19f,
    429.69f, 431.08f, 432.37f, 433.57f, 434.70f, 435.79f, 436.83f, 437.85f,
    438.84f, 439.80f, 440.74f, 441.67f, 442.59f, 443.49f, 444.37f, 445.25f,
    446.12f, 446.98f, 447.83f, 448.67f, 449.51f, 450.34f, 451.17f, 452.00f,
    452.83f, 453.67f, 454.51f, 455.35f, 456.20f, 457.05f, 457.91f, 458.78f,
    459.65f, 460.53f, 461.43f, 462.34f, 463.27f, 464.22f, 465.20f, 466.21f,
    467.25f, 468.33f, 469.45f, 470.63f, 471.86f, 473.17f, 474.55f, 476.04f,
    477.64f, 479.40f, 481.35f, 483.58f, 486.20f, 489.41f, 493.52f, 499.30f,
    512.09f
};

ucr_device_fn float ucr_wavelength_lut_sample(ucr_constant float* table, int bins, float u)
{
    const float x = clamp(u, 0.0f, 0.99999994f) * float(bins);
    const int i = min(int(x), bins - 1);
    const float f = x - float(i);
    return table[i] + (table[i + 1] - table[i]) * f;
}

// Draws three stochastic wavelengths (in nm) for the R, G and B channels from uniform u0, u1, u2 in [0, 1).
ucr_device_fn ucr_float3 ucr_sample_rgb_wavelengths(float u0, float u1, float u2)
{
    float lambdaR;
    if (u0 < UCR_WAVELENGTH_RED_VIOLET_WEIGHT)
        lambdaR = ucr_wavelength_lut_sample(ucr_wavelength_red_violet_nm, 16, u0 / UCR_WAVELENGTH_RED_VIOLET_WEIGHT);
    else
        lambdaR = ucr_wavelength_lut_sample(
            ucr_wavelength_red_main_nm, 64,
            (u0 - UCR_WAVELENGTH_RED_VIOLET_WEIGHT) / (1.0f - UCR_WAVELENGTH_RED_VIOLET_WEIGHT));
    const float lambdaG = ucr_wavelength_lut_sample(ucr_wavelength_green_nm, 64, u1);
    const float lambdaB = ucr_wavelength_lut_sample(ucr_wavelength_blue_nm, 64, u2);
    return ucr_make_float3(lambdaR, lambdaG, lambdaB);
}
