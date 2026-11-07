// Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <tuple>
#include <utility>
#include <vector>
#include "dali/core/format.h"
#include "dali/kernels/imgproc/color_manipulation/color_space_conversion_impl.h"

namespace dali {
namespace kernels {
namespace color {
namespace test {

template <typename T>
constexpr int integer_bits = std::is_integral_v<T>
                           ? sizeof(T) * 8 - std::is_signed_v<T>
                           : 0;  // floating point has 0 integer bits

/**
 * @brief The span of the limited range in the units of T, for a span of `code_span` codes of the
 *        8-bit range (219 for Y, 224 for Cb and Cr)
 *
 * An integer type of n bits uses code_span * 2^(n-8), as in ITU-R BT.601/709/2100 and H.273 (so
 * the limited range of uint16_t is 4096..60160 for Y). Floating point has no such definition and
 * uses code_span / 255 (see the documentation in color_space_conversion_impl.h).
 */
template <typename T>
constexpr double limited_span(double code_span) {
  constexpr int bits = integer_bits<T>;
  if constexpr (!std::is_integral_v<T>)
    return code_span / 255;
  else if constexpr (bits >= 8)
    return code_span * static_cast<double>(1_i64 << (bits - 8));
  else
    return code_span / static_cast<double>(1_i64 << (8 - bits));
}

struct itu_ref {
  template <typename T>
  static constexpr float y_bias() {
    constexpr int bits = integer_bits<T>;
    return bits ? static_cast<float>(1 << (bits - 4)) : 1.0f / 16;
  }

  template <typename Out>
  static constexpr float gray_to_y(float g) {
    return limited_span<Out>(219) * g + y_bias<Out>();
  }

  /**
   * @brief Converts a normalized floating point RGB vector to YCbCr with headroom and footroom
   *
   * The output is scaled to the dynamic range of Out, but it's kept in floating point.
   */
  template <typename Out>
  static constexpr dvec3 rgb_to_ycbcr(dvec3 rgb) {
    double r = rgb[0];
    double g = rgb[1];
    double b = rgb[2];
    double y = 0.299 * r + 0.587 * g + 0.114 * b;
    double cr = (r - y) * (0.5 / (1 - 0.299));  // scale so that R has a weight of 0.5
    double cb = (b - y) * (0.5 / (1 - 0.114));  // scale so that B has a weight of 0.5

    double ybias = 1/16.0;
    double cbias = 0.5;
    if constexpr (std::is_integral_v<Out>) {
      int out_bits = integer_bits<Out>;
      ybias = 1_i64 << (out_bits - 4);
      cbias = 1_i64 << (out_bits - 1);
    }

    return {
      y  * limited_span<Out>(219) + ybias,
      cb * limited_span<Out>(224) + cbias,
      cr * limited_span<Out>(224) + cbias
    };
  }
};

static_assert(itu_ref::y_bias<float>() == 1.0f / 16);
static_assert(itu_ref::y_bias<uint8_t>() == 16);
static_assert(itu_ref::y_bias<uint16_t>() == 4096);
static_assert(itu_ref::y_bias<int8_t>() == 8);
static_assert(itu_ref::y_bias<int16_t>() == 2048);

struct jpeg_ref {
  template <typename T>
  static float y_bias() {
    return 0;
  }

  template <typename Out>
  static constexpr float gray_to_y(float g) {
    double scale = 1;

    if (std::is_integral_v<Out>)
      scale = max_value<Out>();

    return scale * g;
  }

  /**
   * @brief Converts a normalized floating point RGB vector to YCbCr with headroom and footroom
   *
   * The output is scaled to the dynamic range of Out, but it's kept in floating point.
   */
  template <typename Out>
  static constexpr dvec3 rgb_to_ycbcr(dvec3 rgb) {
    double r = rgb[0];
    double g = rgb[1];
    double b = rgb[2];
    double y = 0.299 * r + 0.587 * g + 0.114 * b;
    double cr = (r - y) * (0.5 / (1 - 0.299));  // scale so that R has a weight of 0.5
    double cb = (b - y) * (0.5 / (1 - 0.114));  // scale so that B has a weight of 0.5

    double cbias = 0.5f;
    double scale = 1;
    if constexpr (std::is_integral_v<Out>) {
      int out_bits = integer_bits<Out>;
      cbias = 1_i64 << (out_bits - 1);
      scale = max_value<Out>();
    }


    return {
      y  * scale,
      cb * scale + cbias,
      cr * scale + cbias
    };
  }
};

static_assert(vec3(itu_ref::rgb_to_ycbcr<uint8_t>({0, 0, 0})) == vec3(16, 128, 128));
static_assert(vec3(itu_ref::rgb_to_ycbcr<uint8_t>({1, 1, 1})) == vec3(235, 128, 128));
static_assert(itu_ref::gray_to_y<uint8_t>(0) == 16);
static_assert(itu_ref::gray_to_y<uint8_t>(1) == 235);
static_assert(itu_ref::gray_to_y<float>(0) == 0.0625f);
static_assert(itu_ref::gray_to_y<float>(1) == static_cast<float>(0.0625 + 219.0 / 255));

static_assert(vec3(jpeg_ref::rgb_to_ycbcr<uint8_t>({0, 0, 0})) == vec3(0, 128, 128));
static_assert(vec3(jpeg_ref::rgb_to_ycbcr<uint8_t>({1, 1, 1})) == vec3(255, 128, 128));
static_assert(jpeg_ref::gray_to_y<uint8_t>(0) == 0);
static_assert(jpeg_ref::gray_to_y<uint8_t>(1) == 255);

template <typename Method>
struct RefMethod;

template <>
struct RefMethod<itu_r_bt_601> {
  using type = itu_ref;
};

template <>
struct RefMethod<jpeg> {
  using type = jpeg_ref;
};

template <typename Method>
using ref_method = typename RefMethod<Method>::type;


TEST(ColorSpaceConversionTest, ITU_R_BT601_RGB2YCbCr_u8) {
  using method = itu_r_bt_601;;
  auto rgb_to_y  = [](auto rgb) { return method::rgb_to_y<uint8_t>(rgb); };
  auto rgb_to_cb = [](auto rgb) { return method::rgb_to_cb<uint8_t>(rgb); };
  auto rgb_to_cr = [](auto rgb) { return method::rgb_to_cr<uint8_t>(rgb); };
  EXPECT_EQ(rgb_to_y(u8vec3{0, 0, 0}), 16);
  EXPECT_EQ(rgb_to_y(u8vec3{255, 255, 255}), 235);
  EXPECT_EQ(rgb_to_y(u8vec3{255, 0, 0}), 81);
  EXPECT_EQ(rgb_to_y(u8vec3{0, 255, 0}), 145);
  EXPECT_EQ(rgb_to_y(u8vec3{0, 0, 255}), 41);

  EXPECT_EQ(rgb_to_cb(u8vec3{0, 0, 0}), 128);
  EXPECT_EQ(rgb_to_cr(u8vec3{0, 0, 0}), 128);
  EXPECT_EQ(rgb_to_cb(u8vec3{255, 255, 255}), 128);
  EXPECT_EQ(rgb_to_cr(u8vec3{255, 255, 255}), 128);

  EXPECT_EQ(rgb_to_cb(u8vec3{255,   0,   0}), 90);
  EXPECT_EQ(rgb_to_cr(u8vec3{255,   0,   0}), 240);
  EXPECT_EQ(rgb_to_cb(u8vec3{255, 255,   0}), 16);
  EXPECT_EQ(rgb_to_cr(u8vec3{255, 255,   0}), 146);
  EXPECT_EQ(rgb_to_cb(u8vec3{  0, 255,   0}), 54);
  EXPECT_EQ(rgb_to_cr(u8vec3{  0, 255,   0}), 34);
  EXPECT_EQ(rgb_to_cb(u8vec3{  0, 255, 255}), 166);
  EXPECT_EQ(rgb_to_cr(u8vec3{  0, 255, 255}), 16);
  EXPECT_EQ(rgb_to_cb(u8vec3{  0,   0, 255}), 240);
  EXPECT_EQ(rgb_to_cr(u8vec3{  0,   0, 255}), 110);
  EXPECT_EQ(rgb_to_cb(u8vec3{255,   0, 255}), 202);
  EXPECT_EQ(rgb_to_cr(u8vec3{255,   0, 255}), 222);
}

TEST(ColorSpaceConversionTest, JPEG_RGB2YCbCr_u8) {
  using method = jpeg;;
  auto rgb_to_y  = [](auto rgb) { return method::rgb_to_y<uint8_t>(rgb); };
  auto rgb_to_cb = [](auto rgb) { return method::rgb_to_cb<uint8_t>(rgb); };
  auto rgb_to_cr = [](auto rgb) { return method::rgb_to_cr<uint8_t>(rgb); };
  EXPECT_EQ(rgb_to_y(u8vec3{0, 0, 0}), 0);
  EXPECT_EQ(rgb_to_y(u8vec3{255, 255, 255}), 255);
  EXPECT_EQ(rgb_to_y(u8vec3{255, 0, 0}), 76);
  EXPECT_EQ(rgb_to_y(u8vec3{0, 255, 0}), 150);
  EXPECT_EQ(rgb_to_y(u8vec3{0, 0, 255}), 29);

  EXPECT_EQ(rgb_to_cb(u8vec3{0, 0, 0}), 128);
  EXPECT_EQ(rgb_to_cr(u8vec3{0, 0, 0}), 128);
  EXPECT_EQ(rgb_to_cb(u8vec3{255, 255, 255}), 128);
  EXPECT_EQ(rgb_to_cr(u8vec3{255, 255, 255}), 128);

  EXPECT_EQ(rgb_to_cb(u8vec3{255,   0,   0}), 85);
  EXPECT_EQ(rgb_to_cr(u8vec3{255,   0,   0}), 255);
  EXPECT_EQ(rgb_to_cb(u8vec3{255, 255,   0}), 1);
  EXPECT_EQ(rgb_to_cr(u8vec3{255, 255,   0}), 149);
  EXPECT_EQ(rgb_to_cb(u8vec3{  0, 255,   0}), 44);
  EXPECT_EQ(rgb_to_cr(u8vec3{  0, 255,   0}), 21);
  EXPECT_EQ(rgb_to_cb(u8vec3{  0, 255, 255}), 171);
  EXPECT_EQ(rgb_to_cr(u8vec3{  0, 255, 255}), 1);
  EXPECT_EQ(rgb_to_cb(u8vec3{  0,   0, 255}), 255);
  EXPECT_EQ(rgb_to_cr(u8vec3{  0,   0, 255}), 107);
  EXPECT_EQ(rgb_to_cb(u8vec3{255,   0, 255}), 212);
  EXPECT_EQ(rgb_to_cr(u8vec3{255,   0, 255}), 235);
}

/**
 * @brief The limited range of the integer types wider than 8 bits
 *
 * As in ITU-R BT.601/709/2100 and H.273, the offsets and spans of the 8-bit range (16..235 for Y,
 * 16..240 for Cb and Cr, centered at 128) are scaled by 2^(bits-8), where bits is the number of
 * the bits of the values: 16 for uint16_t and 15 for int16_t. That is not the same as scaling by
 * the maximum value of the type: the white of uint16_t is 235 * 256 = 60160, not 60379.
 */
template <typename Method>
void CheckNBitLimitedRange() {
  // uint16_t: 4096..60160 for Y, 4096..61440 for Cb and Cr, centered at 32768
  EXPECT_EQ((Method::template rgb_to_ycbcr<uint16_t>(u16vec3(0, 0, 0))),
            u16vec3(4096, 32768, 32768));
  EXPECT_EQ((Method::template rgb_to_ycbcr<uint16_t>(u16vec3(65535, 65535, 65535))),
            u16vec3(60160, 32768, 32768));
  EXPECT_EQ((Method::template rgb_to_cb<uint16_t>(u16vec3(0, 0, 65535))), 61440);
  EXPECT_EQ((Method::template rgb_to_cr<uint16_t>(u16vec3(65535, 0, 0))), 61440);
  EXPECT_EQ((Method::template rgb_to_cb<uint16_t>(u16vec3(65535, 65535, 0))), 4096);
  EXPECT_EQ((Method::template rgb_to_cr<uint16_t>(u16vec3(0, 65535, 65535))), 4096);
  EXPECT_EQ((Method::template ycbcr_to_rgb<uint16_t>(u16vec3(60160, 32768, 32768))),
            u16vec3(65535, 65535, 65535));
  EXPECT_EQ((Method::template ycbcr_to_rgb<uint16_t>(u16vec3(4096, 32768, 32768))),
            u16vec3(0, 0, 0));
  EXPECT_EQ(Method::template gray_to_y<uint16_t>(uint16_t(0)), 4096);
  EXPECT_EQ(Method::template gray_to_y<uint16_t>(uint16_t(65535)), 60160);
  EXPECT_EQ(Method::template y_to_gray<uint16_t>(uint16_t(4096)), 0);
  EXPECT_EQ(Method::template y_to_gray<uint16_t>(uint16_t(60160)), 65535);

  // int16_t: 2048..30080 for Y, 2048..30720 for Cb and Cr, centered at 16384
  EXPECT_EQ((Method::template rgb_to_ycbcr<int16_t>(i16vec3(0, 0, 0))),
            i16vec3(2048, 16384, 16384));
  EXPECT_NEAR((Method::template rgb_to_y<int16_t>(i16vec3(32767, 32767, 32767))), 30080, 1);
  EXPECT_NEAR((Method::template rgb_to_cb<int16_t>(i16vec3(0, 0, 32767))), 30720, 1);
  EXPECT_EQ((Method::template ycbcr_to_rgb<int16_t>(i16vec3(30080, 16384, 16384))),
            i16vec3(32767, 32767, 32767));
  EXPECT_EQ(Method::template y_to_gray<int16_t>(int16_t(30080)), 32767);

  // The primaries go back to where they came from
  for (auto rgb : {u16vec3(65535, 0, 0), u16vec3(0, 65535, 0), u16vec3(0, 0, 65535),
                   u16vec3(65535, 65535, 0), u16vec3(0, 65535, 65535), u16vec3(65535, 0, 65535)}) {
    auto back = Method::template ycbcr_to_rgb<uint16_t>(
        Method::template rgb_to_ycbcr<uint16_t>(rgb));
    for (int c = 0; c < 3; c++)
      EXPECT_NEAR(back[c], rgb[c], 2) << "RGB = " << vec3(rgb);
  }

  // 8 bits are the same as before: 16..235 and 16..240
  EXPECT_EQ((Method::template rgb_to_ycbcr<uint8_t>(u8vec3(255, 255, 255))),
            u8vec3(235, 128, 128));
  EXPECT_EQ((Method::template rgb_to_cb<uint8_t>(u8vec3(0, 0, 255))), 240);

  // Floating point is not defined by the recommendations: black is 1/16, the neutral chroma is
  // 1/2 and the span of Y is 219/255
  EXPECT_NEAR((Method::template rgb_to_y<float>(vec3(0, 0, 0))), 0.0625, 1e-6);
  EXPECT_NEAR((Method::template rgb_to_y<float>(vec3(1, 1, 1))), 0.0625 + 219.0 / 255, 1e-6);
  EXPECT_NEAR((Method::template rgb_to_cb<float>(vec3(1, 1, 1))), 0.5, 1e-6);
  EXPECT_NEAR((Method::template rgb_to_cb<float>(vec3(0, 0, 1))), 0.5 + 0.5 * 224.0 / 255, 1e-6);
}

TEST(ColorSpaceConversionTest, ITU_R_BT601_NBitLimitedRange) {
  CheckNBitLimitedRange<itu_r_bt_601>();
}

TEST(ColorSpaceConversionTest, ITU_R_BT709_NBitLimitedRange) {
  CheckNBitLimitedRange<itu_r_bt_709>();
}

template <typename TypeParam>
struct ColorSpaceConversionTypedTest : ::testing::Test {};

using Types = ::testing::Types<
  std::tuple<itu_r_bt_601, uint8_t, uint8_t>,
  std::tuple<itu_r_bt_601, uint8_t, uint16_t>,
  std::tuple<itu_r_bt_601, uint8_t, float>,
  std::tuple<itu_r_bt_601, uint16_t, uint8_t>,
  std::tuple<itu_r_bt_601, uint16_t, uint16_t>,
  std::tuple<itu_r_bt_601, uint16_t, float>,
  std::tuple<itu_r_bt_601, float, uint8_t>,
  std::tuple<itu_r_bt_601, float, uint16_t>,
  std::tuple<itu_r_bt_601, float, float>,
  // signed types (with non-negative values only - see ColorSpaceConversionAnyTypeTest for more)
  std::tuple<itu_r_bt_601, uint8_t, int8_t>,
  std::tuple<itu_r_bt_601, uint8_t, int16_t>,
  std::tuple<itu_r_bt_601, uint8_t, int32_t>,
  std::tuple<itu_r_bt_601, int8_t, int8_t>,
  std::tuple<itu_r_bt_601, int16_t, uint8_t>,
  std::tuple<itu_r_bt_601, int16_t, int16_t>,
  std::tuple<itu_r_bt_601, int16_t, float>,
  std::tuple<itu_r_bt_601, float, int16_t>,
  std::tuple<jpeg, uint8_t, uint8_t>,
  std::tuple<jpeg, uint8_t, uint16_t>,
  std::tuple<jpeg, uint8_t, float>,
  std::tuple<jpeg, uint16_t, uint8_t>,
  std::tuple<jpeg, uint16_t, uint16_t>,
  std::tuple<jpeg, uint16_t, float>,
  std::tuple<jpeg, float, uint8_t>,
  std::tuple<jpeg, float, uint16_t>,
  std::tuple<jpeg, float, float>,
  std::tuple<jpeg, uint8_t, int8_t>,
  std::tuple<jpeg, uint8_t, int16_t>,
  std::tuple<jpeg, uint8_t, int32_t>,
  std::tuple<jpeg, int8_t, int8_t>,
  std::tuple<jpeg, int16_t, uint8_t>,
  std::tuple<jpeg, int16_t, int16_t>,
  std::tuple<jpeg, int16_t, float>,
  std::tuple<jpeg, float, int16_t>
>;

TYPED_TEST_SUITE(ColorSpaceConversionTypedTest, Types);

TYPED_TEST(ColorSpaceConversionTypedTest, RGB_YCbCr_BothWays) {
  using Method = typename std::tuple_element_t<0, TypeParam>;
  using Out = typename std::tuple_element_t<1, TypeParam>;
  using In = typename std::tuple_element_t<2, TypeParam>;

  using ref = ref_method<Method>;

  constexpr int bits = integer_bits<Out>;

  // epsilon for forward conversion (rgb -> ycbcr)
  double eps = std::is_integral_v<Out> ? 0.52 : 1e-3;

  // epsilon for reverse conversion (rgb -> ycbcr - >rgb)
  double reverse_eps = 1e-3;
  if (std::is_integral_v<In> && std::is_integral_v<Out>) {
    // if we have two integers, we may lose precision when the input has more bits than the output
    reverse_eps = std::max(2.0, 2.0 * max_value<In>() / max_value<Out>());
  } else if (std::is_integral_v<In> || std::is_integral_v<Out>) {
    // we must accommodate for an off-by-one error when converting back and forth
    reverse_eps = 1;
  }

  auto make_rgb = [](double r, double g, double b) {
    return vec<3, In>(ConvertSatNorm<In>(r), ConvertSatNorm<In>(g), ConvertSatNorm<In>(b));
  };
  auto make_rgb_norm = [](double r, double g, double b) {
    return dvec<3>(r, g, b);
  };


  auto check = [&](double r, double g, double b) {
    auto rgb = make_rgb(r, g, b);
    // calculate the reference, following the ITU-R procedure (with dynamic range scaling or not)
    auto ref_ycbcr = ref::template rgb_to_ycbcr<Out>(make_rgb_norm(r, g, b));
    // calculate the output using current method
    auto ycbcr = Method::template rgb_to_ycbcr<Out, In>(rgb);
    EXPECT_NEAR(ycbcr[0], ref_ycbcr[0], eps) << "RGB = " << vec3(rgb);
    EXPECT_NEAR(ycbcr[1], ref_ycbcr[1], eps) << "RGB = " << vec3(rgb);
    EXPECT_NEAR(ycbcr[2], ref_ycbcr[2], eps) << "RGB = " << vec3(rgb);

    // go back to RGB - must be close to the original value
    auto reverse_rgb = Method::template ycbcr_to_rgb<In, Out>(ycbcr);
    EXPECT_NEAR(reverse_rgb[0], rgb[0], reverse_eps);
    EXPECT_NEAR(reverse_rgb[1], rgb[1], reverse_eps);
    EXPECT_NEAR(reverse_rgb[2], rgb[2], reverse_eps);
  };

  double h = 1.0 * ConvertNorm<In>(0.5) / ConvertNorm<In>(1.0);

  // black
  check(0.0, 0.0, 0.0);
  // gray
  check(h, h, h);
  // white
  check(1.0, 1.0, 1.0);

  // red
  check(1.0, 0.0, 0.0);
  // green
  check(0.0, 1.0, 0.0);
  // blue
  check(0.0, 0.0, 1.0);

  // yellow
  check(1.0, 1.0, 0.0);
  // cyan
  check(0.0, 1.0, 1.0);
  // magenta
  check(1.0, 0.0, 1.0);

  // some random colors
  std::mt19937_64 rng(12345);
  std::conditional_t<std::is_integral_v<In>,
    std::uniform_int_distribution<int64_t>,
    std::uniform_real_distribution<double>
  > dist(0, std::is_integral_v<In> ? max_value<In>() : 1);
  for (int i = 0; i < 1000; i++) {
    check(ConvertNorm<double>(In(dist(rng))),
          ConvertNorm<double>(In(dist(rng))),
          ConvertNorm<double>(In(dist(rng))));
  }
}

TYPED_TEST(ColorSpaceConversionTypedTest, Gray_Y_BothWays) {
  using Method = typename std::tuple_element_t<0, TypeParam>;
  using Out = typename std::tuple_element_t<1, TypeParam>;
  using In = typename std::tuple_element_t<2, TypeParam>;
  using ref = ref_method<Method>;

  double eps = std::is_integral_v<Out> ? 0.52 : 1e-3;

  double reverse_eps = 1e-3;
  if (std::is_integral_v<In> && std::is_integral_v<Out>) {
    // if we have two integers, we may lose precision when the input has more bits than the output
    reverse_eps = std::max(2.0, 2.0 * max_value<In>() / max_value<Out>());
  } else if (std::is_integral_v<In> || std::is_integral_v<Out>) {
    // we must accommodate for an off-by-one error when converting back and forth
    reverse_eps = 1;
  }

  // some random colors
  std::mt19937_64 rng(12345);
  std::conditional_t<std::is_integral_v<In>,
    std::uniform_int_distribution<In>,
    std::uniform_real_distribution<float>
  > dist(0, std::is_integral_v<In> ? max_value<In>() : 1);
  for (int i = 0; i < 1000; i++) {
    In gray = dist(rng);
    float gray_norm = ConvertNorm<float>(gray);
    Out y = Method::template gray_to_y<Out>(gray);
    float ref_y = ref::template gray_to_y<Out>(gray_norm);
    EXPECT_NEAR(y, ref_y, eps);
    In rev_gray = Method::template y_to_gray<In>(y);
    EXPECT_NEAR(gray, rev_gray, reverse_eps);
  }
}

/////////////////////////////////////////////////////////////////////////////////////////////////
// Arbitrary (signed/unsigned integer, floating point) Input x Output type combinations
//
// The convention verified below is the one documented in color_space_conversion_impl.h:
//  * an integer sample is normalized by the maximum of its type: x = v / max_value<In>()
//  * a floating point sample is used as-is
//  * before the color transform, the normalized RGB or gray input is clamped to [0, 1], whatever
//    the Output type is. A YCbCr input is clamped like that only if Output is not a floating
//    point type (then it's used unclamped).
//    For RGB and GRAY inputs, this makes the color conversion equivalent to
//    ConvertSatNorm<Output>(input) followed by the color transform in Output type (which is what
//    the GPU image decoder path does), but without the intermediate rounding.
//  * the transform itself is the ITU-R BT.601 / JPEG matrix, computed on normalized values and
//    scaled to the dynamic range of Output (see itu_ref and jpeg_ref above).
/////////////////////////////////////////////////////////////////////////////////////////////////

namespace any_ref {

template <typename T>
constexpr double unit() {
  return std::is_integral_v<T> ? static_cast<double>(max_value<T>()) : 1.0;
}

template <typename T>
constexpr double ybias() {  // ITU-R BT.601 footroom, in the units of T
  return std::is_integral_v<T> ? static_cast<double>(1_i64 << (integer_bits<T> - 4)) : 1.0 / 16;
}

template <typename T>
constexpr double cbias() {  // chroma offset, in the units of T
  return std::is_integral_v<T> ? static_cast<double>(1_i64 << (integer_bits<T> - 1)) : 0.5;
}

/**
 * @brief Normalizes a raw RGB or gray sample and clamps it to [0, 1].
 */
template <typename In>
constexpr double norm(In v) {
  double x = std::is_integral_v<In> ? static_cast<double>(v) / max_value<In>()
                                    : static_cast<double>(v);
  return x < 0 ? 0 : x > 1 ? 1 : x;
}

/**
 * @brief Normalizes a raw YCbCr sample and, for an integral `Out`, clamps it to [0, 1].
 */
template <typename Out, typename In>
constexpr double ycc_norm(In v) {
  if (std::is_integral_v<Out>)
    return norm(v);
  return std::is_integral_v<In> ? static_cast<double>(v) / max_value<In>()
                                : static_cast<double>(v);
}

/** @brief Same as norm, but scaled back to the units of In (e.g. for YCbCr inputs with biases) */
template <typename Out, typename In>
constexpr double sat(In v) {
  return ycc_norm<Out>(v) * unit<In>();
}

/** @brief Clamps the (unrounded) reference to the range of Out */
template <typename Out>
constexpr double finish(double v) {
  if (std::is_integral_v<Out>) {
    double lo = min_value<Out>(), hi = max_value<Out>();
    return v < lo ? lo : v > hi ? hi : v;
  }
  return v;
}

// Luma/chroma from normalized RGB, given the luma weights of red and blue (kr, kb)
inline double luma(dvec3 rgb, double kr, double kb) {
  return kr * rgb[0] + (1 - kr - kb) * rgb[1] + kb * rgb[2];
}
inline double chroma_b(dvec3 rgb, double kr, double kb) {
  return (rgb[2] - luma(rgb, kr, kb)) * (0.5 / (1 - kb));
}
inline double chroma_r(dvec3 rgb, double kr, double kb) {
  return (rgb[0] - luma(rgb, kr, kb)) * (0.5 / (1 - kr));
}

// Normalized RGB from normalized luma/chroma (chroma centered at 0)
inline dvec3 rgb_from_ycc(double y, double cb, double cr, double kr, double kb) {
  double r = y + 2 * (1 - kr) * cr;
  double b = y + 2 * (1 - kb) * cb;
  double g = (y - kr * r - kb * b) / (1 - kr - kb);
  return {r, g, b};
}

template <typename Method>
struct method_ref;

// yspan and cspan are the spans of Y and of Cb and Cr in the units of T
template <>
struct method_ref<itu_r_bt_601> {
  static constexpr double kr = 0.299, kb = 0.114;
  template <typename T> static constexpr double yspan() { return limited_span<T>(219); }
  template <typename T> static constexpr double cspan() { return limited_span<T>(224); }
  template <typename T> static constexpr double ybias() { return any_ref::ybias<T>(); }
};

template <>
struct method_ref<itu_r_bt_709> {
  static constexpr double kr = 0.2126, kb = 0.0722;
  template <typename T> static constexpr double yspan() { return limited_span<T>(219); }
  template <typename T> static constexpr double cspan() { return limited_span<T>(224); }
  template <typename T> static constexpr double ybias() { return any_ref::ybias<T>(); }
};

template <>
struct method_ref<jpeg> {
  static constexpr double kr = 0.299, kb = 0.114;
  template <typename T> static constexpr double yspan() { return unit<T>(); }
  template <typename T> static constexpr double cspan() { return unit<T>(); }
  template <typename T> static constexpr double ybias() { return 0; }
};

template <>
struct method_ref<itu_r_bt_709_full_range> {
  static constexpr double kr = 0.2126, kb = 0.0722;
  template <typename T> static constexpr double yspan() { return unit<T>(); }
  template <typename T> static constexpr double cspan() { return unit<T>(); }
  template <typename T> static constexpr double ybias() { return 0; }
};

template <typename Method, typename Out, typename In>
dvec3 rgb_to_ycbcr(vec<3, In> in) {
  using M = method_ref<Method>;
  dvec3 rgb(norm(in[0]), norm(in[1]), norm(in[2]));
  return {
    finish<Out>(luma(rgb, M::kr, M::kb) * M::template yspan<Out>() + M::template ybias<Out>()),
    finish<Out>(chroma_b(rgb, M::kr, M::kb) * M::template cspan<Out>() + cbias<Out>()),
    finish<Out>(chroma_r(rgb, M::kr, M::kb) * M::template cspan<Out>() + cbias<Out>())
  };
}

template <typename Method, typename Out, typename In>
dvec3 ycbcr_to_rgb(vec<3, In> in) {
  using M = method_ref<Method>;
  double y  = (sat<Out>(in[0]) - M::template ybias<In>()) / M::template yspan<In>();
  double cb = (sat<Out>(in[1]) - cbias<In>()) / M::template cspan<In>();
  double cr = (sat<Out>(in[2]) - cbias<In>()) / M::template cspan<In>();
  dvec3 rgb = rgb_from_ycc(y, cb, cr, M::kr, M::kb);
  return {
    finish<Out>(rgb[0] * unit<Out>()),
    finish<Out>(rgb[1] * unit<Out>()),
    finish<Out>(rgb[2] * unit<Out>())
  };
}

template <typename Method, typename Out, typename In>
double gray_to_y(In gray) {
  using M = method_ref<Method>;
  return finish<Out>(norm(gray) * M::template yspan<Out>() + M::template ybias<Out>());
}

template <typename Method, typename Out, typename In>
double y_to_gray(In y) {
  using M = method_ref<Method>;
  double g = (sat<Out>(y) - M::template ybias<In>()) / M::template yspan<In>();
  return finish<Out>(g * unit<Out>());
}

}  // namespace any_ref

// Sanity checks of the reference itself
static_assert(any_ref::norm(int8_t(-128)) == 0);
static_assert(any_ref::norm(int8_t(-1)) == 0);
static_assert(any_ref::norm(int16_t(32767)) == 1);
static_assert(any_ref::norm(1.5f) == 1);
static_assert(any_ref::norm(-0.5f) == 0);
static_assert(any_ref::norm(0.25f) == 0.25);
static_assert(any_ref::ycc_norm<uint8_t>(-0.5f) == 0);
static_assert(any_ref::ycc_norm<float>(-0.5f) == -0.5);
static_assert(any_ref::ycc_norm<float>(int16_t(-32768)) == -32768.0 / 32767);
static_assert(any_ref::ybias<int32_t>() == (1 << 27));
static_assert(any_ref::cbias<uint32_t>() == 2147483648.0);

// detail::clamp_color_input - the input clamping used by the implementation
using detail::clamp_color_input;
// Negative signed integers are clamped to 0
static_assert(clamp_color_input(int8_t(-128)) == 0);
static_assert(clamp_color_input(int8_t(-1)) == 0);
static_assert(clamp_color_input(int8_t(5)) == 5);
static_assert(clamp_color_input(min_value<int32_t>()) == 0);
static_assert(clamp_color_input(int16_t(-32768)) == 0);
static_assert(clamp_color_input(max_value<int32_t>()) == max_value<int32_t>());
// Unsigned inputs are never modified
static_assert(clamp_color_input(uint8_t(0)) == 0);
static_assert(clamp_color_input(uint8_t(255)) == 255);
static_assert(clamp_color_input(uint32_t(0xffffffffu)) == 0xffffffffu);
// Floating point inputs are clamped to [0, 1]
static_assert(clamp_color_input(1.5f) == 1.0f);
static_assert(clamp_color_input(-0.5f) == 0.0f);
static_assert(clamp_color_input(0.25f) == 0.25f);
static_assert(clamp_color_input(-1.5f) == 0.0f);
static_assert(clamp_color_input(2.0) == 1.0);
// YCbCr inputs are clamped the same way for integral outputs...
using detail::clamp_ycbcr_input;
static_assert(clamp_ycbcr_input<uint8_t>(int8_t(-128)) == 0);
static_assert(clamp_ycbcr_input<int16_t>(int8_t(-1)) == 0);
static_assert(clamp_ycbcr_input<uint8_t>(1.5f) == 1.0f);
static_assert(clamp_ycbcr_input<int32_t>(-0.5f) == 0.0f);
// ...but not for floating point outputs
static_assert(clamp_ycbcr_input<float>(int16_t(-32768)) == -32768);
static_assert(clamp_ycbcr_input<float>(-1.5f) == -1.5f);
static_assert(clamp_ycbcr_input<double>(1.5f) == 1.5f);

namespace {

template <typename T>
const char *type_name() {
  if (std::is_same_v<T, uint8_t>) return "uint8";
  if (std::is_same_v<T, int8_t>) return "int8";
  if (std::is_same_v<T, uint16_t>) return "uint16";
  if (std::is_same_v<T, int16_t>) return "int16";
  if (std::is_same_v<T, uint32_t>) return "uint32";
  if (std::is_same_v<T, int32_t>) return "int32";
  if (std::is_same_v<T, float>) return "float";
  return "?";
}

template <typename Method>
const char *method_name() {
  if (std::is_same_v<Method, itu_r_bt_601>) return "itu_r_bt_601";
  if (std::is_same_v<Method, itu_r_bt_709>) return "itu_r_bt_709";
  if (std::is_same_v<Method, itu_r_bt_709_full_range>) return "itu_r_bt_709_full_range";
  return "jpeg";
}

/**
 * @brief Allowed absolute difference between the implementation and the (unrounded) reference.
 *
 * Integral outputs are rounded (0.5); the computations are carried out in single precision, which
 * for 32-bit outputs introduces an error proportional to the dynamic range of the output.
 */
template <typename Out>
double tolerance(double amplification = 1) {
  if (std::is_integral_v<Out>)
    return 0.5 + 1e-3 + amplification * any_ref::unit<Out>() * std::ldexp(1.0, -20);
  else
    return amplification * 2e-6;
}

/**
 * @brief Interesting values for a type: extremes, zero, +/-1 code, and some mid-range values
 */
template <typename T>
std::vector<T> edge_values() {
  if constexpr (std::is_integral_v<T>) {
    std::vector<T> v = {min_value<T>(), T(min_value<T>() + 1), T(0), T(1),
                        T(max_value<T>() / 3), T(max_value<T>() / 2 + 1),
                        T(max_value<T>() - 1), max_value<T>()};
    if (std::is_signed_v<T>) {
      v.push_back(T(-1));
      v.push_back(T(-(max_value<T>() / 3)));
      v.push_back(T(-max_value<T>()));
    }
    return v;
  } else {
    return {-2.0f, -1.0f, -0.5f, 0.0f, 0.25f, 0.5f, 1.0f, 1.5f};
  }
}

/** @brief Uniformly distributed values over the whole range of T ([-2, 2] for floats) */
template <typename T>
std::vector<T> random_values(int n, std::mt19937_64 &rng) {
  std::vector<T> v(n);
  if constexpr (std::is_integral_v<T>) {
    std::uniform_int_distribution<int64_t> dist(min_value<T>(), max_value<T>());
    for (auto &x : v) x = static_cast<T>(dist(rng));
  } else {
    std::uniform_real_distribution<double> dist(-2, 2);
    for (auto &x : v) x = static_cast<T>(dist(rng));
  }
  return v;
}

/** @brief All combinations of the edge values and some random triplets */
template <typename T>
std::vector<vec<3, T>> test_triplets() {
  std::vector<vec<3, T>> out;
  auto e = edge_values<T>();
  for (T a : e)
    for (T b : e)
      for (T c : e)
        out.push_back({a, b, c});
  std::mt19937_64 rng(4321);
  auto r = random_values<T>(3 * 300, rng);
  for (size_t i = 0; i < r.size(); i += 3)
    out.push_back({r[i], r[i + 1], r[i + 2]});
  return out;
}

template <typename T>
std::vector<T> test_scalars() {
  auto v = edge_values<T>();
  std::mt19937_64 rng(1234);
  auto r = random_values<T>(1000, rng);
  v.insert(v.end(), r.begin(), r.end());
  return v;
}

template <typename T>
dvec3 as_dvec(vec<3, T> v) {
  return {static_cast<double>(v[0]), static_cast<double>(v[1]), static_cast<double>(v[2])};
}

using AllTypes = std::tuple<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, float>;

/** @brief Calls f(Method{}, Out{}) for all output types */
template <typename F>
void for_all_outputs(F &&f) {
  std::apply([&](auto... out) { (f(out), ...); }, AllTypes{});
}

/** @brief Calls f(Method{}, Out{}) for all methods and output types */
template <typename F>
void for_all_methods_and_outputs(F &&f) {
  for_all_outputs([&](auto out) { f(itu_r_bt_601{}, out); });
  for_all_outputs([&](auto out) { f(itu_r_bt_709{}, out); });
  for_all_outputs([&](auto out) { f(jpeg{}, out); });
  for_all_outputs([&](auto out) { f(itu_r_bt_709_full_range{}, out); });
}

}  // namespace

template <typename In>
struct ColorSpaceConversionAnyTypeTest : ::testing::Test {};

using AnyInputTypes = ::testing::Types<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t,
                                       float>;
TYPED_TEST_SUITE(ColorSpaceConversionAnyTypeTest, AnyInputTypes);

TYPED_TEST(ColorSpaceConversionAnyTypeTest, RGB_to_YCbCr) {
  using In = TypeParam;
  auto inputs = test_triplets<In>();
  for_all_methods_and_outputs([&](auto method, auto out_type) {
    using Method = decltype(method);
    using Out = decltype(out_type);
    SCOPED_TRACE(make_string(method_name<Method>(), " ", type_name<In>(), " -> ",
                             type_name<Out>()));
    double eps = tolerance<Out>(2);
    for (auto rgb : inputs) {
      dvec3 expected = any_ref::rgb_to_ycbcr<Method, Out>(rgb);
      auto ycbcr = Method::template rgb_to_ycbcr<Out, In>(rgb);
      auto y  = Method::template rgb_to_y<Out, In>(rgb);
      auto cb = Method::template rgb_to_cb<Out, In>(rgb);
      auto cr = Method::template rgb_to_cr<Out, In>(rgb);
      ASSERT_NEAR(ycbcr[0], expected[0], eps) << "RGB = " << as_dvec(rgb);
      ASSERT_NEAR(ycbcr[1], expected[1], eps) << "RGB = " << as_dvec(rgb);
      ASSERT_NEAR(ycbcr[2], expected[2], eps) << "RGB = " << as_dvec(rgb);
      ASSERT_EQ(y, ycbcr[0]) << "RGB = " << as_dvec(rgb);
      ASSERT_EQ(cb, ycbcr[1]) << "RGB = " << as_dvec(rgb);
      ASSERT_EQ(cr, ycbcr[2]) << "RGB = " << as_dvec(rgb);
    }
  });
}

TYPED_TEST(ColorSpaceConversionAnyTypeTest, RGB_to_Gray) {
  using In = TypeParam;
  auto inputs = test_triplets<In>();
  for_all_outputs([&](auto out_type) {
    using Out = decltype(out_type);
    SCOPED_TRACE(make_string(type_name<In>(), " -> ", type_name<Out>()));
    for (auto rgb : inputs) {
      // rgb_to_gray is the JPEG (full range) luma
      double expected = any_ref::rgb_to_ycbcr<jpeg, Out>(rgb)[0];
      ASSERT_NEAR((rgb_to_gray<Out, In>(rgb)), expected, tolerance<Out>(2))
          << "RGB = " << as_dvec(rgb);
    }
  });
}

TYPED_TEST(ColorSpaceConversionAnyTypeTest, YCbCr_to_RGB) {
  using In = TypeParam;
  auto inputs = test_triplets<In>();
  for_all_methods_and_outputs([&](auto method, auto out_type) {
    using Method = decltype(method);
    using Out = decltype(out_type);
    SCOPED_TRACE(make_string(method_name<Method>(), " ", type_name<In>(), " -> ",
                             type_name<Out>()));
    // The inverse matrix has larger coefficients (up to ~2.3 with ITU-R BT.601 scaling)
    double eps = tolerance<Out>(8);
    for (auto ycbcr : inputs) {
      dvec3 expected = any_ref::ycbcr_to_rgb<Method, Out>(ycbcr);
      auto rgb = Method::template ycbcr_to_rgb<Out, In>(ycbcr);
      ASSERT_NEAR(rgb[0], expected[0], eps) << "YCbCr = " << as_dvec(ycbcr);
      ASSERT_NEAR(rgb[1], expected[1], eps) << "YCbCr = " << as_dvec(ycbcr);
      ASSERT_NEAR(rgb[2], expected[2], eps) << "YCbCr = " << as_dvec(ycbcr);
    }
  });
}

TYPED_TEST(ColorSpaceConversionAnyTypeTest, Gray_to_Y) {
  using In = TypeParam;
  auto inputs = test_scalars<In>();
  for_all_methods_and_outputs([&](auto method, auto out_type) {
    using Method = decltype(method);
    using Out = decltype(out_type);
    SCOPED_TRACE(make_string(method_name<Method>(), " ", type_name<In>(), " -> ",
                             type_name<Out>()));
    for (In gray : inputs) {
      double expected = any_ref::gray_to_y<Method, Out>(gray);
      ASSERT_NEAR((Method::template gray_to_y<Out, In>(gray)), expected, tolerance<Out>())
          << "gray = " << static_cast<double>(gray);
    }
  });
}

TYPED_TEST(ColorSpaceConversionAnyTypeTest, Y_to_Gray) {
  using In = TypeParam;
  auto inputs = test_scalars<In>();
  for_all_methods_and_outputs([&](auto method, auto out_type) {
    using Method = decltype(method);
    using Out = decltype(out_type);
    SCOPED_TRACE(make_string(method_name<Method>(), " ", type_name<In>(), " -> ",
                             type_name<Out>()));
    for (In y : inputs) {
      double expected = any_ref::y_to_gray<Method, Out>(y);
      ASSERT_NEAR((Method::template y_to_gray<Out, In>(y)), expected, tolerance<Out>(2))
          << "Y = " << static_cast<double>(y);
    }
  });
}

TYPED_TEST(ColorSpaceConversionAnyTypeTest, Gray_to_YCbCr) {
  using In = TypeParam;
  auto inputs = test_scalars<In>();
  for_all_outputs([&](auto out_type) {
    using Out = decltype(out_type);
    SCOPED_TRACE(make_string(type_name<In>(), " -> ", type_name<Out>()));
    for (In gray : inputs) {
      auto ycbcr = itu_r_bt_601::gray_to_ycbcr<Out, In>(gray);
      double expected_y = any_ref::gray_to_y<itu_r_bt_601, Out>(gray);
      ASSERT_NEAR(ycbcr[0], expected_y, tolerance<Out>()) << "gray = " << double(gray);
      // neutral chroma
      ASSERT_EQ(ycbcr[1], any_ref::cbias<Out>()) << "gray = " << double(gray);
      ASSERT_EQ(ycbcr[2], any_ref::cbias<Out>()) << "gray = " << double(gray);
    }
  });
}

TYPED_TEST(ColorSpaceConversionAnyTypeTest, YCbCr_to_Gray) {
  using In = TypeParam;
  auto inputs = test_triplets<In>();
  for_all_outputs([&](auto out_type) {
    using Out = decltype(out_type);
    SCOPED_TRACE(make_string(type_name<In>(), " -> ", type_name<Out>()));
    for (auto ycbcr : inputs) {
      // Only luma matters
      double expected = any_ref::y_to_gray<itu_r_bt_601, Out>(ycbcr[0]);
      ASSERT_NEAR((itu_r_bt_601::ycbcr_to_gray<Out, In>(ycbcr)), expected, tolerance<Out>(2))
          << "YCbCr = " << as_dvec(ycbcr);
    }
  });
}

/**
 * @brief Converting directly from `In` must be equivalent (up to the intermediate rounding) to
 *        converting to `Out` first with ConvertSatNorm and then running the color conversion
 *        with `Out` as both input and output type.
 *
 * The two-step procedure is what the GPU image decoder does (normalize to the output type first,
 * then convert the color space), so this guarantees consistent CPU and GPU results.
 * It also means that decoding to YCbCr gives the same results as decoding to RGB and then
 * converting the result to YCbCr.
 *
 * This holds for floating point outputs too: ConvertSatNorm<float> doesn't clamp the input, but
 * for RGB and gray inputs the color conversion with `Out` as the input type clamps it, as it does
 * with any other type. YCbCr inputs aren't clamped for a floating point output at all.
 */
TYPED_TEST(ColorSpaceConversionAnyTypeTest, EquivalentToConvertSatNormFirst) {
  using In = TypeParam;
  auto triplets = test_triplets<In>();
  auto scalars = test_scalars<In>();
  for_all_methods_and_outputs([&](auto method, auto out_type) {
    using Method = decltype(method);
    using Out = decltype(out_type);
    {
      SCOPED_TRACE(make_string(method_name<Method>(), " ", type_name<In>(), " -> ",
                               type_name<Out>()));
      auto to_out = [](vec<3, In> v) {
        return vec<3, Out>(ConvertSatNorm<Out>(v[0]), ConvertSatNorm<Out>(v[1]),
                           ConvertSatNorm<Out>(v[2]));
      };
      // The intermediate rounding (up to 0.5) is amplified by the conversion matrix
      double slack = any_ref::unit<Out>() * std::ldexp(1.0, -20);
      double fwd_eps = 1.0 + 1e-3 + 4 * slack;
      // For YCbCr inputs, the luma footroom and chroma offsets are powers of 2 (e.g. 16 and 128
      // for 8 bits, 4096 and 32768 for 16 bits) and the spans are multiples of 2^(bits-8), so
      // their normalized values differ slightly between types, e.g. 128/255 vs 32768/65535. The
      // inverse conversion interprets them in the type of the data (In), while the two-step
      // procedure does so in Out - account for that, with the difference of the normalized Y or
      // chroma of the two interpretations. It's linear in the value, so it's exact for each input.
      using M = any_ref::method_ref<Method>;
      auto ycc_diff = [&](In v, double offset_in, double span_in, double offset_out,
                          double span_out) {
        double x = any_ref::ycc_norm<Out>(v);
        return std::abs((x - offset_in / any_ref::unit<In>()) / (span_in / any_ref::unit<In>()) -
                        (x - offset_out / any_ref::unit<Out>()) /
                            (span_out / any_ref::unit<Out>()));
      };
      auto y_diff = [&](In v) {
        return ycc_diff(v, M::template ybias<In>(), M::template yspan<In>(),
                        M::template ybias<Out>(), M::template yspan<Out>());
      };
      auto c_diff = [&](In v) {
        return ycc_diff(v, any_ref::cbias<In>(), M::template cspan<In>(),
                        any_ref::cbias<Out>(), M::template cspan<Out>());
      };
      for (auto v : triplets) {
        auto direct = Method::template rgb_to_ycbcr<Out, In>(v);
        auto two_step = Method::template rgb_to_ycbcr<Out, Out>(to_out(v));
        for (int c = 0; c < 3; c++)
          ASSERT_NEAR(direct[c], two_step[c], fwd_eps) << "RGB = " << as_dvec(v) << " c=" << c;

        auto direct_rgb = Method::template ycbcr_to_rgb<Out, In>(v);
        auto two_step_rgb = Method::template ycbcr_to_rgb<Out, Out>(to_out(v));
        double inv_eps = 2.5 + 1e-3 + 16 * slack +
                         (y_diff(v[0]) + 2.02 * (c_diff(v[1]) + c_diff(v[2]))) *
                             any_ref::unit<Out>();
        for (int c = 0; c < 3; c++)
          ASSERT_NEAR(direct_rgb[c], two_step_rgb[c], inv_eps)
              << "YCbCr = " << as_dvec(v) << " c=" << c;
      }
      for (In v : scalars) {
        ASSERT_NEAR((Method::template gray_to_y<Out, In>(v)),
                    (Method::template gray_to_y<Out, Out>(ConvertSatNorm<Out>(v))), fwd_eps)
            << "gray = " << static_cast<double>(v);
        // the intermediate rounding (up to 0.5) is amplified by 1 / (the span of Y)
        double y_to_gray_eps = fwd_eps + 0.5 * any_ref::unit<Out>() / M::template yspan<Out>() +
                               y_diff(v) * any_ref::unit<Out>();
        ASSERT_NEAR((Method::template y_to_gray<Out, In>(v)),
                    (Method::template y_to_gray<Out, Out>(ConvertSatNorm<Out>(v))),
                    y_to_gray_eps)
            << "Y = " << static_cast<double>(v);
      }
    }
  });
}

/**
 * @brief Hand-computed reference values for signed and cross-type conversions
 */
TEST(ColorSpaceConversionSignedTest, ITU_R_BT601_RGB2YCbCr_Pinned) {
  using method = itu_r_bt_601;
  // A pixel from a signed int32 TIFF, where the CPU and GPU decoders used to disagree.
  // Normalized: R = 0.98824, G = -0.97255 -> 0 (clamped: not representable in uint8),
  // B = 0.99608; Y = 16 + 219 * (0.299 R + 0.114 B) = 105.58, Cb = 202.21, Cr = 220.54
  i32vec3 px = {2122218880, -2088533504, 2139061888};
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int32_t>(px)), u8vec3(106, 202, 221));

  // Zero is black (not mid-gray) - signed samples are normalized by max_value, not offset-binary
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int8_t>({0, 0, 0})), u8vec3(16, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int16_t>({0, 0, 0})), u8vec3(16, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int32_t>({0, 0, 0})), u8vec3(16, 128, 128));
  // Negative values are below black and saturate to black in an unsigned output
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int8_t>({-128, -128, -128})), u8vec3(16, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int16_t>({-1, -1, -1})), u8vec3(16, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int32_t>({min_value<int32_t>(), -1, -12345})),
            u8vec3(16, 128, 128));
  // max_value is white
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int8_t>({127, 127, 127})), u8vec3(235, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int32_t>(i32vec3(max_value<int32_t>()))),
            u8vec3(235, 128, 128));
  // Pure red, with negative (i.e. clamped to 0) green and blue
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int16_t>({32767, -32768, -100})),
            u8vec3(81, 90, 240));

  // Signed output: negative values are black as well - the signed output types use only their
  // positive half (Y footroom 8 and chroma offset 64 for int8, 2048 and 16384 for int16)
  EXPECT_EQ((method::rgb_to_ycbcr<int8_t, int8_t>({-128, -128, -128})), i8vec3(8, 64, 64));
  EXPECT_EQ((method::rgb_to_ycbcr<int8_t, int8_t>({-1, -1, -1})), i8vec3(8, 64, 64));
  EXPECT_EQ((method::rgb_to_ycbcr<int16_t, int8_t>({-128, -128, -128})),
            i16vec3(2048, 16384, 16384));
  EXPECT_EQ((method::rgb_to_ycbcr<int16_t, int16_t>({32767, -32768, -100})),
            (method::rgb_to_ycbcr<int16_t, int16_t>({32767, 0, 0})));
  // Floating point output: negative values are clamped to 0 as well, so black has Y = 1/16 (the
  // footroom) whether it's given as 0, -1 or min_value<int16_t>().
  EXPECT_NEAR((method::rgb_to_y<float, int16_t>({-32768, -32768, -32768})), 0.0625, 1e-6);
  EXPECT_NEAR((method::rgb_to_y<float, int16_t>({-32767, -32767, -32767})), 0.0625, 1e-6);
  EXPECT_NEAR((method::rgb_to_y<float, int16_t>({0, 0, 0})), 0.0625, 1e-6);
}

TEST(ColorSpaceConversionSignedTest, JPEG_Pinned) {
  using method = jpeg;
  i32vec3 px = {2122218880, -2088533504, 2139061888};
  // Y = 255 * (0.299 * 0.98824 + 0.114 * 0.99608) = 104.30
  // Cb = 128 + 255 * (-0.16874 * 0.98824 + 0.5 * 0.99608) = 212.48
  // Cr = 128 + 255 * (0.5 * 0.98824 - 0.08131 * 0.99608) = 233.35
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int32_t>(px)), u8vec3(104, 212, 233));
  EXPECT_EQ((rgb_to_gray<uint8_t, int32_t>(px)), 104);
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int16_t>({0, 0, 0})), u8vec3(0, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int16_t>({-32768, -1, -32767})), u8vec3(0, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, int16_t>(i16vec3(32767))), u8vec3(255, 128, 128));

  EXPECT_EQ((method::gray_to_y<uint8_t, int16_t>(-1)), 0);
  EXPECT_EQ((method::gray_to_y<uint8_t, int16_t>(32767)), 255);
  EXPECT_EQ((method::y_to_gray<uint8_t, int32_t>(min_value<int32_t>())), 0);
  // Negative values are clamped to 0 for a signed output too
  EXPECT_EQ((method::gray_to_y<int16_t, int8_t>(-128)), 0);
  EXPECT_EQ((method::y_to_gray<int16_t, int8_t>(-128)), 0);
  EXPECT_EQ((method::gray_to_y<int16_t, int8_t>(127)), 32767);
}

TEST(ColorSpaceConversionSignedTest, ITU_R_BT601_Inverse_Pinned) {
  using method = itu_r_bt_601;
  // Negative Y is below the footroom of an unsigned output -> black
  EXPECT_EQ((method::ycbcr_to_rgb<uint8_t, int16_t>({-5000, 16384, 16384})), u8vec3(0, 0, 0));
  // Y at footroom (2048 = 16/256 of the positive range) with neutral chroma is black...
  EXPECT_EQ((method::ycbcr_to_rgb<uint8_t, int16_t>({2048, 16384, 16384})), u8vec3(0, 0, 0));
  // ...and max_value saturates to white
  EXPECT_EQ((method::ycbcr_to_rgb<uint8_t, int16_t>({32767, 16384, 16384})),
            u8vec3(255, 255, 255));
  // Negative chroma is clamped to 0 before the conversion: Cb = Cr = -1 behaves as Cb = Cr = 0,
  // for unsigned and signed outputs
  EXPECT_EQ((method::ycbcr_to_rgb<uint8_t, int16_t>({16384, -1, -1})),
            (method::ycbcr_to_rgb<uint8_t, int16_t>({16384, 0, 0})));
  EXPECT_EQ((method::ycbcr_to_rgb<int16_t, int16_t>({16384, -1000, -1000})),
            (method::ycbcr_to_rgb<int16_t, int16_t>({16384, 0, 0})));
  EXPECT_EQ((method::y_to_gray<uint8_t, int16_t>(-1)), 0);
  EXPECT_EQ((method::y_to_gray<uint8_t, int32_t>(min_value<int32_t>())), 0);
  // gray_to_y: 0 is black (footroom), negative is still black for unsigned output
  EXPECT_EQ((method::gray_to_y<uint8_t, int32_t>(0)), 16);
  EXPECT_EQ((method::gray_to_y<uint8_t, int32_t>(-1000)), 16);
  EXPECT_EQ((method::gray_to_y<uint8_t, int32_t>(max_value<int32_t>())), 235);
  EXPECT_EQ((method::gray_to_ycbcr<uint8_t, int8_t>(-128)), u8vec3(16, 128, 128));
  EXPECT_EQ((method::ycbcr_to_gray<uint8_t, int8_t>({-128, 5, 5})), 0);
}

TEST(ColorSpaceConversionSignedTest, FloatInputSaturation) {
  // Out-of-range floating point input is clamped to [0, 1] before the color conversion, whatever
  // the output type is
  using method = itu_r_bt_601;
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, float>({1.5f, 1.5f, 1.5f})), u8vec3(235, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, float>({-0.5f, -0.5f, -0.5f})), u8vec3(16, 128, 128));
  EXPECT_EQ((method::rgb_to_ycbcr<uint8_t, float>({1.5f, -0.5f, -0.5f})), u8vec3(81, 90, 240));
  EXPECT_NEAR((method::rgb_to_y<float, float>({1.5f, 1.5f, 1.5f})), 0.0625 + 219.0 / 255, 1e-6);
  EXPECT_NEAR((method::rgb_to_y<float, float>({-0.5f, -0.5f, -0.5f})), 0.0625, 1e-6);
  EXPECT_NEAR((method::rgb_to_y<float, float>({1.5f, -0.5f, -0.5f})),
              0.0625 + 0.25678823529, 1e-6);
}


TEST(ColorSpaceConversionSignedTest, ClampColorInputFloat16) {
  // float16 input is compared as float
  EXPECT_EQ(static_cast<float>(clamp_color_input(float16(1.5f))), 1.0f);
  EXPECT_EQ(static_cast<float>(clamp_color_input(float16(-0.5f))), 0.0f);
  EXPECT_EQ(static_cast<float>(clamp_color_input(float16(0.25f))), 0.25f);
  EXPECT_EQ(static_cast<float>(clamp_color_input(float16(-1.5f))), 0.0f);
  EXPECT_EQ(static_cast<float>(clamp_ycbcr_input<uint8_t>(float16(1.5f))), 1.0f);
  EXPECT_EQ(static_cast<float>(clamp_ycbcr_input<float>(float16(1.5f))), 1.5f);
}

TEST(ColorSpaceConversionTest, ITU_R_BT709_RGB2YCbCr_u8) {
  using method = itu_r_bt_709;
  auto rgb_to_ycbcr = [](u8vec3 rgb) { return method::rgb_to_ycbcr<uint8_t>(rgb); };
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(0, 0, 0)), u8vec3(16, 128, 128));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(255, 255, 255)), u8vec3(235, 128, 128));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(255, 0, 0)), u8vec3(63, 102, 240));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(0, 255, 0)), u8vec3(173, 42, 26));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(0, 0, 255)), u8vec3(32, 240, 118));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(255, 255, 0)), u8vec3(219, 16, 138));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(0, 255, 255)), u8vec3(188, 154, 16));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(255, 0, 255)), u8vec3(78, 214, 230));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(255, 128, 0)), u8vec3(141, 59, 189));
}

TEST(ColorSpaceConversionTest, ITU_R_BT709_FullRange_RGB2YCbCr_u8) {
  using method = itu_r_bt_709_full_range;
  auto rgb_to_ycbcr = [](u8vec3 rgb) { return method::rgb_to_ycbcr<uint8_t>(rgb); };
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(0, 0, 0)), u8vec3(0, 128, 128));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(255, 255, 255)), u8vec3(255, 128, 128));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(255, 0, 0)), u8vec3(54, 99, 255));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(0, 255, 0)), u8vec3(182, 30, 12));
  EXPECT_EQ(rgb_to_ycbcr(u8vec3(0, 0, 255)), u8vec3(18, 255, 116));
  // the whole range of Y is used, as in JPEG, but with the BT.709 weights
  EXPECT_EQ(method::ycbcr_to_rgb<uint8_t>(u8vec3(128, 128, 128)), u8vec3(128, 128, 128));
  EXPECT_NE(method::ycbcr_to_rgb<uint8_t>(u8vec3(54, 99, 255)),
            jpeg::ycbcr_to_rgb<uint8_t>(u8vec3(54, 99, 255)));
}

TEST(ColorSpaceConversionTest, ITU_R_BT709_DiffersFromBT601) {
  // Pure red in BT.601 is Y=81, Cb=90, Cr=240; in BT.709 it is Y=63, Cb=102, Cr=240.
  EXPECT_EQ(itu_r_bt_601::rgb_to_ycbcr<uint8_t>(u8vec3(255, 0, 0)), u8vec3(81, 90, 240));
  EXPECT_NE(itu_r_bt_709::rgb_to_ycbcr<uint8_t>(u8vec3(255, 0, 0)),
            itu_r_bt_601::rgb_to_ycbcr<uint8_t>(u8vec3(255, 0, 0)));
  // gray does not depend on the matrix
  for (int g : {0, 1, 100, 128, 254, 255}) {
    EXPECT_EQ((itu_r_bt_709::gray_to_ycbcr<uint8_t, uint8_t>(g)),
              (itu_r_bt_601::gray_to_ycbcr<uint8_t, uint8_t>(g)));
    EXPECT_EQ((itu_r_bt_709::y_to_gray<uint8_t, uint8_t>(g)),
              (itu_r_bt_601::y_to_gray<uint8_t, uint8_t>(g)));
  }
}

TEST(ColorSpaceConversionTest, ITU_R_BT709_YCbCr2RGB_RoundTripOfPrimaries) {
  // RGB -> YCbCr -> RGB gets back the colors up to the quantization of the 8 bit YCbCr.
  for (auto rgb : {u8vec3(255, 0, 0), u8vec3(0, 255, 0), u8vec3(0, 0, 255), u8vec3(255, 255, 0),
                   u8vec3(0, 255, 255), u8vec3(255, 0, 255), u8vec3(255, 128, 0),
                   u8vec3(128, 128, 128)}) {
    auto ycbcr = itu_r_bt_709::rgb_to_ycbcr<uint8_t>(rgb);
    auto back = itu_r_bt_709::ycbcr_to_rgb<uint8_t>(ycbcr);
    for (int c = 0; c < 3; c++)
      EXPECT_NEAR(back[c], rgb[c], 4) << "color " << int(rgb[0]) << " " << int(rgb[1]) << " "
                                      << int(rgb[2]) << ", channel " << c;
    // BT.601 does not get the colors back from BT.709 YCbCr
    auto wrong = itu_r_bt_601::ycbcr_to_rgb<uint8_t>(ycbcr);
    int max_diff = 0;
    for (int c = 0; c < 3; c++)
      max_diff = std::max(max_diff, std::abs(static_cast<int>(wrong[c]) - rgb[c]));
    if (rgb[0] != rgb[1] || rgb[1] != rgb[2]) {
      EXPECT_GT(max_diff, 8) << "color " << int(rgb[0]) << " " << int(rgb[1]) << " " << int(rgb[2]);
    }
  }
}

TEST(ColorSpaceConversionTest, CIELabD65PinnedU8) {
  // Pinned D65 values produced by the analytical implementation. They match OpenCV's float
  // COLOR_RGB2Lab conversion after uint8 mapping; OpenCV's uint8 path differs by at most 1.
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(0, 0, 0))), u8vec3(0, 128, 128));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(255, 255, 255))), u8vec3(255, 128, 128));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(255, 0, 0))), u8vec3(136, 208, 195));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(0, 255, 0))), u8vec3(224, 42, 211));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(0, 0, 255))), u8vec3(82, 207, 20));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(255, 255, 0))), u8vec3(248, 106, 222));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(0, 255, 255))), u8vec3(232, 80, 114));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(255, 0, 255))), u8vec3(154, 226, 67));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(128, 128, 128))), u8vec3(137, 128, 128));
}

TEST(ColorSpaceConversionTest, CIELabD50PinnedU8) {
  // Reference values for the Bradford-adapted D50 sRGB-to-Lab transform.
  EXPECT_EQ((cielab_d50::rgb_to_lab<uint8_t>(u8vec3(0, 0, 0))), u8vec3(0, 128, 128));
  EXPECT_EQ((cielab_d50::rgb_to_lab<uint8_t>(u8vec3(255, 255, 255))), u8vec3(255, 128, 128));
  EXPECT_EQ((cielab_d50::rgb_to_lab<uint8_t>(u8vec3(255, 0, 0))), u8vec3(138, 209, 198));
  EXPECT_EQ((cielab_d50::rgb_to_lab<uint8_t>(u8vec3(0, 255, 0))), u8vec3(224, 49, 209));
  EXPECT_EQ((cielab_d50::rgb_to_lab<uint8_t>(u8vec3(0, 0, 255))), u8vec3(75, 196, 16));
  EXPECT_EQ((cielab_d50::rgb_to_lab<uint8_t>(u8vec3(128, 128, 128))), u8vec3(137, 128, 128));

  // Verify D50 and D65 differ on chromatic primaries
  EXPECT_NE((cielab_d50::rgb_to_lab<uint8_t>(u8vec3(0, 0, 255))),
            (cielab_d65::rgb_to_lab<uint8_t>(u8vec3(0, 0, 255))));
}

TEST(ColorSpaceConversionTest, CIELabD65ToRGBPinnedU8) {
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(136, 208, 195))), u8vec3(255, 2, 1));
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(224, 42, 211))), u8vec3(7, 255, 4));
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(82, 207, 20))), u8vec3(0, 1, 255));
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(248, 106, 222))), u8vec3(254, 255, 8));
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(232, 80, 114))), u8vec3(4, 255, 254));
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(154, 226, 67))), u8vec3(255, 5, 255));
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(137, 128, 128))), u8vec3(128, 128, 128));
}

TEST(ColorSpaceConversionTest, CIELabNearBlackPinnedU8) {
  // Near-black colors exercise the linear segments of the sRGB transfer functions and of the
  // CIELAB f(t) and its inverse.
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(5, 5, 5))), u8vec3(3, 128, 128));
  EXPECT_EQ((cielab_d65::rgb_to_lab<uint8_t>(u8vec3(10, 0, 0))), u8vec3(1, 131, 129));
  EXPECT_EQ((cielab_d50::rgb_to_lab<uint8_t>(u8vec3(0, 0, 10))), u8vec3(0, 129, 124));
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(3, 128, 128))), u8vec3(4, 4, 4));
  EXPECT_EQ((cielab_d65::lab_to_rgb<uint8_t>(u8vec3(16, 128, 128))), u8vec3(20, 20, 20));
  EXPECT_EQ((cielab_d50::lab_to_rgb<uint8_t>(u8vec3(2, 131, 129))), u8vec3(11, 0, 1));
}

TEST(ColorSpaceConversionTest, CIELabRoundTripU8) {
  for (auto rgb : {u8vec3(0, 0, 0), u8vec3(255, 255, 255), u8vec3(255, 0, 0),
                   u8vec3(0, 255, 0), u8vec3(0, 0, 255), u8vec3(255, 255, 0),
                   u8vec3(0, 255, 255), u8vec3(255, 0, 255), u8vec3(128, 128, 128)}) {
    auto lab_d65 = cielab_d65::rgb_to_lab<uint8_t>(rgb);
    auto back_d65 = cielab_d65::lab_to_rgb<uint8_t>(lab_d65);
    auto lab_d50 = cielab_d50::rgb_to_lab<uint8_t>(rgb);
    auto back_d50 = cielab_d50::lab_to_rgb<uint8_t>(lab_d50);

    for (int c = 0; c < 3; c++) {
      EXPECT_NEAR(back_d65[c], rgb[c], 12);
      EXPECT_NEAR(back_d50[c], rgb[c], 12);
    }
  }
}

}  // namespace test
}  // namespace color
}  // namespace kernels
}  // namespace dali
