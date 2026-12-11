// Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "dali/test/device_test.h"
#include "dali/core/float16.h"
#include "dali/core/geom/vec.h"

namespace dali {

template <int N, typename T>
inline __device__ DeviceString dev_to_string(const vec<N, T> &v) {
  DeviceString str;
  for (int i = 0; i < N; i++) {
    if (i) str += ", ";
    str += dev_to_string(v[i]);
  }
  return str;
}

static_assert(sizeof(vec<1, float>)   == 1*sizeof(float),   "Invalid size for a vector");
static_assert(sizeof(vec<2, int16_t>) == 2*sizeof(int16_t), "Invalid size for a vector");
static_assert(sizeof(vec<2, float>)   == 2*sizeof(float),   "Invalid size for a vector");
static_assert(sizeof(vec<3, char>)    == 3*sizeof(char),    "Invalid size for a vector");
static_assert(sizeof(vec<4, float>)   == 4*sizeof(float),   "Invalid size for a vector");
static_assert(sizeof(vec<5, float>)   == 5*sizeof(float),   "Invalid size for a vector");

TEST(Vec, BraceConstruct) {
  vec<1> v1 = {};
  EXPECT_EQ(v1.x, 0) << "vec should be zero-initialized by default";
  vec<2> v2 = {};
  EXPECT_EQ(v2.x, 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v2.x, 0) << "vec should be zero-initialized by default";
  vec<3> v3 = {};
  EXPECT_EQ(v3.x, 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v3.y, 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v3.z, 0) << "vec should be zero-initialized by default";
  vec<4> v4 = {};
  EXPECT_EQ(v4[0], 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v4[1], 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v4[2], 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v4[3], 0) << "vec should be zero-initialized by default";
  vec<5> v5 = {};
  EXPECT_EQ(v5[0], 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v5[1], 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v5[2], 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v5[3], 0) << "vec should be zero-initialized by default";
  EXPECT_EQ(v5[4], 0) << "vec should be zero-initialized by default";
}

TEST(Vec, FieldConstruct) {
  vec<1> v1 = { 1 };
  EXPECT_EQ(v1.x, 1);
  EXPECT_EQ(v1[0], 1);
  vec<2> v2 = { 1, 2 };
  EXPECT_EQ(v2.x, 1);
  EXPECT_EQ(v2.y, 2);
  EXPECT_EQ(v2[0], 1);
  EXPECT_EQ(v2[1], 2);
  vec<3> v3 = { 1, 2, 3 };
  EXPECT_EQ(v3.x, 1);
  EXPECT_EQ(v3.y, 2);
  EXPECT_EQ(v3.z, 3);
  EXPECT_EQ(v3[2], 3);
  vec<4> v4 = { 1, 2, 3, 4 };
  EXPECT_EQ(v4.x, 1);
  EXPECT_EQ(v4.y, 2);
  EXPECT_EQ(v4.z, 3);
  EXPECT_EQ(v4.w, 4);
  EXPECT_EQ(v4[0], 1);
  EXPECT_EQ(v4[1], 2);
  EXPECT_EQ(v4[2], 3);
  EXPECT_EQ(v4[3], 4);
  vec<5> v5 = { 1, 2, 3, 4, 5 };
  EXPECT_EQ(v5[0], 1);
  EXPECT_EQ(v5[1], 2);
  EXPECT_EQ(v5[2], 3);
  EXPECT_EQ(v5[3], 4);
  EXPECT_EQ(v5[4], 5);
}

TEST(Vec, Equality) {
  vec<3> a = { 1, 2, 3 };
  vec<3, int> b = { 1, 2, 3 };
  vec<3> c = { 1, 2, 4 };
  EXPECT_TRUE(a == b);
  EXPECT_FALSE(a == c);
  EXPECT_FALSE(a != b);
  EXPECT_TRUE(a != c);
}

TEST(Vec, Op) {
  vec<3> a = { 1, 2, 3 }, b = { 4, 5, 6 };
  EXPECT_EQ(a+b, (vec<3>{5, 7, 9}));
  EXPECT_EQ(a-b, (vec<3>{-3, -3, -3}));
  EXPECT_EQ(a*b, (vec<3>{4, 10, 18}));
  b = { 3, 2, 1 };
  EXPECT_EQ((a<b), (vec<3, bool>(true, false, false)));
  EXPECT_EQ((b<a), (vec<3, bool>(false, false, true)));
}

DEVICE_TEST(Dev_Vec, Op, 1, 1) {
  vec<3> a = { 1, 2, 3 }, b = { 4, 5, 6 };
  DEV_EXPECT_EQ(a+b, (vec<3>{5, 7, 9}));
  DEV_EXPECT_EQ(a-b, (vec<3>{-3, -3, -3}));
  DEV_EXPECT_EQ(a*b, (vec<3>{4, 10, 18}));
  b = { 3, 2, 1 };
  DEV_EXPECT_EQ((a<b), (vec<3, bool>(true, false, false)));
  DEV_EXPECT_EQ((b<a), (vec<3, bool>(false, false, true)));
}

TEST(Vec, Cast) {
  vec<4> a = { 1.2f, 2.4f, 3.4f, -5.3f };
  EXPECT_EQ(a.cast<int>(), cast<int>(a));
  EXPECT_EQ(a.cast<int>(), (vec<4, int>(1, 2, 3, -5)));
}

TEST(Vec, Convert) {
  vec4 a = { 1.2f, 2.4f, 3.4f, -5.3f };
  EXPECT_EQ(ivec4(a), (vec<4, int>(1, 2, 3, -5)));
}

TEST(Vec, Iteration) {
  const int N = 3;
  vec<N> v;
  EXPECT_EQ(dali::size(v), N);
  for (int i = 0; i < N; i++)
    v[i] = i + 5;
  for (auto &x : v) {
    auto ofs = &x - &v[0];
    ASSERT_TRUE(ofs >= 0 && ofs < static_cast<ptrdiff_t>(N));
    x++;
  }

  for (int i = 0; i < N; i++)
    EXPECT_EQ(v[i], i + 6);
}

TEST(Vec, Dot) {
  vec<3> a = { 1, 10, 100 }, b = { 2, 3, 4 };
  EXPECT_EQ(dot(a, b), 432);
}

TEST(Vec, Length) {
  vec2 v = { 3, 4 };
  EXPECT_EQ(v.length_square(), 25);
  EXPECT_EQ(v.length(), 5.0f);
}

using f16vec2 = vec<2, float16>;

// Checked in both host and device compilation.
static_assert(std::is_same_v<decltype(vec2().length()), float>);
static_assert(std::is_same_v<decltype(f16vec2().length()), float16>);
static_assert(std::is_same_v<decltype(vec2().length<double>()), double>);
static_assert(std::is_same_v<decltype(dvec2().length()), double>);
static_assert(std::is_same_v<decltype(ivec2().length()), double>);
static_assert(std::is_same_v<decltype(i64vec2().length()), double>);
static_assert(std::is_same_v<decltype(i16vec2().length_square()), int64_t>);
static_assert(std::is_same_v<decltype(u16vec2().length_square()), uint64_t>);
static_assert(std::is_same_v<decltype(ivec2().length_square()), int64_t>);
static_assert(std::is_same_v<decltype(uvec2().length_square()), uint64_t>);
static_assert(std::is_same_v<decltype(i64vec2().length_square()), double>);
static_assert(std::is_same_v<decltype(u64vec2().length_square()), double>);
static_assert(std::is_same_v<decltype(ivec2().length_square<double>()), double>);
static_assert(std::is_same_v<decltype(i8vec2().length()), double>);
static_assert(std::is_same_v<decltype(u16vec2().length()), double>);
static_assert(std::is_same_v<decltype(uvec2().length()), double>);
static_assert(std::is_same_v<decltype(u64vec2().length()), double>);
static_assert(std::is_same_v<decltype(ivec2().length<float>()), float>);

TEST(Vec, LengthPrecision) {
  // these would overflow, underflow or lose precision in single precision
  EXPECT_EQ(dvec2(1e20, 0).length(), 1e20);
  EXPECT_EQ(dvec2(1e-20, 0).length(), 1e-20);
  EXPECT_EQ(dvec2(1 + 1e-12, 0).length(), 1 + 1e-12);
  EXPECT_EQ(ivec2(3, 4).length(), 5.0);
  EXPECT_EQ(i64vec2(16777217, 0).length(), 16777217.0);
  EXPECT_EQ(vec2(1, 1).length<double>(), 1.4142135623730951);
  // the components are exact in float, but their squares aren't - they must be squared in double
  EXPECT_EQ(vec2(15000003, 20000004).length<double>(), 25000005.0);
  EXPECT_EQ(f16vec2(3, 4).length(), 5.0f);
  // these would overflow in 32-bit arithmetic
  EXPECT_EQ(i16vec2(-32768, -32768).length_square(), 2147483648);
  EXPECT_EQ(u16vec2(65535, 65535).length_square(), 8589672450u);
  EXPECT_EQ(ivec2(30000, 40000).length(), 50000.0);
  EXPECT_EQ(uvec2(60000, 80000).length(), 100000.0);
}

DEVICE_TEST(Dev_Vec, LengthPrecision, 1, 1) {
  DEV_EXPECT_EQ(vec2(3, 4).length(), 5.0f);
  // these would overflow, underflow or lose precision in single precision
  DEV_EXPECT_EQ(dvec2(1e20, 0).length(), 1e20);
  DEV_EXPECT_EQ(dvec2(1e-20, 0).length(), 1e-20);
  DEV_EXPECT_EQ(dvec2(1 + 1e-12, 0).length(), 1 + 1e-12);
  DEV_EXPECT_EQ(ivec2(3, 4).length(), 5.0);
  DEV_EXPECT_EQ(i64vec2(16777217, 0).length(), 16777217.0);
  DEV_EXPECT_EQ(vec2(1, 1).length<double>(), 1.4142135623730951);
  // the components are exact in float, but their squares aren't - they must be squared in double
  DEV_EXPECT_EQ(vec2(15000003, 20000004).length<double>(), 25000005.0);
  DEV_EXPECT_EQ(f16vec2(3, 4).length(), 5.0f);
  // these would overflow in 32-bit arithmetic
  DEV_EXPECT_EQ(i16vec2(-32768, -32768).length_square(), 2147483648);
  DEV_EXPECT_EQ(u16vec2(65535, 65535).length_square(), 8589672450u);
  DEV_EXPECT_EQ(ivec2(30000, 40000).length(), 50000.0);
  DEV_EXPECT_EQ(uvec2(60000, 80000).length(), 100000.0);
}

// The expected values below are exact - the inputs are chosen so that the squares, their sums
// and the square roots are representable in the floating point type used for computation.
TEST(Vec, LengthIntOverflow) {
  // 8-bit: the squares don't fit in the element type
  EXPECT_EQ(i8vec4(INT8_MIN).length(), 256.0);
  EXPECT_EQ(u8vec4(UINT8_MAX).length(), 510.0);
  // 16-bit: the sum of squares doesn't fit in 32 bits
  EXPECT_EQ(i16vec16(INT16_MIN).length(), 0x1p17);
  EXPECT_EQ(u16vec16(UINT16_MAX).length(), 262140.0);
  EXPECT_EQ(i16vec16(INT16_MIN).length<float>(), 0x1p17f);
  // 32-bit: the squares fit in 64 bits, but their sum doesn't
  EXPECT_EQ(ivec2(INT32_MIN, INT32_MIN).length(), 1.4142135623730951 * 0x1p31);
  EXPECT_EQ(ivec4(INT32_MIN).length(), 0x1p32);
  EXPECT_EQ(ivec16(INT32_MIN).length(), 0x1p33);
  EXPECT_EQ(ivec4(700000000, 1400000000, 1750000000, 2100000000).length(), 3150000000.0);
  EXPECT_EQ(uvec2(3000000000u, 4000000000u).length(), 5000000000.0);
  EXPECT_EQ(uvec4(UINT32_MAX).length(), 8589934590.0);
  EXPECT_EQ(ivec4(INT32_MIN).length<float>(), 0x1p32f);
  EXPECT_EQ(uvec2(3000000000u, 4000000000u).length<float>(), 5000000000.0f);
  // 64-bit: the squares don't fit in 64 bits
  EXPECT_EQ(i64vec2(3000000000, 4000000000).length(), 5000000000.0);
  EXPECT_EQ(i64vec2(INT64_MIN, INT64_MIN).length(), 1.4142135623730951 * 0x1p63);
  EXPECT_EQ(i64vec4(INT64_MIN).length(), 0x1p64);
  EXPECT_EQ(u64vec2(6000000000u, 8000000000u).length(), 10000000000.0);
  EXPECT_EQ(u64vec4(UINT64_MAX).length(), 0x1p65);
  EXPECT_EQ(i64vec2(3000000000, 4000000000).length<float>(), 5000000000.0f);
  EXPECT_EQ(i64vec2(INT64_MIN, 0).length<float>(), 0x1p63f);
}

TEST(Vec, LengthSquareIntOverflow) {
  // A wider accumulator can be requested explicitly
  EXPECT_EQ(ivec2(INT32_MIN, INT32_MIN).length_square<uint64_t>(), 9223372036854775808u);
  EXPECT_EQ(ivec4(INT32_MIN).length_square<double>(), 0x1p64);
  EXPECT_EQ(uvec2(3000000000u, 4000000000u).length_square<double>(), 2.5e19);
  // 64-bit integers are squared in double precision by default
  EXPECT_EQ(i64vec2(3000000000, 4000000000).length_square(), 2.5e19);
  EXPECT_EQ(i64vec4(INT64_MIN).length_square(), 0x1p128);
  EXPECT_EQ(u64vec4(UINT64_MAX).length_square(), 0x1p130);
}

DEVICE_TEST(Dev_Vec, LengthIntOverflow, 1, 1) {
  // 8-bit: the squares don't fit in the element type
  DEV_EXPECT_EQ(i8vec4(INT8_MIN).length(), 256.0);
  DEV_EXPECT_EQ(u8vec4(UINT8_MAX).length(), 510.0);
  // 16-bit: the sum of squares doesn't fit in 32 bits
  DEV_EXPECT_EQ(i16vec16(INT16_MIN).length(), 0x1p17);
  DEV_EXPECT_EQ(u16vec16(UINT16_MAX).length(), 262140.0);
  DEV_EXPECT_EQ(i16vec16(INT16_MIN).length<float>(), 0x1p17f);
  // 32-bit: the squares fit in 64 bits, but their sum doesn't
  DEV_EXPECT_EQ(ivec2(INT32_MIN, INT32_MIN).length(), 1.4142135623730951 * 0x1p31);
  DEV_EXPECT_EQ(ivec4(INT32_MIN).length(), 0x1p32);
  DEV_EXPECT_EQ(ivec16(INT32_MIN).length(), 0x1p33);
  DEV_EXPECT_EQ(ivec4(700000000, 1400000000, 1750000000, 2100000000).length(), 3150000000.0);
  DEV_EXPECT_EQ(uvec2(3000000000u, 4000000000u).length(), 5000000000.0);
  DEV_EXPECT_EQ(uvec4(UINT32_MAX).length(), 8589934590.0);
  DEV_EXPECT_EQ(ivec4(INT32_MIN).length<float>(), 0x1p32f);
  DEV_EXPECT_EQ(uvec2(3000000000u, 4000000000u).length<float>(), 5000000000.0f);
  // 64-bit: the squares don't fit in 64 bits
  DEV_EXPECT_EQ(i64vec2(3000000000, 4000000000).length(), 5000000000.0);
  DEV_EXPECT_EQ(i64vec2(INT64_MIN, INT64_MIN).length(), 1.4142135623730951 * 0x1p63);
  DEV_EXPECT_EQ(i64vec4(INT64_MIN).length(), 0x1p64);
  DEV_EXPECT_EQ(u64vec2(6000000000u, 8000000000u).length(), 10000000000.0);
  DEV_EXPECT_EQ(u64vec4(UINT64_MAX).length(), 0x1p65);
  DEV_EXPECT_EQ(i64vec2(3000000000, 4000000000).length<float>(), 5000000000.0f);
  DEV_EXPECT_EQ(i64vec2(INT64_MIN, 0).length<float>(), 0x1p63f);
}

DEVICE_TEST(Dev_Vec, LengthSquareIntOverflow, 1, 1) {
  // A wider accumulator can be requested explicitly
  DEV_EXPECT_EQ(ivec2(INT32_MIN, INT32_MIN).length_square<uint64_t>(), 9223372036854775808u);
  DEV_EXPECT_EQ(ivec4(INT32_MIN).length_square<double>(), 0x1p64);
  DEV_EXPECT_EQ(uvec2(3000000000u, 4000000000u).length_square<double>(), 2.5e19);
  // 64-bit integers are squared in double precision by default
  DEV_EXPECT_EQ(i64vec2(3000000000, 4000000000).length_square(), 2.5e19);
  DEV_EXPECT_EQ(i64vec4(INT64_MIN).length_square(), 0x1p128);
  DEV_EXPECT_EQ(u64vec4(UINT64_MAX).length_square(), 0x1p130);
}

TEST(Vec, Normalized) {
  vec2 v = { 1, 2 };
  v = v.normalized();
  EXPECT_NEAR(v.x / v.y, 0.5f, 1e-7f);
  EXPECT_NEAR(v.length(), 1.0f, 1e-6f);
}

TEST(Vec, Func) {
  vec3 in = { -0.6f, 0.1f, 1.7f };
  vec3 a = floor(in);
  vec3 b = ceil(in);
  vec3 c = clamp(in, vec3(0, 0, 0), vec3(1, 1, 1));
  ivec3 d = floor_int(in);
  ivec3 e = ceil_int(in);
  ivec3 f = round_int(in);
  EXPECT_EQ(a, vec3(-1, 0, 1));
  EXPECT_EQ(b, vec3(0, 1, 2));
  EXPECT_EQ(c, vec3(0, 0.1f, 1.0f));
  EXPECT_EQ(d, ivec3(-1, 0, 1));
  EXPECT_EQ(e, ivec3(0, 1, 2));
  EXPECT_EQ(f, ivec3(-1, 0, 2));
}

TEST(Vec, DivCeil) {
  ivec3 a = {3, 5, 6};
  ivec3 b = {2, 2, 2};
  auto a_b = div_ceil(a, b);
  ivec3 a_b_expected = {2, 3, 3};
  EXPECT_EQ(a_b, a_b_expected);

  ivec3 c = {3, 5, 6};
  uvec3 d = {2, 2, 2};
  auto c_d = div_ceil(c, d);
  ivec3 c_d_expected = {2, 3, 3};
  EXPECT_EQ(c_d, c_d_expected);
}

DEVICE_TEST(Dev_Vec, DivCeil, 1, 1) {
  ivec3 a = {3, 5, 6};
  ivec3 b = {2, 2, 2};
  auto a_b = div_ceil(a, b);
  ivec3 a_b_expected = {2, 3, 3};
  DEV_EXPECT_EQ(a_b, a_b_expected);

  ivec3 c = {3, 5, 6};
  uvec3 d = {2, 2, 2};
  auto c_d = div_ceil(c, d);
  ivec3 c_d_expected = {2, 3, 3};
  DEV_EXPECT_EQ(c_d, c_d_expected);
}

DEVICE_TEST(Dev_Vec, Func, 1, 1) {
  vec3 in = { -0.6f, 0.1f, 1.7f };
  vec3 a = floor(in);
  vec3 b = ceil(in);
  vec3 c = clamp(in, vec3(0, 0, 0), vec3(1, 1, 1));
  ivec3 d = floor_int(in);
  ivec3 e = ceil_int(in);
  ivec3 f = round_int(in);
  DEV_EXPECT_EQ(a, vec3(-1, 0, 1));
  DEV_EXPECT_EQ(b, vec3(0, 1, 2));
  DEV_EXPECT_EQ(c, vec3(0, 0.1f, 1.0f));
  DEV_EXPECT_EQ(d, ivec3(-1, 0, 1));
  DEV_EXPECT_EQ(e, ivec3(0, 1, 2));
  DEV_EXPECT_EQ(f, ivec3(-1, 0, 2));
}

TEST(Vec, MinMax) {
  vec3 a = { -0.5f, 1.0f, 2.0f };
  vec3 b = { 0.0f, 0.5f, 3.0f };
  EXPECT_EQ(min(a, b), vec3(-0.5f, 0.5f, 2.0f));
  EXPECT_EQ(max(a, b), vec3(0.0f, 1.0f, 3.0f));
}

DEVICE_TEST(Dev_Vec, MinMax, 1, 1) {
  vec3 a = { -0.5f, 1.0f, 2.0f };
  vec3 b = { 0.0f, 0.5f, 3.0f };
  DEV_EXPECT_EQ(min(a, b), vec3(-0.5f, 0.5f, 2.0f));
  DEV_EXPECT_EQ(max(a, b), vec3(0.0f, 1.0f, 3.0f));
}

TEST(Vec, AllAny) {
  bvec3 all(true, true, true);
  bvec3 some(false, true, false);
  bvec3 none(false, false, false);
  EXPECT_TRUE(all_coords(all));
  EXPECT_TRUE(any_coord(all));
  EXPECT_FALSE(all_coords(some));
  EXPECT_TRUE(any_coord(some));
  EXPECT_FALSE(all_coords(none));
  EXPECT_FALSE(any_coord(none));
}

DEVICE_TEST(Dev_Vec, AllAny, 1, 1) {
  bvec3 all(true, true, true);
  bvec3 some(false, true, false);
  bvec3 none(false, false, false);
  DEV_EXPECT_TRUE(all_coords(all));
  DEV_EXPECT_TRUE(any_coord(all));
  DEV_EXPECT_FALSE(all_coords(some));
  DEV_EXPECT_TRUE(any_coord(some));
  DEV_EXPECT_FALSE(all_coords(none));
  DEV_EXPECT_FALSE(any_coord(none));
}


TEST(Vec, RoundInt) {
  vec<3> f = { -0.6f, 0.1f, 0.7f };
  auto i = round_int(f);
  EXPECT_EQ(i, (vec<3, int>(-1, 0, 1)));
}

DEVICE_TEST(Dev_Vec, RoundInt, 1, 1) {
  vec<3> f = { -0.6f, 0.1f, 0.7f };
  auto i = round_int(f);
  DEV_EXPECT_EQ(i, (vec<3, int>(-1, 0, 1)));
}

DEVICE_TEST(Dev_Vec, Cat, 1, 1) {
  vec<3> a = { 1, 2, 3 };
  vec<2> b = { 4, 5 };
  DEV_EXPECT_EQ(cat(a, b), (vec<5>(1, 2, 3, 4, 5)));
  DEV_EXPECT_EQ(cat(b, a), (vec<5>(4, 5, 1, 2, 3)));
  DEV_EXPECT_EQ(cat(a, 4.0f), vec4(1, 2, 3, 4));
  DEV_EXPECT_EQ(cat(0.5f, b), vec3(0.5f, 4, 5));
}

DEVICE_TEST(Dev_Vec, Sub, 1, 1) {
  vec4 a = { 1, 2, 3, 4 };
  DEV_EXPECT_EQ(sub<3>(a, 0), vec3(1, 2, 3));
  DEV_EXPECT_EQ(sub<2>(a, 1), vec2(2, 3));
  DEV_EXPECT_EQ(sub<2>(a, 2), vec2(3, 4));
}

DEVICE_TEST(Dev_Vec, OpScalar, 1, 1) {
  vec4 v = { -1, 1, 2, 3 };
  vec4 v1 = v * 2;
  vec4 v2 = v / 2;
  vec4 v3 = v + 0.5f;
  vec4 v4 = v - 0.5f;
  vec4 v5 = 0.5f - v;
  DEV_EXPECT_EQ(v1, vec4(-2, 2, 4, 6));
  DEV_EXPECT_EQ(v2, vec4(-0.5f, 0.5f, 1.0f, 1.5f));
  DEV_EXPECT_EQ(v3, vec4(-0.5f, 1.5f, 2.5f, 3.5f));
  DEV_EXPECT_EQ(v4, vec4(-1.5f, 0.5f, 1.5f, 2.5f));
  DEV_EXPECT_EQ(v5, vec4(1.5f, -0.5f, -1.5f, -2.5f));
}

DEVICE_TEST(Dev_Vec, OpAssignScalar, 1, 1) {
  vec4 v;
  v = 3;
  DEV_EXPECT_EQ(v, vec4(3, 3, 3, 3));
  v = { 1, 2, 3, 4 };
  v += 1;
  DEV_EXPECT_EQ(v, vec4(2, 3, 4, 5));
}

TEST(Vec, Promote) {
  ivec4 vi = { 1, 2, 3, 4 };
  vec4 vf = vi + 0.5f;
  EXPECT_EQ(vf, vec4(1.5f, 2.5f, 3.5f, 4.5f));
  vf = vi + vf;
  EXPECT_EQ(vf, vec4(2.5f, 4.5f, 6.5f, 8.5f));
  auto minus = 0-i8vec4(1, 2, 3, 4);
  static_assert(std::is_same<decltype(minus)::element_t, int8_t>::value,
    "Operations on integral vectors and scalars maintain vector type.");
  EXPECT_EQ(minus, i8vec4(-1, -2, -3, -4));
  auto minusf = 0.5f-i8vec4(1, 2, 3, 4);
  static_assert(std::is_same<decltype(minusf)::element_t, float>::value,
    "Operations on integral vectors and fp scalars are promoted to fp type.");
  EXPECT_EQ(minusf, vec4(-0.5f, -1.5f, -2.5f, -3.5f));
}

TEST(Vec, Shuffle) {
  vec4 v = shuffle<1, 2, 0, 1>(vec3(10, 20, 30));
  EXPECT_EQ(v, vec4(20, 30, 10, 20));
}

}  // namespace dali
