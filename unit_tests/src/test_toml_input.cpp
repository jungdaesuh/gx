// CPU unit test of toml_input.h (patch 21) against a bundled toml11. Built twice by unit_tests/Makefile
// (test_toml_input_gx, test_toml_input_vmec): against GX's include/toml.hpp (3.8.1) and against
// geometry_modules/vmec/include/toml.hpp (3.6.0).
// Exit status 0 when every check passes; each failure prints one line.
#include <toml.hpp>
#include "toml_input.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>

namespace {

// Named, so that toml::find returns a reference into the parsed value rather than next to a temporary key.
const toml::key G = "G";

int checks = 0;
int failures = 0;

void check(bool ok, const std::string& what) {
  ++checks;
  if (!ok) {
    ++failures;
    std::cout << "FAIL: " << what << "\n";
  }
}

toml::value parse(const std::string& text) {
  std::istringstream stream(text);
  return toml::parse(stream, "test.in");
}

toml_input::table group(const std::string& text) {
  const toml::value root = parse(text);
  return {toml::find(root, G), "G"};
}

template<typename T>
bool same_bits(T a, T b) {
  return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// The message of the toml_input::input_error thrown by f, or "" if f returns normally. Any other std::exception
// (toml11's std::out_of_range for a missing key, before round 2) is returned as "other exception: <what()>", so that
// the check fails instead of the test ending in std::terminate.
template<typename F>
std::string error_of(F f) {
  try {
    f();
  } catch (const toml_input::input_error& e) {
    return e.what();
  } catch (const std::exception& e) {
    return std::string("other exception: ") + e.what();
  }
  return "";
}

bool contains(const std::string& haystack, const std::string& needle) {
  return haystack.find(needle) != std::string::npos;
}

// Key missing: the fallback, for every type (including fallbacks given as another C++ type, as at GX's call sites).
void test_missing() {
  const toml_input::table t = group("[G]\nother = 1\n");
  check(same_bits(toml_input::find_or<float>(t, "x", 0.1), static_cast<float>(0.1)), "missing float");
  check(same_bits(toml_input::find_or<double>(t, "x", 0.1), 0.1), "missing double");
  check(toml_input::find_or<int>(t, "x", 2e9) == 2000000000, "missing int, double fallback 2e9");
  check(toml_input::find_or<int>(t, "x", static_cast<long>(7)) == 7, "missing int, long fallback");
  check(toml_input::find_or<unsigned int>(t, "x", 22) == 22u, "missing unsigned");
  check(toml_input::find_or<bool>(t, "x", true) == true, "missing bool");
  check(toml_input::find_or<std::string>(t, "x", "linked") == "linked", "missing string");
  const toml::value root = parse("top = 1\n");
  check(toml_input::find_or<bool>(toml_input::table{root, ""}, "debug", false) == false, "missing at top level");
  // An empty file is an empty top-level table.
  check(toml_input::find_or<int>(toml_input::table{parse(""), ""}, "ntheta", 32) == 32, "empty file");
}

// A float literal for a float or double parameter: bit for bit what toml11's find_or returns.
void test_exact_floating() {
  const char* literals[] = {"0.0", "-0.0", "0.1", "1.0e-5", "1e-7", "0.05", "2.49", "-0.128571", "1e20", "1E20",
                            "3.4028235677973366e38", "3.4028236e38", "1e39", "-1e39", "1e-46", "1.401298464324817e-45",
                            "inf", "-inf", "nan", "0.30000000000000004", "16777217.0", "6.02214076e23"};
  for (const char* literal : literals) {
    const toml::value root = parse(std::string("[G]\nx = ") + literal + "\n");
    const toml_input::table t{toml::find(root, G), "G"};
    const toml::value& g = toml::find(root, G);
    const float f_new = toml_input::find_or<float>(t, "x", 1.0);
    const float f_old = toml::find_or<float>(g, "x", 1.0);
    const double d_new = toml_input::find_or<double>(t, "x", 1.0);
    const double d_old = toml::find_or<double>(g, "x", 1.0);
    check(same_bits(f_new, f_old), std::string("float literal for float: ") + literal);
    check(same_bits(d_new, d_old), std::string("float literal for double: ") + literal);
  }
  // Random doubles written at full precision and at 6 significant digits.
  std::mt19937_64 rng(20261022);
  std::uniform_real_distribution<double> mantissa(-10.0, 10.0);
  std::uniform_int_distribution<int> exponent(-60, 60);
  int mismatches = 0;
  for (int i = 0; i < 20000; ++i) {
    const double value = std::ldexp(mantissa(rng), exponent(rng));
    char text[64];
    std::snprintf(text, sizeof text, i % 2 ? "%.17g" : "%.6g", value);
    std::string literal(text);
    if (literal.find_first_of(".eEn") == std::string::npos) literal += ".0";
    const toml::value root = parse("[G]\nx = " + literal + "\n");
    const toml_input::table t{toml::find(root, G), "G"};
    const toml::value& g = toml::find(root, G);
    if (!same_bits(toml_input::find_or<float>(t, "x", 1.0), toml::find_or<float>(g, "x", 1.0)) ||
        !same_bits(toml_input::find_or<double>(t, "x", 1.0), toml::find_or<double>(g, "x", 1.0))) {
      ++mismatches;
    }
  }
  check(mismatches == 0, "20000 random float literals, float and double: " + std::to_string(mismatches) + " differ");
}

// Exact types other than floating: integer, bool, string, as toml11 returns them.
void test_exact_other() {
  const toml::value root = parse("[G]\ni = -42\nu = 4294967295\nb = true\nc = false\ns = \"exact periodic\"\n"
                                 "big = 2147483647\nsmall = -2147483648\n");
  const toml_input::table t{toml::find(root, G), "G"};
  const toml::value& g = toml::find(root, G);
  check(toml_input::find_or<int>(t, "i", 0) == toml::find_or<int>(g, "i", 0), "integer for int");
  check(toml_input::find_or<int>(t, "big", 0) == 2147483647, "INT_MAX");
  check(toml_input::find_or<int>(t, "small", 0) == std::numeric_limits<int>::min(), "INT_MIN");
  check(toml_input::find_or<unsigned int>(t, "u", 0) == 4294967295u, "UINT_MAX");
  check(toml_input::find_or<bool>(t, "b", false) == true && toml_input::find_or<bool>(t, "c", true) == false, "bool");
  check(toml_input::find_or<std::string>(t, "s", "") == "exact periodic", "string");
  check(toml_input::find_or<long>(t, "i", 0) == -42, "integer for long");
}

// An integer literal for a float or double parameter: the value the same number written as a float literal gives.
void test_integer_for_floating() {
  // A TOML integer has no signed zero (toml11 stores -0 as the int64 0), so "-0" is the number 0, written 0.0; it is
  // checked separately below.
  const char* integers[] = {"0", "1", "-1", "200", "10", "16777216", "16777217", "16777219", "-16777217",
                            "9007199254740992", "9007199254740993", "9007199254740995", "123456789012345678",
                            "9223372036854775807", "-9223372036854775808", "2147483647", "+7",
                            // 2^60 + 2^36 + 1: integer -> double -> float gives 2^60 (the float literal's value),
                            // a direct integer -> float conversion gives 2^60 + 2^37
                            "1152921573326323713"};
  for (const char* integer : integers) {
    const toml::value as_integer = parse(std::string("[G]\nx = ") + integer + "\n");
    const toml::value as_float = parse(std::string("[G]\nx = ") + integer + ".0\n");
    const toml_input::table ti{toml::find(as_integer, G), "G"};
    const toml::value& gf = toml::find(as_float, G);
    check(toml::find(ti.value, "x").is_integer(), std::string("parsed as integer: ") + integer);
    check(same_bits(toml_input::find_or<float>(ti, "x", 1.0), toml::find_or<float>(gf, "x", 1.0)),
          std::string("integer for float equals float literal: ") + integer);
    check(same_bits(toml_input::find_or<double>(ti, "x", 1.0), toml::find_or<double>(gf, "x", 1.0)),
          std::string("integer for double equals float literal: ") + integer);
  }
  const toml_input::table minus_zero = group("[G]\nx = -0\n");
  check(same_bits(toml_input::find_or<float>(minus_zero, "x", 1.0), 0.0f), "integer -0 for float is +0.0");
  check(same_bits(toml_input::find_or<double>(minus_zero, "x", 1.0), 0.0), "integer -0 for double is +0.0");
  // The defect: stock toml11 returns the fallback for an integer literal.
  const toml::value root = parse("[G]\npvg_factor = 0\nt_max = 200\n");
  const toml::value& g = toml::find(root, G);
  const toml_input::table t{g, "G"};
  check(toml::find_or<float>(g, "pvg_factor", 1.0) == 1.0f, "stock toml11 drops pvg_factor = 0 (defect reproduced)");
  check(toml::find_or<float>(g, "t_max", 1.e20) == 1.e20f, "stock toml11 drops t_max = 200 (defect reproduced)");
  check(toml_input::find_or<float>(t, "pvg_factor", 1.0) == 0.0f, "pvg_factor = 0 read as 0");
  check(toml_input::find_or<float>(t, "t_max", 1.e20) == 200.0f, "t_max = 200 read as 200");
}

// A float literal for an integer parameter: accepted when integral and in range, else an error.
void test_floating_for_integer() {
  struct Case { const char* literal; bool ok; long long value; };
  const Case int_cases[] = {
      {"1e5", true, 100000}, {"100000.0", true, 100000}, {"-0.0", true, 0}, {"0.0", true, 0}, {"-3.0", true, -3},
      {"2147483647.0", true, 2147483647LL}, {"-2147483648.0", true, -2147483648LL},
      {"2147483648.0", false, 0}, {"-2147483649.0", false, 0}, {"2e9", true, 2000000000}, {"3e9", false, 0},
      {"1.5", false, 0}, {"-0.5", false, 0}, {"2147483646.5", false, 0}, {"1e-300", false, 0},
      {"inf", false, 0}, {"-inf", false, 0}, {"nan", false, 0}, {"1e300", false, 0}};
  for (const Case& c : int_cases) {
    const toml_input::table t = group(std::string("[G]\nn = ") + c.literal + "\n");
    const std::string error = error_of([&] { toml_input::find_or<int>(t, "n", 0); });
    check(error.empty() == c.ok, std::string("float literal for int, accepted = ") + (c.ok ? "yes: " : "no: ") +
                                     c.literal + (error.empty() ? "" : " [" + error + "]"));
    if (c.ok) check(toml_input::find_or<int>(t, "n", 0) == c.value, std::string("value: ") + c.literal);
  }
  const Case unsigned_cases[] = {{"4294967295.0", true, 4294967295LL}, {"4294967296.0", false, 0},
                                 {"-1.0", false, 0}, {"-0.0", true, 0}, {"22.0", true, 22}};
  for (const Case& c : unsigned_cases) {
    const toml_input::table t = group(std::string("[G]\nn = ") + c.literal + "\n");
    const std::string error = error_of([&] { toml_input::find_or<unsigned int>(t, "n", 0); });
    check(error.empty() == c.ok, std::string("float literal for unsigned: ") + c.literal);
    if (c.ok) check(toml_input::find_or<unsigned int>(t, "n", 0) == c.value, std::string("value: ") + c.literal);
  }
  const Case long_cases[] = {{"9223372036854775807.0", false, 0},  // rounds to 2^63
                             {"-9223372036854775808.0", true, std::numeric_limits<long long>::min()},
                             {"9223372036854774784.0", true, 9223372036854774784LL}};  // largest double below 2^63
  for (const Case& c : long_cases) {
    const toml_input::table t = group(std::string("[G]\nn = ") + c.literal + "\n");
    const std::string error = error_of([&] { toml_input::find_or<std::int64_t>(t, "n", 0); });
    check(error.empty() == c.ok, std::string("float literal for int64: ") + c.literal);
    if (c.ok) check(toml_input::find_or<std::int64_t>(t, "n", 0) == c.value, std::string("value: ") + c.literal);
  }
}

// An integer literal outside the range of the integer parameter: an error, not a wrapped value.
void test_integer_range() {
  const char* bad_int[] = {"2147483648", "-2147483649", "3000000000", "9223372036854775807"};
  for (const char* literal : bad_int) {
    const toml_input::table t = group(std::string("[G]\nn = ") + literal + "\n");
    check(!error_of([&] { toml_input::find_or<int>(t, "n", 0); }).empty(), std::string("int out of range: ") + literal);
  }
  const char* bad_unsigned[] = {"-1", "4294967296"};
  for (const char* literal : bad_unsigned) {
    const toml_input::table t = group(std::string("[G]\nn = ") + literal + "\n");
    check(!error_of([&] { toml_input::find_or<unsigned int>(t, "n", 0); }).empty(),
          std::string("unsigned out of range: ") + literal);
  }
}

// Every other mismatch is an error naming the group, key, expected type and the value as written.
void test_mismatches() {
  const toml_input::table t = group(
      "[G]\ns = \"200\"\nb = true\ni = 1\nf = 1.0\na = [1, 2]\nit = {x = 1}\nd = 1979-05-27\n[G.sub]\ny = 1\n");
  struct Case { std::string what; std::string message; std::string expect; };
  const Case cases[] = {
      {"string for float", error_of([&] { toml_input::find_or<float>(t, "s", 0.0); }),
       "Error: input parameter [G] s must be a real number, but the input file gives the string \"200\" (test.in line 2)."},
      {"bool for double", error_of([&] { toml_input::find_or<double>(t, "b", 0.0); }),
       "Error: input parameter [G] b must be a real number, but the input file gives the boolean true (test.in line 3)."},
      {"integer for bool", error_of([&] { toml_input::find_or<bool>(t, "i", false); }),
       "Error: input parameter [G] i must be a boolean (true or false), but the input file gives the integer 1 (test.in line 4)."},
      {"float for bool", error_of([&] { toml_input::find_or<bool>(t, "f", false); }),
       "Error: input parameter [G] f must be a boolean (true or false), but the input file gives the real number 1.0 (test.in line 5)."},
      {"string for bool", error_of([&] { toml_input::find_or<bool>(t, "s", false); }), "must be a boolean"},
      {"string for int", error_of([&] { toml_input::find_or<int>(t, "s", 0); }),
       "Error: input parameter [G] s must be an integer from -2147483648 to 2147483647, but the input file gives the string \"200\" (test.in line 2)."},
      {"bool for int", error_of([&] { toml_input::find_or<int>(t, "b", 0); }), "gives the boolean true"},
      {"integer for string", error_of([&] { toml_input::find_or<std::string>(t, "i", ""); }),
       "Error: input parameter [G] i must be a string, but the input file gives the integer 1 (test.in line 4)."},
      {"float for string", error_of([&] { toml_input::find_or<std::string>(t, "f", ""); }), "must be a string"},
      {"array for float", error_of([&] { toml_input::find_or<float>(t, "a", 0.0); }),
       "Error: input parameter [G] a must be a real number, but the input file gives the array [1, 2] (test.in line 6)."},
      {"inline table for int", error_of([&] { toml_input::find_or<int>(t, "it", 0); }), "gives the table {x = 1}"},
      {"table for float", error_of([&] { toml_input::find_or<float>(t, "sub", 0.0); }), "[G] sub must be a real number, but the input file gives the table"},
      {"date for float", error_of([&] { toml_input::find_or<float>(t, "d", 0.0); }), "gives the date/time 1979-05-27"},
      {"array for string", error_of([&] { toml_input::find_or<std::string>(t, "a", ""); }), "gives the array"},
  };
  for (const Case& c : cases) {
    check(contains(c.message, c.expect), c.what + ": got [" + c.message + "], expected to contain [" + c.expect + "]");
  }
  // Non-integral float for int: names the real number as written.
  const toml_input::table n = group("[G]\nnstep = 1.5\n");
  check(error_of([&] { toml_input::find_or<int>(n, "nstep", 0); }) ==
            "Error: input parameter [G] nstep must be an integer from -2147483648 to 2147483647, but the input file "
            "gives the real number 1.5 (test.in line 2).",
        "non-integral float for int message");
  // Top-level parameter.
  const toml::value root = parse("debug = 1\n");
  check(error_of([&] { toml_input::find_or<bool>(toml_input::table{root, ""}, "debug", false); }) ==
            "Error: input parameter debug (top level) must be a boolean (true or false), but the input file gives the "
            "integer 1 (test.in line 1).",
        "top-level message");
  // A group given as a scalar.
  const toml::value scalar_group = parse("G = 3\n");
  check(error_of([&] { toml_input::find_or<int>(toml_input::table{toml::find(scalar_group, G), "G"}, "n", 0); }) ==
            "Error: input group [G] must be a table, but the input file gives the integer 3 (test.in line 1).",
        "group not a table");
}

// Required reads and array elements (GX's [species] arrays, the VMEC module's vmec_file).
void test_find_and_elements() {
  const toml_input::table s = group(
      "[G]\nz = [1, -1.0]\nmass = [1.0, 2.7e-4]\ntype = [\"ion\", \"electron\"]\nbad = [1.0, \"x\"]\nscalar = 1.0\n"
      "file = \"wout.nc\"\nnum = 3\nscalar1 = [7.0]\n");
  check(toml_input::find<float>(s, "z", 0) == 1.0f && toml_input::find<float>(s, "z", 1) == -1.0f, "integer element");
  check(same_bits(toml_input::find<float>(s, "mass", 1), static_cast<float>(2.7e-4)), "float element");
  check(toml_input::find<std::string>(s, "type", 1) == "electron", "string element");
  check(error_of([&] { toml_input::find<float>(s, "bad", 1); }) ==
            "Error: input parameter [G] bad[1] must be a real number, but the input file gives the string \"x\" "
            "(test.in line 5).",
        "element type message");
  check(error_of([&] { toml_input::find<float>(s, "scalar", 0); }) ==
            "Error: input parameter [G] scalar must be an array, but the input file gives the real number 1.0 "
            "(test.in line 6).",
        "scalar where an array is expected");
  // K61: a missing required key or element is an input_error with a one-line message, like a type mismatch.
  check(error_of([&] { toml_input::find<float>(s, "z", 2); }) ==
            "Error: input parameter [G] z[2] is required, but the input file gives the array [1, -1.0] (test.in line 2), "
            "which has 2 elements.",
        "index past the end: " + error_of([&] { toml_input::find<float>(s, "z", 2); }));
  check(error_of([&] { toml_input::find<float>(s, "scalar1", 1); }) ==
            "Error: input parameter [G] scalar1[1] is required, but the input file gives the array [7.0] (test.in line 9), "
            "which has 1 element.",
        "index past the end of a one-element array: " + error_of([&] { toml_input::find<float>(s, "scalar1", 1); }));
  check(error_of([&] { toml_input::find<float>(s, "tprim", 0); }) ==
            "Error: input parameter [G] tprim is required, but the input file does not give it.",
        "missing array: " + error_of([&] { toml_input::find<float>(s, "tprim", 0); }));
  check(toml_input::find<std::string>(s, "file") == "wout.nc", "required string");
  check(contains(error_of([&] { toml_input::find<std::string>(s, "num"); }), "[G] num must be a string"),
        "required string given an integer");
  check(error_of([&] { toml_input::find<std::string>(s, "vmec_file"); }) ==
            "Error: input parameter [G] vmec_file is required, but the input file does not give it.",
        "missing required key: " + error_of([&] { toml_input::find<std::string>(s, "vmec_file"); }));
  const toml::value root = parse("x = 1\n");
  check(error_of([&] { toml_input::find<std::string>(toml_input::table{root, ""}, "vmec_file"); }) ==
            "Error: input parameter vmec_file (top level) is required, but the input file does not give it.",
        "missing required top-level key");
  const toml::value scalar_group = parse("G = 3\n");
  check(error_of([&] { toml_input::find<float>(toml_input::table{toml::find(scalar_group, G), "G"}, "z", 0); }) ==
            "Error: input group [G] must be a table, but the input file gives the integer 3 (test.in line 1).",
        "required read in a group that is not a table");
}

}  // namespace

int main() {
  test_missing();
  test_exact_floating();
  test_exact_other();
  test_integer_for_floating();
  test_floating_for_integer();
  test_integer_range();
  test_mismatches();
  test_find_and_elements();
  std::cout << "toml11 " << TOML11_VERSION_MAJOR << "." << TOML11_VERSION_MINOR << "." << TOML11_VERSION_PATCH << ": "
            << checks - failures << "/" << checks << " checks passed\n";
  return failures == 0 ? 0 : 1;
}
