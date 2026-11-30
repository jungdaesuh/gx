#pragma once
// Typed reads of input parameters from a TOML input file, shared by GX (src/parameters.cu) and the VMEC geometry
// module, which is also built on its own as convert_VMEC_to_GX.
//
// toml11's find_or<T> also returns the fallback when the key is present with another TOML type, so `t_max = 200` (an
// integer) ran with the default t_max. find_or below returns the fallback only when the key is missing. Otherwise:
//   float, double: a float literal converted as toml11 converts it; an integer literal converted as the same number
//                  written as a float literal (integer -> double -> T);
//   integer types: an integer literal within the range of T, or a float literal that is integral and within it;
//   bool, string:  a TOML boolean, a TOML string.
// Any other value, and a missing required key or array element, throws toml_input::input_error. Its what() is the
// one-line message for the user: the table, the key and, for a type mismatch, the expected type and the value given.
// The caller prints it (on rank 0 only, in GX) and stops: GX's Parameters exits with status 1; the VMEC module calls
// vmec_module_abort(1), an exit with status 1 when standalone and, inside an MPI run of GX, MPI_Abort, whose exit
// status the MPI launcher decides.
//
// <toml.hpp> is found through the include path, so each build keeps its own bundled toml11: include/ for GX, and
// geometry_modules/vmec/include/ for the VMEC module. Only API common to toml11 3.6 and 3.8 is used here.

#include <toml.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace toml_input {

// A table of the input file, and its name for error messages ("" for the top level of the file).
struct table {
  toml::value value;
  std::string name;
};

class input_error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

namespace detail {

inline std::string parameter_name(const std::string& table_name, const std::string& key) {
  return table_name.empty() ? key + " (top level)" : "[" + table_name + "] " + key;
}

// "the integer 200 (cyclone.in line 12)": the TOML type of a value and its text as written in the input file.
inline std::string given(const toml::value& v) {
  std::string kind;
  switch (v.type()) {
    case toml::value_t::boolean:  kind = "boolean";     break;
    case toml::value_t::integer:  kind = "integer";     break;
    case toml::value_t::floating: kind = "real number"; break;
    case toml::value_t::string:   kind = "string";      break;
    case toml::value_t::array:    kind = "array";       break;
    case toml::value_t::table:    kind = "table";       break;
    default:                      kind = "date/time";   break;
  }
  const toml::source_location loc = v.location();
  const std::string text = loc.line_str().substr(loc.column() - 1, loc.region());
  return "the " + kind + " " + text + " (" + loc.file_name() + " line " + std::to_string(loc.line()) + ")";
}

template<typename T>
std::string expected() {
  if constexpr (std::is_same<T, bool>::value) {
    return "a boolean (true or false)";
  } else if constexpr (std::is_same<T, std::string>::value) {
    return "a string";
  } else if constexpr (std::is_floating_point<T>::value) {
    return "a real number";
  } else {
    return "an integer from " + std::to_string(std::numeric_limits<T>::min()) + " to " +
           std::to_string(std::numeric_limits<T>::max());
  }
}

template<typename T>
bool integer_fits(const toml::integer i) {
  if constexpr (std::is_signed<T>::value) {
    return i >= static_cast<toml::integer>(std::numeric_limits<T>::min()) &&
           i <= static_cast<toml::integer>(std::numeric_limits<T>::max());
  } else {
    return i >= 0 && static_cast<std::uint64_t>(i) <= static_cast<std::uint64_t>(std::numeric_limits<T>::max());
  }
}

// True for an integral, finite d in the range of T. The bounds min(T) and 2^digits(T) are exact doubles.
template<typename T>
bool floating_fits(const toml::floating d) {
  return std::trunc(d) == d && d >= static_cast<toml::floating>(std::numeric_limits<T>::min()) &&
         d < std::ldexp(1.0, std::numeric_limits<T>::digits);
}

template<typename T>
T convert(const toml::value& v, const std::string& parameter) {
  static_assert(std::is_same<T, bool>::value || std::is_same<T, std::string>::value ||
                std::is_floating_point<T>::value || std::is_integral<T>::value,
                "toml_input reads bool, std::string, floating-point and integer parameters");
  if constexpr (std::is_same<T, bool>::value) {
    if (v.is_boolean()) return v.as_boolean();
  } else if constexpr (std::is_same<T, std::string>::value) {
    if (v.is_string()) return v.as_string().str;
  } else if constexpr (std::is_floating_point<T>::value) {
    if (v.is_floating()) return static_cast<T>(v.as_floating());
    if (v.is_integer()) return static_cast<T>(static_cast<toml::floating>(v.as_integer()));
  } else {
    if (v.is_integer() && integer_fits<T>(v.as_integer())) return static_cast<T>(v.as_integer());
    if (v.is_floating() && floating_fits<T>(v.as_floating())) return static_cast<T>(v.as_floating());
  }
  throw input_error("Error: input parameter " + parameter + " must be " + expected<T>() + ", but the input file gives " +
                    given(v) + ".");
}

inline const toml::table& as_table(const table& t) {
  if (!t.value.is_table()) {
    throw input_error("Error: input group [" + t.name + "] must be a table, but the input file gives " + given(t.value) +
                      ".");
  }
  return t.value.as_table();
}

inline const toml::value& required(const table& t, const toml::key& key) {
  const toml::table& entries = as_table(t);
  const auto entry = entries.find(key);
  if (entry == entries.end()) {
    throw input_error("Error: input parameter " + parameter_name(t.name, key) +
                      " is required, but the input file does not give it.");
  }
  return entry->second;
}

}  // namespace detail

// The value of key in t, or fallback if t has no such key.
template<typename T>
T find_or(const table& t, const toml::key& key, const T& fallback) {
  const toml::table& entries = detail::as_table(t);
  const auto entry = entries.find(key);
  if (entry == entries.end()) return fallback;
  return detail::convert<T>(entry->second, detail::parameter_name(t.name, key));
}

// The value of the required key in t.
template<typename T>
T find(const table& t, const toml::key& key) {
  return detail::convert<T>(detail::required(t, key), detail::parameter_name(t.name, key));
}

// Element index of the required array key in t; the element is required too.
template<typename T>
T find(const table& t, const toml::key& key, const std::size_t index) {
  const toml::value& array = detail::required(t, key);
  const std::string parameter = detail::parameter_name(t.name, key);
  if (!array.is_array()) {
    throw input_error("Error: input parameter " + parameter + " must be an array, but the input file gives " +
                      detail::given(array) + ".");
  }
  const std::string element = parameter + "[" + std::to_string(index) + "]";
  const std::size_t size = array.as_array().size();
  if (index >= size) {
    throw input_error("Error: input parameter " + element + " is required, but the input file gives " +
                      detail::given(array) + ", which has " + std::to_string(size) +
                      (size == 1 ? " element." : " elements."));
  }
  return detail::convert<T>(array.as_array()[index], element);
}

}  // namespace toml_input
