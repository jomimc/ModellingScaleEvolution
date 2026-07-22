// Minimal .npy (numpy v1) reader / writer.
//
// Supports:
//   - dtypes: '<f4' (float32), '<f8' (float64), '<i4' (int32), '<i8' (int64)
//   - C-order (fortran_order=False)
//   - 1-D and N-D arrays
//
// Format reference: https://numpy.org/devdocs/reference/generated/numpy.lib.format.html

#pragma once

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace zprime::npy {

namespace fs = std::filesystem;

template <typename T> struct dtype_traits;
template <> struct dtype_traits<float>    { static constexpr const char* str = "<f4"; };
template <> struct dtype_traits<double>   { static constexpr const char* str = "<f8"; };
template <> struct dtype_traits<int16_t>  { static constexpr const char* str = "<i2"; };
template <> struct dtype_traits<int32_t>  { static constexpr const char* str = "<i4"; };
template <> struct dtype_traits<int64_t>  { static constexpr const char* str = "<i8"; };

template <typename T>
struct NpyArray {
    std::vector<T> data;
    std::vector<size_t> shape;
    size_t numel() const {
        size_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

namespace _detail {

inline std::string slurp_header(std::ifstream& in) {
    char magic[6];
    in.read(magic, 6);
    if (!in || std::memcmp(magic, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error("not a .npy file");
    }
    uint8_t major = 0, minor = 0;
    in.read(reinterpret_cast<char*>(&major), 1);
    in.read(reinterpret_cast<char*>(&minor), 1);
    size_t hlen = 0;
    if (major == 1) {
        uint16_t h = 0;
        in.read(reinterpret_cast<char*>(&h), 2);
        hlen = h;
    } else if (major == 2 || major == 3) {
        uint32_t h = 0;
        in.read(reinterpret_cast<char*>(&h), 4);
        hlen = h;
    } else {
        throw std::runtime_error("unsupported .npy version");
    }
    std::string header(hlen, '\0');
    in.read(header.data(), static_cast<std::streamsize>(hlen));
    return header;
}

inline std::string extract_value(const std::string& header, const std::string& key) {
    auto p = header.find(key);
    if (p == std::string::npos) {
        throw std::runtime_error("npy header missing key: " + key);
    }
    p = header.find(':', p);
    if (p == std::string::npos) {
        throw std::runtime_error("npy header malformed at key: " + key);
    }
    ++p;
    // Find the value's end — either the matching close paren/bracket,
    // a comma at the top level, or a closing brace.  For simplicity:
    // skip whitespace, capture until next comma at depth 0 or '}'.
    while (p < header.size() && std::isspace(static_cast<unsigned char>(header[p]))) ++p;
    int depth = 0;
    size_t start = p;
    for (; p < header.size(); ++p) {
        char c = header[p];
        if (c == '(' || c == '[') ++depth;
        else if (c == ')' || c == ']') --depth;
        else if ((c == ',' || c == '}') && depth == 0) break;
    }
    std::string v = header.substr(start, p - start);
    // Trim trailing spaces.
    while (!v.empty() && std::isspace(static_cast<unsigned char>(v.back()))) v.pop_back();
    return v;
}

inline std::vector<size_t> parse_shape(const std::string& raw) {
    // raw is like "(20, 1250)" or "()" or "(20,)".
    std::vector<size_t> out;
    size_t i = 0;
    while (i < raw.size() && raw[i] != '(') ++i;
    if (i == raw.size()) throw std::runtime_error("npy shape missing '('");
    ++i;
    std::string acc;
    for (; i < raw.size(); ++i) {
        char c = raw[i];
        if (c == ',' || c == ')') {
            // Trim
            size_t a = 0, b = acc.size();
            while (a < b && std::isspace(static_cast<unsigned char>(acc[a]))) ++a;
            while (b > a && std::isspace(static_cast<unsigned char>(acc[b - 1]))) --b;
            if (b > a) {
                out.push_back(std::stoul(acc.substr(a, b - a)));
            }
            acc.clear();
            if (c == ')') break;
        } else {
            acc += c;
        }
    }
    return out;
}

}  // namespace _detail

template <typename T>
NpyArray<T> read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::string header = _detail::slurp_header(in);

    std::string descr = _detail::extract_value(header, "'descr'");
    // Strip quotes.
    if (descr.size() >= 2 && (descr.front() == '\'' || descr.front() == '"')) {
        descr = descr.substr(1, descr.size() - 2);
    }
    const char* want = dtype_traits<T>::str;
    if (descr != want) {
        throw std::runtime_error(
            "npy dtype mismatch in " + path.string() +
            " (file: " + descr + ", expected: " + want + ")");
    }
    std::string fo = _detail::extract_value(header, "'fortran_order'");
    if (fo.find("True") != std::string::npos) {
        throw std::runtime_error("fortran_order=True not supported: " + path.string());
    }
    std::string shape_raw = _detail::extract_value(header, "'shape'");

    NpyArray<T> arr;
    arr.shape = _detail::parse_shape(shape_raw);
    size_t n = arr.numel();
    arr.data.resize(n);
    in.read(reinterpret_cast<char*>(arr.data.data()), static_cast<std::streamsize>(n * sizeof(T)));
    if (static_cast<size_t>(in.gcount()) != n * sizeof(T)) {
        throw std::runtime_error("short read on " + path.string());
    }
    return arr;
}

template <typename T>
void write(const fs::path& path,
           const T* data, const std::vector<size_t>& shape) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open for write: " + path.string());

    std::ostringstream shape_ss;
    shape_ss << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_ss << shape[i];
        if (shape.size() == 1 || i + 1 < shape.size()) shape_ss << ", ";
    }
    shape_ss << ")";

    std::ostringstream dict_ss;
    dict_ss << "{'descr': '" << dtype_traits<T>::str
            << "', 'fortran_order': False, 'shape': " << shape_ss.str() << ", }";
    std::string dict = dict_ss.str();

    // Pad so total length (magic[6]+version[2]+hlen[2]+dict+newline) % 64 == 0.
    size_t total = 6 + 2 + 2 + dict.size() + 1;
    size_t pad = (64 - (total % 64)) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');

    uint16_t hlen = static_cast<uint16_t>(dict.size());

    out.write("\x93NUMPY", 6);
    uint8_t ver[2] = {1, 0};
    out.write(reinterpret_cast<char*>(ver), 2);
    out.write(reinterpret_cast<char*>(&hlen), 2);
    out.write(dict.data(), static_cast<std::streamsize>(dict.size()));

    size_t n = 1;
    for (auto s : shape) n *= s;
    out.write(reinterpret_cast<const char*>(data),
              static_cast<std::streamsize>(n * sizeof(T)));
    if (!out) throw std::runtime_error("write failed: " + path.string());
}

template <typename T>
void write(const fs::path& path, const std::vector<T>& data,
           const std::vector<size_t>& shape) {
    write(path, data.data(), shape);
}

}  // namespace zprime::npy
