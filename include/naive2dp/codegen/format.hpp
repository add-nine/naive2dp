#pragma once

#include "../detail/format_style.hpp"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#if defined(_WIN32)
#include <process.h>
#else
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <crt_externs.h>
#endif
#endif

namespace naive2dp::detail {

class FormatDirectory {
    std::filesystem::path dir;

  public:
    FormatDirectory() {
        static std::atomic<unsigned long long> sequence{0};
        auto base = std::filesystem::temp_directory_path();
        auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int attempt = 0; attempt < 100; ++attempt) {
            auto candidate = base / ("naive2dp-format-" + std::to_string(stamp) + "-" + std::to_string(sequence++));
            if (std::filesystem::create_directory(candidate)) {
                dir = std::move(candidate);
                return;
            }
        }
        throw std::runtime_error("could not create a temporary clang-format directory");
    }

    FormatDirectory(const FormatDirectory&) = delete;
    FormatDirectory& operator=(const FormatDirectory&) = delete;

    ~FormatDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
    }

    const std::filesystem::path& path() const {
        return dir;
    }
};

inline std::string clang_format_executable() {
    if (const char *value = std::getenv("NAIVE2DP_CLANG_FORMAT"); value && *value) {
        return value;
    }
#ifdef NAIVE2DP_CLANG_FORMAT_EXECUTABLE
    return NAIVE2DP_CLANG_FORMAT_EXECUTABLE;
#else
    return "clang-format";
#endif
}

inline void run_clang_format(std::vector<std::string> arguments) {
    std::vector<char *> argv;
    for (auto& argument : arguments) {
        argv.push_back(argument.data());
    }
    argv.push_back(nullptr);
    int status = 0;
#if defined(_WIN32)
    std::vector<const char *> windows_argv(argv.begin(), argv.end());
    auto result = _spawnvp(_P_WAIT, argv[0], windows_argv.data());
    if (result == -1) {
        throw std::runtime_error("could not run clang-format: " + std::generic_category().message(errno));
    }
    status = static_cast<int>(result);
#else
    pid_t process;
#if defined(__APPLE__)
    char **environment = *_NSGetEnviron();
#else
    char **environment = environ;
#endif
    int error = posix_spawnp(&process, argv[0], nullptr, nullptr, argv.data(), environment);
    if (error) {
        throw std::runtime_error("could not run clang-format: " + std::generic_category().message(error) + "; set NAIVE2DP_CLANG_FORMAT to its executable path");
    }
    while (waitpid(process, &status, 0) == -1) {
        if (errno != EINTR) {
            throw std::runtime_error("could not wait for clang-format: " + std::generic_category().message(errno));
        }
    }
    if (!WIFEXITED(status)) {
        throw std::runtime_error("clang-format terminated before formatting completed");
    }
    status = WEXITSTATUS(status);
#endif
    if (status != 0) {
        throw std::runtime_error("clang-format failed with exit code " + std::to_string(status));
    }
}

inline std::string format_cpp(std::string_view source, std::string_view custom_main = {},
                              std::string_view provenance = {}) {
    if (!source.ends_with(custom_main)) {
        custom_main = {};
    }
    source.remove_suffix(custom_main.size());
    FormatDirectory temporary;
    auto directory = temporary.path() / "cpp";
    std::filesystem::create_directory(directory);
    auto file = directory / "solver.cpp";
    auto style = temporary.path() / ".clang-format";
    auto layout = directory / ".clang-format";
    auto write = [](const std::filesystem::path& path, std::string_view contents) {
        std::ofstream output(path, std::ios::binary);
        if (!output || !(output << contents)) {
            throw std::runtime_error("could not write clang-format input " + path.string());
        }
    };
    write(file, source);
    write(style, cpp_format_style);
    write(layout, "BasedOnStyle: InheritParentConfig\nInsertBraces: true\nBreakTemplateDeclarations: Yes\n");
    run_clang_format({clang_format_executable(), "--Werror", "--style=file:" + layout.string(), "-i", file.string()});
    std::ifstream input(file, std::ios::binary);
    if (!input) {
        throw std::runtime_error("could not read clang-format output");
    }
    std::string formatted{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (input.bad() || (!source.empty() && formatted.empty())) {
        throw std::runtime_error("clang-format produced no readable output");
    }
    input.close();
    formatted += custom_main;
    write(file, formatted);
    run_clang_format({clang_format_executable(), "--Werror", "--style=file:" + style.string(), "-i", file.string()});
    std::ifstream result(file, std::ios::binary);
    if (!result) {
        throw std::runtime_error("could not read clang-format output");
    }
    formatted.assign(std::istreambuf_iterator<char>(result), std::istreambuf_iterator<char>());
    if (result.bad() || formatted.empty()) {
        throw std::runtime_error("clang-format produced no readable output");
    }
    if (!provenance.empty()) {
        auto pos = formatted.find("namespace naive2dp {");
        if (pos == std::string::npos) throw std::logic_error("generated namespace is missing");
        formatted.insert(pos, std::string(provenance) + '\n');
    }
    return formatted;
}

} // namespace naive2dp::detail
