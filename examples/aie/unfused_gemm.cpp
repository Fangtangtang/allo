// Copyright Allo authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>

namespace fs = std::filesystem;

namespace {
using Clock = std::chrono::steady_clock;
using Microseconds = std::chrono::duration<double, std::micro>;
using Nanoseconds = std::chrono::nanoseconds;
constexpr size_t k = 768;
constexpr size_t n = 3072;
constexpr std::array<int, 5> lengths{128, 256, 512, 1024, 2048};

Nanoseconds timestamp() {
  return std::chrono::duration_cast<Nanoseconds>(
      Clock::now().time_since_epoch());
}

struct PairTiming {
  Nanoseconds total{}, context{}, prepare{}, transfer{}, execution{};
};

int parse_count(std::string_view text, int minimum, std::string_view label) {
  int value = 0;
  const char *end = text.data() + text.size();
  const auto parsed = std::from_chars(text.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value < minimum)
    throw std::runtime_error("Invalid " + std::string(label) + ": " +
                             std::string(text));
  return value;
}

std::vector<char> read_bytes(const fs::path &path, size_t bytes) {
  if (fs::file_size(path) != bytes)
    throw std::runtime_error("Unexpected byte count in " + path.string());
  std::vector<char> contents(bytes);
  std::ifstream input(path, std::ios::binary);
  if (!input.read(contents.data(), bytes))
    throw std::runtime_error("Cannot read " + path.string());
  return contents;
}

void upload(xrt::bo &bo, const std::vector<char> &data) {
  bo.write(data.data());
  bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

void write_bytes(const fs::path &path, const char *data, size_t size) {
  std::ofstream file(path, std::ios::binary);
  file.write(data, size);
  file.close();
  if (!file)
    throw std::runtime_error("Cannot write " + path.string());
}

struct GemmProgram {
  xrt::hw_context context;
  xrt::kernel kernel;
  xrt::bo instructions;
  uint32_t instruction_words;

  GemmProgram(const xrt::device &device, const xrt::uuid &id,
              const std::vector<char> &code, Nanoseconds *bound = nullptr)
      : context(device, id), kernel(context, "MLIR_AIE"),
        instruction_words(
            static_cast<uint32_t>(code.size() / sizeof(uint32_t))) {
    if (bound)
      *bound = timestamp();
    instructions = xrt::bo(device, code.size(), xrt::bo::flags::cacheable,
                           kernel.group_id(1));
    upload(instructions, code);
  }
};

struct GemmBuffers {
  xrt::bo left, output, right;

  // The generated host binds left, output, and right to ports 3, 4, and 5.
  GemmBuffers(const xrt::device &device, const xrt::kernel &kernel,
              const std::vector<char> &a, const std::vector<char> &b,
              size_t output_bytes)
      : left(device, a.size(), xrt::bo::flags::host_only, kernel.group_id(3)),
        output(device, output_bytes, xrt::bo::flags::host_only,
               kernel.group_id(4)),
        right(device, b.size(), xrt::bo::flags::host_only, kernel.group_id(5)) {
    upload(left, a);
    upload(right, b);
  }
};

xrt::run launch(GemmProgram &program, GemmBuffers &buffers) {
  return program.kernel(uint64_t{3}, program.instructions,
                        program.instruction_words, buffers.left, buffers.output,
                        buffers.right);
}

void check_completion(ert_cmd_state state, int stage) {
  if (state != ERT_CMD_STATE_COMPLETED)
    throw std::runtime_error("GEMM " + std::to_string(stage) +
                             " returned XRT state " + std::to_string(state));
}
} // namespace

int main(int argc, char **argv) try {
  if (argc < 6 || argc > 8) {
    std::cerr << "Usage: " << argv[0]
              << " PROJECT_ROOT M WARMUP ITERS DATA_DIR [fresh|resident "
                 "[DIRECT_INPUT_DIR]]\n";
    return 2;
  }
  const int m = parse_count(argv[2], 1, "M");
  if (std::find(lengths.begin(), lengths.end(), m) == lengths.end())
    throw std::runtime_error("M must be 128, 256, 512, 1024, or 2048");
  const fs::path project =
      fs::path(argv[1]) / ("unfused_ffn_" + std::to_string(m) + ".prj");
  const int warmup = parse_count(argv[3], 0, "warmup count");
  const int iterations = parse_count(argv[4], 1, "iteration count");
  const fs::path data_dir = argv[5];
  const std::string_view mode = argc >= 7 ? argv[6] : "fresh";
  if (mode != "fresh" && mode != "resident")
    throw std::runtime_error("Mode must be fresh or resident");

  xrt::device device(0);
  const auto id = device.register_xclbin(
      xrt::xclbin((project / "build/final.xclbin").string()));
  const auto instructions_path = project / "insts.txt";
  const auto instruction_bytes = fs::file_size(instructions_path);
  const auto words = instruction_bytes / sizeof(uint32_t);
  if (!words || instruction_bytes % sizeof(uint32_t) ||
      words > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("Invalid instruction size in " +
                             instructions_path.string());
  const auto code = read_bytes(instructions_path, instruction_bytes);
  const bool direct_inputs = argc == 8;
  const fs::path input_dir = direct_inputs ? fs::path(argv[7]) : data_dir;
  const auto a =
      read_bytes(input_dir / (direct_inputs ? "input0.data" : "input0.bf16"),
                 m * k * sizeof(uint16_t));
  const auto b =
      read_bytes(input_dir / (direct_inputs ? "input1.data" : "input1.bf16"),
                 k * n * sizeof(uint16_t));
  const auto output_bytes = m * n * sizeof(uint16_t);
  GemmProgram first_program(device, id, code);
  GemmBuffers first_buffers(device, first_program.kernel, a, b, output_bytes);
  std::optional<GemmBuffers> resident_second;
  if (mode == "resident")
    resident_second.emplace(device, first_program.kernel, a, b, output_bytes);

  std::vector<char> first_result(output_bytes);
  // Legacy callers measure only the wall interval. The comparison driver also
  // records its phases on the same clock when it supplies native input files.
  auto phase_time = [&] { return direct_inputs ? timestamp() : Nanoseconds{}; };
  auto execute_pair = [&](bool save_second_output) {
    PairTiming sample;
    const auto start = timestamp();
    auto first_run = launch(first_program, first_buffers);
    const auto first_state = first_run.wait();
    const auto first_end = phase_time();
    check_completion(first_state, 1);
    const auto transfer_start = phase_time();
    first_buffers.output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    first_buffers.output.read(first_result.data());
    sample.transfer = phase_time() - transfer_start;

    auto finish = [&](GemmProgram &program, GemmBuffers &buffers) {
      const auto second_start = phase_time();
      auto second_run = launch(program, buffers);
      const auto state = second_run.wait();
      const auto end = timestamp();
      sample.total = end - start;
      if (direct_inputs)
        sample.execution = (first_end - start) + (end - second_start);
      check_completion(state, 2);
      if (save_second_output) {
        buffers.output.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        write_bytes(data_dir / "output1.bf16", buffers.output.map<char *>(),
                    output_bytes);
      }
      return sample;
    };
    if (resident_second)
      return finish(first_program, *resident_second);

    const auto context_start = phase_time();
    Nanoseconds bound{};
    GemmProgram fresh_program(device, id, code,
                              direct_inputs ? &bound : nullptr);
    GemmBuffers fresh_buffers(device, fresh_program.kernel, a, b, output_bytes);
    sample.context = bound - context_start;
    sample.prepare = phase_time() - bound;
    return finish(fresh_program, fresh_buffers);
  };

  for (int i = 0; i < warmup; ++i)
    execute_pair(false);
  std::vector<PairTiming> samples;
  samples.reserve(iterations);
  for (int i = 0; i < iterations; ++i)
    samples.push_back(execute_pair(i == iterations - 1));

  write_bytes(data_dir / "output0.bf16", first_result.data(), output_bytes);
  const auto timings_path = data_dir / "timings.csv";
  std::ofstream timings(timings_path);
  if (direct_inputs) {
    timings << "iteration,total_ns,context_ns,prepare_ns,transfer_ns,"
               "execution_ns,other_ns\n";
    for (size_t i = 0; i < samples.size(); ++i) {
      const auto &s = samples[i];
      const auto other =
          s.total - s.context - s.prepare - s.transfer - s.execution;
      timings << i + 1 << ',' << s.total.count() << ',' << s.context.count()
              << ',' << s.prepare.count() << ',' << s.transfer.count() << ','
              << s.execution.count() << ',' << other.count() << '\n';
    }
  } else {
    timings << "iteration,pair_us\n" << std::fixed << std::setprecision(3);
    for (size_t i = 0; i < samples.size(); ++i)
      timings << i + 1 << ',' << Microseconds(samples[i].total).count() << '\n';
  }
  timings.close();
  if (!timings)
    throw std::runtime_error("Cannot write " + timings_path.string());
  return 0;
} catch (const std::exception &error) {
  std::cerr << "Unfused GEMM benchmark failed: " << error.what() << '\n';
  return 1;
}
