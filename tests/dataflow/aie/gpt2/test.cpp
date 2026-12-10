// Copyright Allo authors. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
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
constexpr size_t head_width = 64;
constexpr std::array<int, 5> supported_lengths{64, 128, 256, 512, 1024};

std::vector<char> read_binary(const fs::path &path, size_t expected_bytes = 0) {
  const auto bytes = fs::file_size(path);
  if (bytes == 0 || (expected_bytes && bytes != expected_bytes))
    throw std::runtime_error("Unexpected file size for " + path.string());
  std::vector<char> contents(bytes);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(contents.data(), contents.size()))
    throw std::runtime_error("Cannot read " + path.string());
  return contents;
}

using Bytes = std::vector<char>;

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct Sample {
  int64_t start{}, stop{}, context{}, prepare{}, transfer{}, execution{};
  int64_t total() const { return stop - start; }
};

// Registration and file I/O happen once, independently of context lifetime.
struct Program {
  std::string name;
  xrt::uuid id;
  Bytes code;
  uint32_t words;

  Program(xrt::device &device, const fs::path &project)
      : name(project.filename().string()),
        id(device.register_xclbin(
            xrt::xclbin((project / "build/final.xclbin").string()))),
        code(read_binary(project / "insts.txt")) {
    const auto count = code.size() / sizeof(uint32_t);
    if (code.size() % sizeof(uint32_t) ||
        count > std::numeric_limits<uint32_t>::max())
      throw std::runtime_error("Invalid instruction word count in " + name);
    words = static_cast<uint32_t>(count);
  }
};

struct Stage {
  xrt::device &device;
  const Program &program;
  xrt::hw_context context;
  xrt::kernel kernel;
  xrt::bo instructions;
  Stage(xrt::device &dev, const Program &program, Sample &sample)
      : device(dev), program(program) {
    const auto start = now_ns();
    context = xrt::hw_context(dev, program.id);
    kernel = xrt::kernel(context, "MLIR_AIE");
    const auto bound = now_ns();
    sample.context += bound - start;
    instructions = xrt::bo(dev, program.code.size(), xrt::bo::flags::cacheable,
                           kernel.group_id(1));
    instructions.write(program.code.data());
    instructions.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    sample.prepare += now_ns() - bound;
  }

  xrt::bo buffer(int port, size_t bytes) const {
    return xrt::bo(device, bytes, xrt::bo::flags::host_only,
                   kernel.group_id(port));
  }

  template <typename... Buffers>
  void execute(Sample &sample, const Buffers &...buffers) {
    const auto start = now_ns();
    auto run = kernel(uint64_t{3}, instructions, program.words, buffers...);
    const auto state = run.wait();
    sample.stop = now_ns();
    if (!sample.start)
      sample.start = start;
    sample.execution += sample.stop - start;
    if (state != ERT_CMD_STATE_COMPLETED)
      throw std::runtime_error(program.name + " returned XRT state " +
                               std::to_string(state));
  }
};

int parse_count(std::string_view value, int minimum, std::string_view name) {
  int count = 0;
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, count);
  if (parsed.ec != std::errc{} || parsed.ptr != end || count < minimum)
    throw std::runtime_error("Invalid " + std::string(name) + ": " +
                             std::string(value));
  return count;
}

void upload(xrt::bo &buffer, const std::vector<char> &data) {
  buffer.write(data.data());
  buffer.sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

void download(xrt::bo &buffer, Bytes &data) {
  buffer.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
  buffer.read(data.data());
}

// Fresh consumers allocate their own BOs. V is an original operand and is
// prepared with the final GEMM; only intermediate copies count as transfers.
struct Consumer {
  Stage stage;
  xrt::bo input, output, value;

  Consumer(xrt::device &device, const Program &program, Sample &sample,
           size_t intermediate_bytes, const Bytes *v)
      : stage(device, program, sample) {
    const auto start = now_ns();
    input = stage.buffer(3, intermediate_bytes);
    output = stage.buffer(4, v ? v->size() : intermediate_bytes);
    if (v) {
      value = stage.buffer(5, v->size());
      upload(value, *v);
    }
    sample.prepare += now_ns() - start;
  }
};

void report_phases(const fs::path &path, const std::vector<Sample> &samples) {
  std::ofstream csv(path);
  csv << "iteration,total_ns,context_ns,prepare_ns,transfer_ns,execution_ns,"
         "other_ns\n";
  for (size_t i = 0; i < samples.size(); ++i) {
    const auto &s = samples[i];
    const auto other =
        s.total() - s.context - s.prepare - s.transfer - s.execution;
    csv << i + 1 << ',' << s.total() << ',' << s.context << ',' << s.prepare
        << ',' << s.transfer << ',' << s.execution << ',' << other << '\n';
  }
  csv.close();
  if (!csv)
    throw std::runtime_error("Cannot write " + path.string());
}

void report_timings(const fs::path &path, std::vector<int64_t> &samples) {
  std::ofstream csv(path);
  csv << "iteration,dispatch_to_completion_us\n";
  for (size_t i = 0; i < samples.size(); ++i)
    csv << i + 1 << ',' << samples[i] << '\n';
  csv.close();
  if (!csv)
    throw std::runtime_error("Cannot write " + path.string());

  std::sort(samples.begin(), samples.end());
  const size_t count = samples.size();
  const double mean =
      std::accumulate(samples.begin(), samples.end(), 0.0) / count;
  const double median = (samples[(count - 1) / 2] + samples[count / 2]) / 2.0;
  const auto p95 = samples[static_cast<size_t>(std::ceil(0.95 * count)) - 1];
  std::cout << std::fixed << std::setprecision(2)
            << "Avg NPU execution time: " << mean << "us\n"
            << "Min NPU execution time: " << samples.front() << "us\n"
            << "Median: " << median << "us, p95: " << p95 << "us (" << count
            << " four-kernel passes)\n";
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 6 && argc != 7 && argc != 9) {
    std::cerr << "Usage: " << argv[0]
              << " PROJECT_ROOT WARMUP ITERS OUTPUT_BF16 TIMINGS_CSV"
                 " [N [fresh|resident INPUT_DIR]]\n";
    return 2;
  }
  const fs::path root = argv[1];
  const int warmup = parse_count(argv[2], 0, "warmup count");
  const int iterations = parse_count(argv[3], 1, "iteration count");
  const int n = argc >= 7 ? parse_count(argv[6], 1, "sequence length") : 1024;
  const bool detailed = argc == 9;
  const std::string_view mode = detailed ? argv[7] : "resident";
  if (mode != "fresh" && mode != "resident")
    throw std::runtime_error("Mode must be fresh or resident");
  if (std::find(supported_lengths.begin(), supported_lengths.end(), n) ==
      supported_lengths.end())
    throw std::runtime_error("N must be 64, 128, 256, 512, or 1024");
  const size_t input_bytes = n * head_width * sizeof(uint16_t);
  const size_t score_bytes = static_cast<size_t>(n) * n * sizeof(uint16_t);
  const fs::path inputs = detailed ? fs::path(argv[8]) : root;
  const auto query = read_binary(
      inputs / (detailed ? "input0.data" : "attn_score.prj/input0.data"),
      input_bytes);
  const auto key_transposed = read_binary(
      inputs / (detailed ? "input1.data" : "attn_score.prj/input1.data"),
      input_bytes);
  const auto value =
      read_binary(inputs / (detailed ? "input2.data" : "gemm.prj/input1.data"),
                  input_bytes);
  Bytes output(input_bytes);

  xrt::device device(0);
  const Program score_program(device, root / "attn_score.prj");
  const std::array<Program, 3> downstream{{
      {device, root / "scaling.prj"},
      {device, root / "softmax.prj"},
      {device, root / "gemm.prj"},
  }};
  Sample setup;
  Stage score(device, score_program, setup);
  auto q = score.buffer(3, input_bytes);
  auto kt = score.buffer(5, input_bytes);
  auto scores_or_weights = score.buffer(4, score_bytes);
  upload(q, query);
  upload(kt, key_transposed);

  std::vector<Sample> samples;
  samples.reserve(iterations);
  auto profile = [&](auto run_pass) {
    for (int i = 0; i < warmup; ++i)
      run_pass(false);
    for (int i = 0; i < iterations; ++i)
      samples.push_back(run_pass(i == iterations - 1));
  };

  if (mode == "resident") {
    Stage scale(device, downstream[0], setup);
    Stage softmax(device, downstream[1], setup);
    Stage gemm(device, downstream[2], setup);
    auto scaled_scores = scale.buffer(4, score_bytes);
    auto v = gemm.buffer(5, input_bytes);
    auto x = gemm.buffer(4, input_bytes);
    upload(v, value);
    profile([&](bool save_output) {
      Sample sample;
      score.execute(sample, q, scores_or_weights, kt);
      scale.execute(sample, scores_or_weights, scaled_scores);
      softmax.execute(sample, scaled_scores, scores_or_weights);
      gemm.execute(sample, scores_or_weights, x, v);
      if (save_output)
        download(x, output);
      return sample;
    });
  } else {
    Bytes intermediate(score_bytes);
    profile([&](bool save_output) {
      Sample sample;
      std::array<std::optional<Consumer>, 3> consumers;
      xrt::bo *previous = &scores_or_weights;
      score.execute(sample, q, *previous, kt);
      for (size_t i = 0; i < consumers.size(); ++i) {
        const auto read_start = now_ns();
        download(*previous, intermediate);
        sample.transfer += now_ns() - read_start;
        const bool last = i == consumers.size() - 1;
        auto &next = consumers[i].emplace(device, downstream[i], sample,
                                          score_bytes, last ? &value : nullptr);
        const auto upload_start = now_ns();
        upload(next.input, intermediate);
        sample.transfer += now_ns() - upload_start;
        if (last)
          next.stage.execute(sample, next.input, next.output, next.value);
        else
          next.stage.execute(sample, next.input, next.output);
        previous = &next.output;
      }
      if (save_output)
        download(*previous, output);
      return sample;
    });
  }

  std::ofstream result(argv[4], std::ios::binary);
  result.write(output.data(), output.size());
  result.close();
  if (!result)
    throw std::runtime_error("Cannot write " + std::string(argv[4]));
  if (detailed) {
    report_phases(argv[5], samples);
  } else {
    std::vector<int64_t> microseconds;
    for (const auto &s : samples)
      microseconds.push_back(s.total() / 1000);
    report_timings(argv[5], microseconds);
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << "Attention benchmark failed: " << error.what() << '\n';
  return 1;
}
