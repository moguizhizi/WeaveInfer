#include "checkpoint_index.h"
#include "weight_trace.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <future>
#include <numeric>
#include <thread>

namespace weaveinfer::distributed::checkpoint {
namespace {

/** 计算首维以外的行宽。三维卷积 [C, G, K] 保留整个 [G, K] 核。 */
uint64_t Width(const std::vector<uint64_t> &shape) {
    Require(!shape.empty() && shape.size() <= 3 && shape.front(), "invalid local tensor rank or rows");
    uint64_t columns = 1;
    for (size_t i = 1; i < shape.size(); ++i) columns = Multiply(columns, shape[i]);
    Require(columns, "empty tensor row");
    return columns;
}

/** 读取前按实际源索引复核所有段，避免依赖调用方提供的分配长度和偏移。 */
uint64_t Validate(const Sources &sources, const ShardTensorPlan &tensor) {
    const auto columns = Width(tensor.shape);
    const auto item = ItemSize(tensor.dtype);
    uint64_t rows = 0;
    for (const auto &slice : tensor.slices) {
        const auto &source = sources.at(slice.source);
        const auto width = Width(source.shape);
        Require(source.dtype == tensor.dtype, "mixed fused dtype: " + tensor.name);
        Require(source.bytes == Multiply(Multiply(width, source.shape[0]), item) &&
                source.offset <= source.fileSize && source.bytes <= source.fileSize - source.offset,
                "source range mismatch: " + slice.source);
        Require(slice.rowBegin < slice.rowEnd && slice.rowEnd <= source.shape[0] &&
                slice.columnBegin < slice.columnEnd && slice.columnEnd <= width &&
                slice.columnEnd - slice.columnBegin == columns, "invalid slice: " + tensor.name);
        if (source.shape.size() == 3 || tensor.shape.size() == 3)
            Require(source.shape.size() == 3 && tensor.shape.size() == 3 &&
                    source.shape[1] == tensor.shape[1] && source.shape[2] == tensor.shape[2],
                    "incomplete convolution kernel: " + tensor.name);
        const auto count = slice.rowEnd - slice.rowBegin;
        Require(count <= tensor.shape[0] - rows, "merged shape mismatch: " + tensor.name);
        rows += count;
    }
    Require(rows == tensor.shape[0], "merged shape mismatch: " + tensor.name);
    return Multiply(Multiply(rows, columns), item);
}

} // namespace

void CheckWeightCapacity(const std::string &model, uint64_t required, uint64_t available, uint64_t total) {
    Require(available <= total, "invalid free GPU memory report");
    if (required > available)
        throw std::runtime_error(model + " device weights exceed free GPU memory: required_bytes=" +
            std::to_string(required) + "; free_bytes=" + std::to_string(available) +
            "; total_bytes=" + std::to_string(total));
}

ShardTensorPlan MakeTensor(const Sources &sources, std::string name, std::vector<uint64_t> shape,
                           std::vector<ShardSlice> slices, bool zero) {
    Require(!slices.empty(), "empty slice list: " + name);
    const auto &dtype = sources.at(slices.front().source).dtype;
    ShardTensorPlan tensor{std::move(name), dtype, std::move(shape), std::move(slices), 0, zero};
    tensor.bytes = Validate(sources, tensor);
    return tensor;
}

LoadedShardTensor ReadTensor(const Sources &sources, const ShardTensorPlan &tensor, uint64_t limit, int rank) {
    Require(tensor.bytes == Validate(sources, tensor), "internal output size mismatch: " + tensor.name);
    Require(tensor.bytes <= limit && tensor.bytes <= std::numeric_limits<size_t>::max(),
            "allocation limit exceeded: " + tensor.name);
    LoadedShardTensor result;
    result.data.resize(static_cast<size_t>(tensor.bytes), 0);
    if (tensor.zeroFill) return result;

    const auto item = ItemSize(tensor.dtype);
    const char *trace = std::getenv("WEAVEINFER_WEIGHT_OFFLOAD_TRACE");
    const bool traceReads = trace && std::string(trace) == "1";
    using Clock = std::chrono::steady_clock;
    for (const auto &slice : tensor.slices) {
        const auto &source = sources.at(slice.source);
        Require(fs::file_size(source.file) == source.fileSize, "source file size changed: " + source.file.string());
        auto started = traceReads ? Clock::now() : Clock::time_point{};
        std::ifstream stream(source.file, std::ios::binary);
        Require(stream.is_open(), "cannot open " + source.file.string());
        const uint64_t stride = Width(source.shape) * item;
        const uint64_t rowBytes = (slice.columnEnd - slice.columnBegin) * item;
        const uint64_t step = rowBytes == stride ? slice.rowEnd - slice.rowBegin : 1;
        const uint64_t bytes = step * rowBytes;
        if (traceReads) {
            WriteWeightTrace("[weight-slice] rank=%d name=%s offset=%llu rows=%llu stride=%llu width=%llu\n",
                             rank, slice.source.c_str(),
                             static_cast<unsigned long long>(source.offset + slice.rowBegin * stride +
                                                             slice.columnBegin * item),
                             static_cast<unsigned long long>(slice.rowEnd - slice.rowBegin),
                             static_cast<unsigned long long>(stride), static_cast<unsigned long long>(rowBytes));
        }
        for (uint64_t row = slice.rowBegin; row < slice.rowEnd; row += step) {
            const uint64_t offset = source.offset + row * stride + slice.columnBegin * item;
            ReadAt(stream, offset, result.data.data() + result.bytesRead, bytes);
            result.bytesRead += bytes;
        }
        if (traceReads) {
            auto ns = [](Clock::time_point at) {
                return static_cast<long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    at.time_since_epoch()).count());
            };
            WriteWeightTrace("[weight-read] rank=%d thread=%zu start_ns=%lld end_ns=%lld file=%s name=%s\n",
                             rank, std::hash<std::thread::id>{}(std::this_thread::get_id()),
                             ns(started), ns(Clock::now()), source.file.c_str(), tensor.name.c_str());
        }
    }
    Require(result.bytesRead == tensor.bytes, "incomplete output: " + tensor.name);
    return result;
}

std::vector<size_t> ReadOrder(const Sources &sources, const std::vector<ShardTensorPlan> &tensors) {
    std::map<fs::path, size_t> counts;
    std::vector<size_t> rounds;
    rounds.reserve(tensors.size());
    for (const auto &tensor : tensors) {
        const auto &file = sources.at(tensor.slices.at(0).source).file;
        rounds.push_back(counts[file]++);
    }
    if (counts.size() <= 1) return {};

    std::vector<size_t> order(tensors.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rounds[a] < rounds[b]; });
    return order;
}

uint64_t LoadParallel(size_t count, size_t readers, const std::vector<size_t> &order,
                      const std::function<uint64_t(size_t)> &load) {
    Require(count && readers && readers <= 32, "invalid tensor or reader count");
    if (!order.empty()) {
        Require(order.size() == count, "incomplete weight read order");
        std::vector<bool> seen(count, false);
        for (auto i : order) {
            Require(i < count && !seen[i], "invalid weight read order");
            seen[i] = true;
        }
    }

    readers = std::min(count, readers);
    std::atomic<size_t> next{readers};
    std::atomic<bool> stopping{false};
    auto read = [&](size_t task) {
        uint64_t bytes = 0;
        try {
            while (task < count && !stopping.load(std::memory_order_relaxed)) {
                const auto part = load(order.empty() ? task : order[task]);
                Require(part <= UINT64_MAX - bytes, "weight read count overflow");
                bytes += part;
                task = next.fetch_add(1, std::memory_order_relaxed);
            }
        } catch (...) {
            stopping = true;
            throw;
        }
        return bytes;
    };

    // 先给每个线程分配一个任务，其余动态领取。异常展开时 async 的 future 先于共享状态销毁并等待退出。
    std::vector<std::future<uint64_t>> jobs;
    for (size_t i = 1; i < readers; ++i) jobs.emplace_back(std::async(std::launch::async, read, i));
    uint64_t total = read(0);
    for (auto &job : jobs) {
        const auto bytes = job.get();
        Require(bytes <= UINT64_MAX - total, "weight read count overflow");
        total += bytes;
    }
    return total;
}

} // namespace weaveinfer::distributed::checkpoint
