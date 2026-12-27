// One private CUDA translation unit. Borrow the original RL types and launch
// wrappers directly, with no second copy of the live ABI or emulator code.
#include "gbxcule_ppo_gemm.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <nvtx3/nvToolsExt.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#if GBXCULE_STATIC_RECOMPILER
#include <dlfcn.h>
#endif
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include "gbxcule_cuda.cu"
#undef D
#undef CHECK
#include "gbxcule_rl.cu"

namespace native_ppo {
using Clock = std::chrono::steady_clock;
uint64_t ns_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}
uint64_t wall_ns() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
}

// The shared-GPU benchmark inherits the open file description from flock.
// A segment boundary explicitly drains the stream before dropping ownership.
// Dedicated runs use segment=0 and have no waits inside an iteration.
struct Sharing {
    int fd = -1;
    // Opt-in for the standalone benchmark only. Bound this process's
    // active turn even if another workload preempts the GPU.
    bool guard = getenv("GB_PPO_GUARD") != nullptr;
    ~Sharing() { if (guard && fd >= 0) alarm(0); }
    uint64_t waited = 0;
    void find_lock() {
        struct stat lock{}, file{};
        if (!stat("/tmp/t3-gb10-gpu.lock", &lock))
            for (int i = 3; i < 1024; ++i)
                if (!fstat(i, &file) && file.st_ino == lock.st_ino && file.st_dev == lock.st_dev) {
                    fd = i;
                    if (guard) alarm(3);
                    return;
                }
    }
    void yield(cudaStream_t stream) {
        if (fd < 0) return;
        PPO(cudaStreamSynchronize(stream));
        auto start = Clock::now();
        if (guard) alarm(0);
        PPO(flock(fd, LOCK_UN));
        usleep(20000);
        while (flock(fd, LOCK_EX)) {
            if (errno != EINTR) throw -4;
        }
        if (guard) alarm(3);
        waited += ns_since(start);
    }
};

// No allocation after graph construction. Keep a byte count even on a
// unified-memory system where process VRAM counters may be unavailable.
struct Storage {
    std::vector<void *> allocations;
    size_t bytes = 0;
    template <class T> T *get(size_t n) {
        T *ptr{};
        PPO(cudaMalloc(&ptr, n * sizeof(T)));
        allocations.push_back(ptr);
        bytes += n * sizeof(T);
        return ptr;
    }
    ~Storage() { for (auto ptr : allocations) cudaFree(ptr); }
};
struct Result {
    float losses[5];
    U stats[25];
    double total[2], gae[2], variance[4];
    Counters counters;
    U trapped;
};

#if GBXCULE_STATIC_RECOMPILER
// The DGX runtime has OpenSSL 3 but does not require development headers.
// Resolve it only for the optional path. Missing provider means scalar.
bool verified_red(const B *rom, size_t bytes) {
    if (bytes != (1u << 20)) return false;
    void *lib = dlopen("libcrypto.so.3", RTLD_LOCAL | RTLD_LAZY);
    if (!lib) return false;
    using Hash = B *(*)(const B *, size_t, B *);
    auto hash = reinterpret_cast<Hash>(dlsym(lib, "SHA256"));
    B digest[32];
    bool match = hash && hash(rom, bytes, digest);
    dlclose(lib);
    constexpr char hex[] = "0123456789abcdef";
    for (U j = 0; match && j < 32; ++j)
        match = RED_SHA256[2*j] == hex[digest[j] >> 4] && RED_SHA256[2*j+1] == hex[digest[j] & 15];
    return match;
}
#endif

struct Trainer {
    decltype(&rl_emulate_grouped) emulate_live = rl_emulate_grouped;
    GbPpoConfig cfg;
    U n, t, batch, count;
    cudaStream_t s{};
    Storage mem;
    Network net;
    Sharing share;
    Rollout r{};
    gb_rl::Config post_cfg{};
    gb_rl::Episode *episodes{};
    gb_rl::Result *last{};
    uint16_t *snow{};
    B *initial{};
    float *bootstrap{};
    RlMachine start{}, live{};
    Result *out{};
    U *keys{}, *sorted{}, *ids{}, *order{}, *history{};
    size_t scratch_size = 0;
    void *scratch{};
    std::vector<cudaGraphExec_t> graphs;
    cudaGraphExec_t shuffle{}, update{}, finish{};
    uint64_t started = wall_ns(), first = 0;
    Clock::time_point turn{};
    bool profile = getenv("GB_PPO_PROFILE") != nullptr;

    explicit Trainer(GbPpoConfig c) : cfg(c), n(c.n), t(c.steps), batch(c.batch), count(n * t) {
        if (!n || n > 65536 || !t || t > 1024 || size_t(n) * (t + 1) > (1u << 22)
            || !batch || batch > (1u << 20) || count % batch || !c.epochs || !c.limit
            || c.segment > t || c.seed + n < c.seed) throw -1;
        if (const char *ts = getenv("GB_PPO_START_NS")) started = strtoull(ts, nullptr, 10);
        share.find_lock();
        if (cfg.segment && share.fd < 0) throw -4;
    }
    ~Trainer() {
        for (auto g : graphs) cudaGraphExecDestroy(g);
        if (shuffle) cudaGraphExecDestroy(shuffle);
        if (update) cudaGraphExecDestroy(update);
        if (finish) cudaGraphExecDestroy(finish);
        if (s) cudaStreamDestroy(s);
    }
    void zero(void *ptr, size_t bytes) { PPO(cudaMemsetAsync(ptr, 0, bytes, s)); }
    void upload(void *dst, const void *src, size_t bytes) {
        PPO(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s));
    }
    void carry(void *dst, const void *src, size_t bytes) {
        PPO(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, s));
    }
    RlMachine machine(U rows, B *rom, U banks) {
        RlMachine m{rows, banks, rom, mem.get<B>(rows * 16896ull), mem.get<B>(rows * 32768ull),
                    mem.get<B>(rows * 1024), mem.get<U>(rows * 60), mem.get<U>(1)};
        zero(m.serial, rows * 1024);
        zero(m.planes, rows * 240);
        zero(m.trapped, 4);
        return m;
    }
    void environment(const GbState *state, const B *rom, size_t bytes, const B *ram, const B *cart) {
#if GBXCULE_STATIC_RECOMPILER
        if (!state->boot && verified_red(rom, bytes)) emulate_live = rl_emulate_red;
#endif
        B *dev_rom = mem.get<B>(bytes);
        upload(dev_rom, rom, bytes);
        start = machine(1, dev_rom, bytes / 16384);
        live = machine(n, dev_rom, bytes / 16384);
        upload(start.planes, state, sizeof(GbState));
        upload(start.ram, ram, 16896);
        upload(start.cart, cart, 32768);
        initial = mem.get<B>(1440);
        post_cfg = {n, cfg.limit, 8192, 1, .01f, 5.f, 10.f, .05f, 0.f, 0.f, 0.f, 0, 0};
        episodes = mem.get<gb_rl::Episode>(n);
        last = mem.get<gb_rl::Result>(n);
        snow = mem.get<uint16_t>(n * 8192);
        zero(snow, size_t(n) * 8192 * 2);
        history = mem.get<U>(n);
        zero(history, n * 4);
        PPO(rl_render(s, &start, initial));
        PPO(rl_restore(s, &live, &start, r.pixels, initial, nullptr));
        PPO(rl_post(s, &post_cfg, live.ram, start.ram, episodes, snow, nullptr, r.senses, nullptr,
                    nullptr, out->stats, out->total, last));
    }
    void post(U from, U to) {
        // Pool the current image before emulation. The packed buffer can
        // then be overwritten directly by the next frame, including reset.
        B *p = r.pixels;
        PPO(rl_render(s, &live, p));
        PPO(rl_post(s, &post_cfg, live.ram, start.ram, episodes, snow, r.actions + from,
                    r.senses + to * 48, r.rewards + from, r.done + from, out->stats, out->total, last));
        PPO(rl_restore(s, &live, &start, p, initial, r.done + from));
    }
    void snapshot(const std::string &path) {
        // Lane-major 32K snapshot exported by bench_native_ppo.py. Stage small
        // chunks in ordinary memory, transposing just the 60 state planes.
        constexpr U lanes = 32768;
        if (n > lanes || cfg.isolated) throw -5;
        std::ifstream f(path, std::ios::binary);
        f.exceptions(std::ios::failbit | std::ios::badbit);
        std::vector<U> words(60 * n), planes(60 * n);
        f.read(reinterpret_cast<char *>(words.data()), n * 240);
        for (U i = 0; i < n; ++i)
            for (U j = 0; j < 60; ++j) planes[j * n + i] = words[i * 60 + j];
        upload(live.planes, planes.data(), n * 240);
        f.seekg((lanes - n) * 240, std::ios::cur);
        std::vector<B> buffer(1024 * 32768);
        auto field = [&](B *dst, U size) {
            for (U i = 0; i < n; i += 1024) {
                U bytes = std::min(1024u, n - i) * size;
                f.read(reinterpret_cast<char *>(buffer.data()), bytes);
                upload(dst + size_t(i) * size, buffer.data(), bytes);
                PPO(cudaStreamSynchronize(s));
            }
            f.seekg((lanes - n) * size, std::ios::cur);
        };
        field(live.ram, 16896);
        field(live.cart, 32768);
        field(live.serial, 1024);
        zero(r.actions, n);
        post(0, 0);
    }
    void allocate() {
        size_t obs = count + n;
        r = {mem.get<B>(size_t(std::max(n, batch)) * 1440), mem.get<B>(count), mem.get<B>(count),
             mem.get<float>(obs * 48), mem.get<float>(count), mem.get<float>(count),
             mem.get<float>(count), mem.get<float>(count), mem.get<float>(count),
             mem.get<BF>(obs * 360), mem.get<U>(n)};
        bootstrap = mem.get<float>(n);
        out = mem.get<Result>(1);
        zero(out, sizeof(Result));
        net.counters = &out->counters;
        U rows = std::max(n, batch);
        net.b = {mem.get<BF>(batch * 360), mem.get<BF>(rows * 96), mem.get<BF>(rows * 192),
                 mem.get<BF>(rows * 128), mem.get<BF>(rows * 18), mem.get<BF>(batch * 18),
                 mem.get<BF>(batch * 128), mem.get<BF>(batch * 192), mem.get<BF>(batch * 96),
                 mem.get<uchar4>(rows), mem.get<B>(batch), mem.get<float>(rows * 9),
                 mem.get<float>(batch * 9), mem.get<float>(batch), mem.get<float>(batch),
                 mem.get<float>(batch)};
        net.bias_partials = mem.get<float>(BIASES * grid(batch));
        net.opt = {mem.get<float>(PARAMS), mem.get<float>(PARAMS), mem.get<float>(PARAMS),
                   mem.get<float>(PARAMS), mem.get<float>(grid(PARAMS)), mem.get<BF>(PARAMS),
                   mem.get<BF>(PARAMS)};
        zero(net.opt.m, PARAMS * 4);
        zero(net.opt.v, PARAMS * 4);
        keys = mem.get<U>(count);
        sorted = mem.get<U>(count);
        ids = mem.get<U>(count);
        order = mem.get<U>(count);
        sort(count, false);
        size_t bytes = scratch_size;
        sort(n, true);
        scratch_size = std::max(bytes, scratch_size);
        scratch = mem.get<B>(std::max(scratch_size, Network::space));
        net.init(s, scratch, n, batch);
    }
    void weights(const B *data, size_t bytes) {
        if (bytes) {
            if (bytes != PARAMS * 4) throw -2;
            upload(net.opt.param, data, bytes);
        } else {
            std::mt19937 engine(cfg.seed);
            std::vector<float> w(PARAMS);
            auto init = [&](U begin, U end, U fan) {
                float bound = 1.f / sqrtf(float(fan));
                std::uniform_real_distribution<float> uniform(-bound, bound);
                for (U j = begin; j < end; ++j) w[j] = uniform(engine);
            };
            std::normal_distribution<float> normal;
            init(VW, MAP, 360);
            for (U j = MAP; j < RW; ++j) w[j] = normal(engine);
            init(RW, FW, 96);
            init(FW, HW, 192);
            init(HW, PARAMS, 128);
            upload(net.opt.param, w.data(), PARAMS * 4);
            PPO(cudaStreamSynchronize(s));
        }
        cast_weights<<<grid(PARAMS), block, 0, s>>>(net.opt);
    }
    void sort(U rows, bool schedule) {
        // argsort(int32, stable=True) orders the map byte as signed.
        // Flip the sign bit by giving CUB signed keys for the live sort.
        if (schedule)
            PPO(cub::DeviceRadixSort::SortPairs(scratch, scratch_size, (int *)history, (int *)sorted,
                                                ids, order, int(rows), 0, 32, s));
        else
            PPO(cub::DeviceRadixSort::SortPairs(scratch, scratch_size, keys, sorted, ids, order,
                                                int(rows), 0, 32, s));
    }
    void permutation() {
        keys_for_epoch<<<grid(count), block, 0, s>>>(count, cfg.seed, net.counters, keys, ids);
        sort(count, false);
    }
    void rollout(U begin, U end) {
        if (!begin) zero(out, offsetof(Result, counters));
        for (U i = begin; i < end; ++i) {
            U j = i * n;
            PPO(rl_unpack(s, n * 360, reinterpret_cast<U *>(r.pixels),
                          r.pooled + j * 360, 1));
            net.forward<false>(n, r, j, nullptr);
            PPO(rl_sample(s, n, net.b.head, r.rng, r.actions + j, r.logp + j, r.values + j));
            if (cfg.isolated) continue;
            PPO(rl_work_keys(s, n, live.planes, live.ram, r.actions + j, history));
            sort(n, true);
            PPO(emulate_live(s, &live, r.actions + j, order, 24, 8, history));
            post(j, j + n);
        }
        if (end != t) return;
        PPO(rl_unpack(s, n * 360, reinterpret_cast<U *>(r.pixels),
                      r.pooled + count * 360, 1));
        net.forward<false>(n, r, count, nullptr, bootstrap);
        advantages();
    }
    void advantages() {
        if (!cfg.isolated && cfg.reward_scale != 1.f)
            scale_rewards<<<grid(count), block, 0, s>>>(count, r.rewards, cfg.reward_scale);
        // Python multiplies the two double-precision settings before the
        // FFI converts decay to float. Rounding both operands first costs an ULP.
        PPO(rl_gae(s, n, t, r.rewards, r.values, r.done, bootstrap, float(cfg.gamma),
                   float(cfg.gamma * cfg.lambda_), r.adv, r.ret, out->gae, 1));
    }
    void minibatch(const U *indices) {
        net.forward<true>(batch, r, 0, indices);
        auto &b = net.b;
        PPO(rl_ppo(s, batch, b.head, b.actions, b.logp, b.adv, b.ret, cfg.clip, cfg.value_coef,
                   cfg.entropy_coef, b.dhead, out->losses));
        net.backward(cfg);
    }
    template <typename F> cudaGraphExec_t capture(F fn) {
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        PPO(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        try {
            fn();
            PPO(cudaGetLastError());
        } catch (...) {
            cudaStreamEndCapture(s, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        PPO(cudaStreamEndCapture(s, &graph));
        auto code = cudaGraphInstantiate(&exec, graph, 0);
        cudaGraphDestroy(graph);
        PPO(code);
        return exec;
    }
    void setup(const GbState *state, const B *rom, size_t bytes, const B *ram, const B *cart,
               const B *w, size_t size, const std::string &path) {
        PPO(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        allocate();
        environment(state, rom, bytes, ram, cart);
        weights(w, size);
        if (!path.empty()) snapshot(path);
        if (cfg.isolated) {
            for (U i = 1; i <= t; ++i) {
                carry(r.senses + i * n * 48, r.senses, n * 48 * 4);
            }
        }
        init_inputs<<<grid(count), block, 0, s>>>(r, cfg);
        keys_for_epoch<<<grid(count), block, 0, s>>>(count, cfg.seed, net.counters, keys, ids);
        PPO(cudaStreamSynchronize(s));
        U width = cfg.segment ? cfg.segment : t;
        for (U i = 0; i < t; i += width)
            graphs.push_back(capture([&] { rollout(i, std::min(i + width, t)); }));
        shuffle = capture([&] { permutation(); });
        update = capture([&] { minibatch(order); });
        finish = capture([&] {
            carry(r.senses, r.senses + count * 48, n * 48 * 4);
            carry(&out->trapped, live.trapped, 4);
            variance<<<grid(count), block, 0, s>>>(count, r.ret, r.values, out->variance);
        });
    }
    void iterate(GbPpoMetrics &m) {
        if (!cfg.isolated || !first || ns_since(turn) > 1800000000ull) {
            share.yield(s);
            turn = Clock::now();
        }
        auto before = Clock::now();
        uint64_t wait = share.waited;
        if (profile) nvtxRangePushA("native PPO enqueue");
        for (size_t i = 0; i < graphs.size(); ++i) {
            if (i) share.yield(s);
            PPO(cudaGraphLaunch(graphs[i], s));
        }
        for (U epoch = 0; epoch < cfg.epochs; ++epoch) {
            PPO(cudaGraphLaunch(shuffle, s));
            for (U i = 0; i < count; i += batch) PPO(cudaGraphLaunch(update, s));
        }
        PPO(cudaGraphLaunch(finish, s));
        if (profile) nvtxRangePop();
        Result h{};
        PPO(cudaMemcpyAsync(&h, out, sizeof(h), cudaMemcpyDeviceToHost, s));
        PPO(cudaStreamSynchronize(s));
        m.active_ns = ns_since(before) - (share.waited - wait);
        if (!first) first = wall_ns() - started - share.waited;
        m.first_ns = first;
        m.gpu_bytes = mem.bytes;
        struct rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        m.rss_kib = usage.ru_maxrss;
        m.trapped = h.trapped;
        m.resets = h.stats[2];
        m.updates = h.counters.step;
        m.grad_norm = h.counters.norm;
        float updates = float(cfg.epochs * (count / batch));
        m.policy = h.losses[0] / updates;
        m.value = h.losses[1] / updates;
        m.entropy = h.losses[2] / updates;
        m.clip_fraction = h.losses[3] / updates;
        m.kl = h.losses[4] / updates;
        m.reward = float(h.total[0]);
        auto var = [&](int i) {
            double mean = h.variance[i] / count;
            return h.variance[i + 1] / count - mean * mean;
        };
        m.explained = float(1. - var(2) / std::max(1.e-8, var(0)));
    }
    void save_weights(const std::string &output) {
        PPO(cudaStreamSynchronize(s));
        std::vector<float> values(PARAMS);
        PPO(cudaMemcpy(values.data(), net.opt.param, PARAMS * sizeof(float), cudaMemcpyDeviceToHost));
        std::ofstream file(output, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.write(reinterpret_cast<const char *>(values.data()), PARAMS * sizeof(float));
    }
    void verify(const std::string &input, const std::string &output) {
        // Fixed tensors in rollout order. Replay the actual captured update
        // with identity indices, and read out all tensors only afterwards.
        std::ifstream f(input, std::ios::binary);
        f.exceptions(std::ios::failbit | std::ios::badbit);
        if (count != batch) throw -5;
        std::vector<B> raw(size_t(batch) * (1440 + 48 * 4 + 2 + 3 * 4) + n * 4);
        f.read(reinterpret_cast<char *>(raw.data()), raw.size());
        if (f.peek() != EOF) throw -5;
        const B *ptr = raw.data();
        auto read = [&](void *dst, U stride) {
            upload(dst, ptr, size_t(batch) * stride);
            ptr += size_t(batch) * stride;
        };
        read(r.pixels, 1440);
        read(r.senses, 48 * 4);
        read(r.actions, 1);
        read(r.logp, 4);
        read(r.rewards, 4);
        read(r.values, 4);
        read(r.done, 1);
        upload(bootstrap, ptr, n * 4);
        advantages();
        PPO(rl_unpack(s, batch * 360, reinterpret_cast<U *>(r.pixels), r.pooled, 1));
        carry(order, ids, 4 * batch);
        PPO(cudaGraphLaunch(update, s));
        PPO(cudaStreamSynchronize(s));
        std::ofstream file(output, std::ios::binary);
        file.exceptions(std::ios::failbit | std::ios::badbit);
        auto write = [&](const float *src, U num) {
            std::vector<float> values(num);
            PPO(cudaMemcpy(values.data(), src, num * sizeof(float), cudaMemcpyDeviceToHost));
            file.write(reinterpret_cast<char *>(values.data()), num * sizeof(float));
        };
        write(r.adv, batch);
        write(r.ret, batch);
        write(net.b.head, batch * 9);
        write(out->losses, 5);
        write(net.opt.grad, PARAMS);
        write(static_cast<const float *>(net.workspace), PARAMS);
        write(net.opt.param, PARAMS);
    }
};

template <class F> int guard(F fn) {
    try { fn(); return 0; }
    catch (int code) { return code; }
    catch (const std::exception &e) { fprintf(stderr, "PPO failed: %s\n", e.what()); return -6; }
    catch (...) { return -7; }
}
std::string path(const B *p, size_t bytes) {
    return bytes ? std::string(reinterpret_cast<const char *>(p), bytes) : std::string();
}
} // namespace native_ppo

extern "C" int gb_ppo_create(uint64_t *handle, const GbPpoConfig *cfg, const GbState *state,
                             const uint8_t *rom, size_t bytes, const uint8_t *ram, size_t nr,
                             const uint8_t *cart, size_t nc, const uint8_t *weights, size_t nw,
                             const uint8_t *snapshot, size_t ns) {
    if (!handle || !cfg || !state || !bytes || bytes % 16384 || nr != 16896 || nc != 32768) return -1;
    return native_ppo::guard([&] {
        auto p = std::make_unique<native_ppo::Trainer>(*cfg);
        p->setup(state, rom, bytes, ram, cart, weights, nw, native_ppo::path(snapshot, ns));
        *handle = reinterpret_cast<uint64_t>(p.release());
    });
}
extern "C" int gb_ppo_iterate(uint64_t handle, GbPpoMetrics *metrics) {
    if (!handle || !metrics) return -1;
    return native_ppo::guard([&] { reinterpret_cast<native_ppo::Trainer *>(handle)->iterate(*metrics); });
}
extern "C" int gb_ppo_save_weights(uint64_t handle, const uint8_t *output, size_t no) {
    if (!handle || !output || !no) return -1;
    return native_ppo::guard([&] {
        reinterpret_cast<native_ppo::Trainer *>(handle)->save_weights(native_ppo::path(output, no));
    });
}
extern "C" int gb_ppo_verify(uint64_t handle, const uint8_t *input, size_t ni,
                             const uint8_t *output, size_t no) {
    if (!handle || !ni || !no) return -1;
    return native_ppo::guard([&] {
        reinterpret_cast<native_ppo::Trainer *>(handle)->verify(native_ppo::path(input, ni),
                                                               native_ppo::path(output, no));
    });
}
extern "C" void gb_ppo_destroy(uint64_t handle) {
    delete reinterpret_cast<native_ppo::Trainer *>(handle);
}
