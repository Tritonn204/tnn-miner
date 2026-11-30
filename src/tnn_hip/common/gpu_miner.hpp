#pragma once
#include "hip_algo_registry.hpp"
#include "gpu_submit_queue.hpp"
#include "gpu_job_mailbox.hpp"
#include "tnn_log.hpp"
#include "../../coins/miners.hpp"
#include <atomic>
#include <thread>
#include <mutex>
#include <random>
#include <optional>
#include <condition_variable>

// Callback type for algo-specific solution processing.
// Receives (hash, nonce, gpu_id, job_snapshot) and returns a GPUSubmitEntry
// to queue for submission, or std::nullopt to skip (e.g. CPU verification failed).
using SolutionBuilder = std::function<
    std::optional<GPUSubmitEntry>(const uint8_t* hash, uint64_t nonce, int gpu_id, const JobSnapshot& job_snapshot)
>;

using BatchSolutionBuilder = std::function<std::vector<GPUSubmitEntry>(
    const BatchResult&, int gpu_id, const JobSnapshot&)>;

class GPUMiner {
public:
    void set_completed_observer(std::function<void(uint64_t, double)> observer) {
        completed_observer_ = std::move(observer); // Set before start().
    }
    GPUMiner(const std::string& algo_name, int device_id = 0)
        : device_id_(device_id), running_(false) {

        TNN_LOG_TRACE("[TRACE] GPUMiner: Constructor for algo='%s', device=%d\n", algo_name.c_str(), device_id);

        algo_ = AlgoRegistry::instance().create(algo_name, device_id);
        if (!algo_) {
            throw std::runtime_error("Unknown algorithm: " + algo_name);
        }

        TNN_LOG_TRACE("[TRACE] GPUMiner: Algorithm instance created\n");
    }

    bool initialize() {
        TNN_LOG_TRACE("[TRACE] GPUMiner: Calling algo_->initialize()\n");

        bool result = algo_->initialize(device_id_);

        TNN_LOG_TRACE("[TRACE] GPUMiner: algo_->initialize() returned %s\n", result ? "true" : "false");

        return result;
    }

    void set_work(const uint8_t* work_template, uint64_t difficulty) {
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            memcpy(current_work_, work_template, algo_->get_config().template_size);
        }
        current_difficulty_.store(difficulty, std::memory_order_release);
        work_updated_.store(true, std::memory_order_release);

        static bool logged_template = false;
        if (!logged_template) {
            if (tnn_log_enabled(TnnLogLevel::Debug)) {
                printf("\n[DEBUG] Work template set (GPU %d):\n  ", device_id_);
                for (int i = 0; i < 112; i++) {
                    printf("%02x", work_template[i]);
                    if ((i+1) % 32 == 0) printf("\n  ");
                }
                printf("\n  Difficulty: %llu\n", (unsigned long long)difficulty);
                fflush(stdout);
            }
            logged_template = true;
        }
    }

    // Publish after start(). The worker copies all fields under one lock.
    // Do not mix this API with the legacy piecemeal setters for the same job.
    void publish_job(JobSnapshot snapshot) {
        if (snapshot.work_template.size() != algo_->get_config().template_size ||
            snapshot.algo_id != algo_->get_config().algo_id) {
            throw std::invalid_argument("Job snapshot does not match GPU algorithm");
        }
        const bool is_dev = snapshot.is_dev;
        const bool is_kawpow = snapshot.algo_id == ALGO_KAWPOW;
        const auto period = static_cast<int64_t>(snapshot.block_height / 3);
        published_jobs_.publish(std::move(snapshot));
        if (!is_dev && is_kawpow) {
            user_period_.store(period, std::memory_order_release);
        }
        if (is_dev) {
            dev_work_valid_.store(true, std::memory_order_release);
        } else {
            work_updated_.store(true, std::memory_order_release);
        }
    }

    void set_dev_work(const uint8_t* work_template, uint64_t difficulty) {
        {
            std::lock_guard<std::mutex> lock(work_mutex_);
            memcpy(dev_work_, work_template, algo_->get_config().template_size);
        }
        dev_difficulty_.store(difficulty, std::memory_order_release);
        dev_work_valid_.store(true, std::memory_order_release);
        work_updated_.store(true, std::memory_order_release);
    }

    void set_job_id(int64_t job_id, const std::string& job_id_str = "") {
        {
            std::lock_guard<std::mutex> lock(job_str_mutex_);
            current_job_id_str_ = job_id_str;
        }
        current_job_id_.store(job_id, std::memory_order_release);
    }

    void set_dev_job_id(int64_t job_id, const std::string& job_id_str = "") {
        {
            std::lock_guard<std::mutex> lock(job_str_mutex_);
            dev_job_id_str_ = job_id_str;
        }
        dev_job_id_.store(job_id, std::memory_order_release);
    }

    // Store a raw 256-bit target (for algos like KawPow where the pool
    // sends the target, not a scalar difficulty).  Uploaded to GPU per-batch
    // in mine_loop so dev and regular targets stay separate.
    void set_raw_target(const uint8_t* target_32bytes) {
        memcpy(raw_target_, target_32bytes, 32);
        raw_target_valid_.store(true, std::memory_order_release);
    }

    void set_dev_raw_target(const uint8_t* target_32bytes) {
        memcpy(dev_raw_target_, target_32bytes, 32);
        dev_raw_target_valid_.store(true, std::memory_order_release);
    }

    void set_dev_fee(double fee) {
        dev_fee_ = fee;
    }

    int64_t get_current_job_id() const {
        return current_job_id_.load(std::memory_order_acquire);
    }

    const uint8_t* get_current_work_template() const {
        return algo_->get_current_work_template();
    }

    // Start mining with a solution builder callback.
    // The builder does algo-specific work (CPU verification, payload construction)
    // and returns a GPUSubmitEntry to queue, or nullopt to skip.
    // Solutions are pushed to GPUSubmitQueue — the GPU thread never blocks on I/O.
    // Safe to call multiple times — stops any existing thread first.
    void start(SolutionBuilder builder, BatchSolutionBuilder batch_builder = {}) {
        stop();  // no-op if not running
        TNN_LOG_TRACE("[TRACE] Miner %d starting\n", device_id_);
        running_ = true;
        solution_builder_ = std::move(builder);
        batch_solution_builder_ = std::move(batch_builder);
        miner_thread_ = std::thread([this]() {
            TNN_LOG_TRACE("[TRACE] Miner %d thread started\n", device_id_);
            mine_loop();
        });
    }

    void stop() {
        running_ = false;
        mt_cv_.notify_all();
        if (miner_thread_.joinable()) {
            miner_thread_.join();
        }
        // Reset work flags so a subsequent start() waits for fresh work
        work_updated_.store(false, std::memory_order_relaxed);
        dev_work_valid_.store(false, std::memory_order_relaxed);
        published_jobs_.clear();
    }

    double get_hashrate() const {
        return algo_->get_hashrate();
    }

    uint64_t get_total_hashes() const {
        return total_hashes_.load();
    }

    int get_device_id() const { return device_id_; }
    TuningResult get_tuning_result() const { return algo_->get_tuning_result(); }
    bool is_running() const { return running_.load(); }

    void set_solution_builder(SolutionBuilder builder) {
        solution_builder_ = std::move(builder);
    }

    // Forward a named dependency to the algo (thread-safe).
    // mine_batch fires the algo's deps_changed_fn hook when values change.
    void set_dep(const std::string& key, int64_t value) {
        algo_->set_dep(key, value);
        if (key == "period") user_period_.store(value, std::memory_order_release);
    }

    void set_dev_dep(const std::string& key, int64_t value) {
        algo_->set_dev_dep(key, value);
    }

    // Force-apply pending deps on the calling thread (init thread, before worker starts).
    // This triggers deps_changed → main_thread_fn in-line, so heavy GPU work (DAG build)
    // runs on the init thread where the context is known-good.  Must be called BEFORE start().
    bool flush_deps() {
        return algo_->flush_deps();
    }

    // Main-thread service: poll from main loop, returns true if work was done.
    // Worker thread pauses and waits while main thread executes GPU ops.
    bool needs_main_thread_service() const {
        return mt_work_pending_.load(std::memory_order_acquire);
    }

    bool service_main_thread() {
        if (!mt_work_pending_.load(std::memory_order_acquire)) return false;

        bool ok = algo_->do_main_thread_work();

        {
            std::lock_guard<std::mutex> lock(mt_mutex_);
            mt_work_result_ = ok;
            mt_work_done_.store(true, std::memory_order_release);
        }
        mt_cv_.notify_one();
        return ok;
    }

private:
    void mine_loop() {
        oroCtx ctx = algo_->get_ctx();
        if (!ctx) {
            TNN_LOG_ERROR("[ERROR] GPU %d: No GPU context available for mining thread\n", device_id_);
            running_ = false;
            return;
        }

        oroError_t ctx_err = oroCtxSetCurrent(ctx);
        if (ctx_err != oroSuccess) {
            TNN_LOG_ERROR("[ERROR] GPU %d: oroCtxSetCurrent failed in mining thread: %s\n",
                          device_id_, tnn_error_string(ctx_err));
            running_ = false;
            return;
        }

        // Nonce segmentation:
        // - Bits 59-63 (top 5 bits): device ID (supports up to 32 GPUs)
        // - Bits 48-58 (next 11 bits): random int (0-2047, randomized per mining session)
        // - Bits 0-47 (bottom 48 bits): counter (incremented by batch_size each kernel launch)

        std::random_device rd;
        std::mt19937 rng(rd());
        std::uniform_int_distribution<uint64_t> random_dist(0, 0x7FF);  // 11-bit random value (0-2047)

        bool has_share = false; // flag to ensure first share per device goes to dev in session mode, prevent reboot spoofing

        uint64_t device_id_bits = ((uint64_t)(device_id_ & 0x1F)) << 59;  // Top 5 bits
        uint64_t random_bits = random_dist(rng) << 48;                     // Next 11 bits
        uint64_t nonce = device_id_bits | random_bits;                     // Counter starts at 0

        const uint32_t batch_size = algo_->get_batch_size();
        const size_t hash_size = algo_->get_config().hash_size;

        TNN_LOG_DEBUG("[DEBUG] GPU %d: Nonce segmentation - device_id=%d in bits[59:63], random=%llu in bits[48:58], counter in bits[0:47]\n",
               device_id_, device_id_, (unsigned long long)(random_bits >> 48));
        TNN_LOG_DEBUG("[DEBUG] GPU %d: device_id_=%d, device_id_bits=0x%016llx, random_bits=0x%016llx, nonce=0x%016llx\n",
               device_id_, device_id_, (unsigned long long)device_id_bits, (unsigned long long)random_bits, (unsigned long long)nonce);

        std::uniform_real_distribution<double> fee_dist(0.0, 100.0);
        uint64_t batch_counter = 0;

        // Session-based dev fee: for algos with expensive dep transitions (e.g.
        // KawPow DAG rebuild), decide dev vs user once per period change instead
        // of every batch.  The algo keeps one DAG at a time and rebuilds on swap.
        const bool session_dev = algo_->get_config().dev_fee_session_based;
        bool session_is_dev = false;     // current session mode
        int64_t session_period = -1;     // period when current session was decided

        // Wait for initial work to be set
        while (running_ && !work_updated_.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        while (running_) {
            try {
                const auto iteration_begin = std::chrono::steady_clock::now();
                work_updated_.store(false, std::memory_order_relaxed);

                bool is_dev_batch;
                if (session_dev) {
                    int64_t cur_period = user_period_.load(std::memory_order_acquire);
                    
                    // First share submitted always goes to dev in session mode
                    if (!has_share && dev_work_valid_.load(std::memory_order_acquire))
                    {
                        session_is_dev = true;
                        session_period = cur_period;
                    }
                    else { // Check if user period changed → re-roll dev decision
                        if (cur_period != session_period) {
                            session_period = cur_period;
                            bool dev_available = dev_work_valid_.load(std::memory_order_acquire)
                                                && dev_fee_ > 0.0;
                            session_is_dev = dev_available && fee_dist(rng) < dev_fee_;
                        }
                    }
                    is_dev_batch = session_is_dev;
                } else {
                    // Per-batch random (original behaviour)
                    is_dev_batch = (dev_work_valid_.load(std::memory_order_acquire)
                                    && dev_fee_ > 0.0
                                    && fee_dist(rng) < dev_fee_);
                }

                JobSnapshot job_snapshot;
                auto published = published_jobs_.read(is_dev_batch);
                if (published) {
                    job_snapshot = std::move(*published);
                    algo_->set_work(job_snapshot.work_template.data(), job_snapshot.difficulty);
                    algo_->set_raw_target(job_snapshot.raw_target.data());
                    algo_->use_dev_deps(job_snapshot.is_dev);
                } else {
                    // Load the appropriate template into the algo
                    const size_t tmpl_size = algo_->get_config().template_size;
                    uint8_t local_work[512];  // large enough for any template
                    {
                        std::lock_guard<std::mutex> lock(work_mutex_);
                        if (is_dev_batch)
                            memcpy(local_work, dev_work_, tmpl_size);
                        else
                            memcpy(local_work, current_work_, tmpl_size);
                    }

                    uint64_t batch_diff = is_dev_batch
                        ? dev_difficulty_.load(std::memory_order_acquire)
                        : current_difficulty_.load(std::memory_order_acquire);

                    algo_->set_work(local_work, batch_diff);

                    // Select correct dep set (regular vs dev) for this batch
                    algo_->use_dev_deps(is_dev_batch);

                    // Capture the raw target used for this batch too
                    std::array<uint8_t, 32> batch_raw_target{};
                    bool have_batch_raw_target = false;

                    if (is_dev_batch && dev_raw_target_valid_.load(std::memory_order_acquire)) {
                        algo_->set_raw_target(dev_raw_target_);
                        memcpy(batch_raw_target.data(), dev_raw_target_, 32);
                        have_batch_raw_target = true;
                    } else if (!is_dev_batch && raw_target_valid_.load(std::memory_order_acquire)) {
                        algo_->set_raw_target(raw_target_);
                        memcpy(batch_raw_target.data(), raw_target_, 32);
                        have_batch_raw_target = true;
                    }

                    // Capture complete job state BEFORE mining exec
                    const uint8_t* template_ptr = algo_->get_current_work_template();
                    std::string id_str;
                    {
                        std::lock_guard<std::mutex> lock(job_str_mutex_);
                        id_str = is_dev_batch ? dev_job_id_str_ : current_job_id_str_;
                    }
                    int64_t snap_job_id = is_dev_batch
                        ? dev_job_id_.load(std::memory_order_acquire)
                        : current_job_id_.load(std::memory_order_acquire);

                    job_snapshot = JobSnapshot(
                        template_ptr,
                        tmpl_size,
                        snap_job_id,
                        batch_diff,
                        algo_->get_config().algo_id,
                        id_str,
                        is_dev_batch
                    );

                    if (have_batch_raw_target) {
                        job_snapshot.raw_target = batch_raw_target;
                    }
                }
                if (job_snapshot.algo_id == ALGO_KAWPOW) {
                    const auto period = static_cast<int64_t>(job_snapshot.block_height / 3);
                    if (job_snapshot.is_dev)
                        algo_->set_dev_dep("period", period);
                    else
                        algo_->set_dep("period", period);
                }
                if (algo_->get_config().prepare_batch_fn || algo_->get_config().collect_batch_fn) {
                    algo_->set_job_snapshot(job_snapshot);
                }

                TNN_LOG_TRACE("[TRACE] GPU%d calling mine_batch: nonce=0x%016llx (dev=%llu, rand=%llu, ctr=%llu)\n",
                       device_id_, (unsigned long long)nonce,
                       (unsigned long long)((nonce >> 59) & 0x1F),
                       (unsigned long long)((nonce >> 48) & 0x7FF),
                       (unsigned long long)(nonce & 0xFFFFFFFFFFFFULL));
                auto result = algo_->mine_batch(nonce, batch_size);
                TNN_LOG_TRACE("[TRACE] GPU%d mine_batch END (checked %u hashes, found %u valid)\n",
                       device_id_, result.count, result.num_valid);

                // If mine_batch skipped and main-thread work is pending,
                // signal the main thread and block until it completes.
                if (result.count == 0 && algo_->needs_main_thread_work()) {
                    TNN_LOG_INFO("[INFO] GPU %d: Requesting main-thread work...\n", device_id_);
                    fflush(stdout);

                    mt_work_pending_.store(true, std::memory_order_release);

                    // Wait for main thread to call service_main_thread()
                    {
                        std::unique_lock<std::mutex> lock(mt_mutex_);
                        mt_cv_.wait(lock, [this] {
                            return mt_work_done_.load(std::memory_order_acquire) || !running_;
                        });
                    }

                    bool ok = mt_work_result_;
                    mt_work_done_.store(false, std::memory_order_relaxed);
                    mt_work_pending_.store(false, std::memory_order_relaxed);

                    if (!ok) {
                        TNN_LOG_ERROR("[ERROR] GPU %d: Main-thread work failed, stopping\n", device_id_);
                        running_ = false;
                        break;
                    }

                    TNN_LOG_INFO("[INFO] GPU %d: Main-thread work done, resuming\n", device_id_);
                    fflush(stdout);
                    continue;  // re-enter loop with fresh work
                }

                for (uint32_t i = 0; i < result.num_valid; i++) {
                    uint64_t winning_nonce = result.valid_nonces[i];
                    const uint8_t* hash = result.valid_hashes.data() + i * hash_size;

                    TNN_LOG_TRACE("[TRACE] GPU%d SOLUTION FOUND (nonce=%llu), calling solution builder\n",
                          device_id_, winning_nonce);

                    if (solution_builder_) {
                        auto entry = solution_builder_(hash, winning_nonce, device_id_, job_snapshot);
                        if (entry.has_value()) {
                            has_share = true;
                            GPUSubmitQueue::instance().push(std::move(entry.value()));
                        }
                    }
                }

                if (result.evidence && batch_solution_builder_) {
                    auto entries = batch_solution_builder_(result, device_id_, job_snapshot);
                    for (auto& entry : entries) {
                        has_share = true;
                        GPUSubmitQueue::instance().push(std::move(entry));
                    }
                }

                const uint64_t work = completed_work(result.count, result.work_multiplier);
                add_completed_work(total_hashes_, work);
                uint64_t counter_loc = nonce & 0xFFFFFFFFFFFFULL;
                counter_loc += batch_size;
                nonce = (nonce & 0xFFFF000000000000ULL) | (counter_loc & 0xFFFFFFFFFFFFULL);

                add_completed_work(HIP_counters[device_id_], work);
                if (work && completed_observer_) completed_observer_(work,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - iteration_begin).count());

            } catch (const std::exception& e) {
                TNN_LOG_ERROR("GPU mining error on device %d: %s\n", device_id_, e.what());
                running_ = false;
                break;
            }
        }
    }

    bool check_difficulty(const uint8_t* hash, uint64_t difficulty) {
        if (difficulty == 0) return false;

        uint8_t hash_copy[32];
        memcpy(hash_copy, hash, 32);
        std::reverse(hash_copy, hash_copy + 32);

        bool result = CheckHash(hash_copy, difficulty, algo_->get_config().algo_id);
        return result;
    }

    int device_id_;
    std::unique_ptr<IGPUAlgorithm> algo_;

    std::atomic<bool> running_;
    std::function<void(uint64_t, double)> completed_observer_;
    std::atomic<uint64_t> total_hashes_{0};

    // User work
    std::atomic<uint64_t> current_difficulty_{0};
    std::atomic<int64_t> current_job_id_{0};
    std::atomic<bool> work_updated_{false};
    uint8_t current_work_[512] = {};
    mutable std::mutex work_mutex_;
    GPUJobMailbox<JobSnapshot> published_jobs_;

    // Dev work
    std::atomic<uint64_t> dev_difficulty_{0};
    std::atomic<int64_t> dev_job_id_{0};
    std::atomic<bool> dev_work_valid_{false};
    uint8_t dev_work_[512] = {};
    double dev_fee_ = 0.0;

    // Raw target storage (uploaded to GPU per-batch in mine_loop)
    uint8_t raw_target_[32] = {};
    uint8_t dev_raw_target_[32] = {};
    std::atomic<bool> raw_target_valid_{false};
    std::atomic<bool> dev_raw_target_valid_{false};

    mutable std::mutex job_str_mutex_;
    std::string current_job_id_str_;
    std::string dev_job_id_str_;

    // Period tracking for session-based dev fee
    std::atomic<int64_t> user_period_{-1};

    std::thread miner_thread_;
    SolutionBuilder solution_builder_;
    BatchSolutionBuilder batch_solution_builder_;

    // Main-thread work signaling
    mutable std::mutex mt_mutex_;
    std::condition_variable mt_cv_;
    std::atomic<bool> mt_work_pending_{false};
    std::atomic<bool> mt_work_done_{false};
    bool mt_work_result_ = false;
};
