#include <gtest/gtest.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "ps/base/update_payload_validator.h"

#include "ps/base/cache_ps_impl.h"

extern "C" void RecStoreForceLinkKVEngineRegistrations();

class CachePSUpdateOnceTestPeer {
public:
  static constexpr auto kTimeout = std::chrono::seconds(5);

  class InjectedUpdateException : public std::runtime_error {
  public:
    InjectedUpdateException() : std::runtime_error("Injected before update") {}
  };

  CachePSUpdateOnceTestPeer(CachePS& ps,
                            std::string table,
                            std::string request_id,
                            bool throw_before_update = false)
      : ps_(ps),
        table_(std::move(table)),
        request_id_(std::move(request_id)),
        throw_before_update_(throw_before_update) {
    if (ps_.update_request_test_hooks_ != nullptr) {
      throw std::logic_error("Update request test hooks already installed");
    }
    hooks_.before_update = [this] {
      std::unique_lock<std::mutex> lock(gate_mu_);
      ++update_calls_;
      first_entered_ = true;
      gate_cv_.notify_all();
      gate_cv_.wait(lock, [this] { return released_; });
      if (throw_before_update_) {
        throw_before_update_ = false;
        throw InjectedUpdateException();
      }
    };
    ps_.update_request_test_hooks_ = &hooks_;
  }

  ~CachePSUpdateOnceTestPeer() {
    ReleaseFirstUpdate();
    if (workers_[0].joinable()) {
      workers_[0].join();
    }
    if (workers_[1].joinable()) {
      {
        std::lock_guard<std::mutex> lock(ps_.update_request_mu_);
        const auto table = ps_.update_request_.find(table_);
        if (table != ps_.update_request_.end()) {
          const auto request = table->second.find(request_id_);
          if (request != table->second.end()) {
            auto& record = *request->second;
            if (record.state == CachePS::UpdateRequestState::IN_PROGRESS) {
              record.state = CachePS::UpdateRequestState::UNKNOWN;
            }
            record.cv.notify_all();
          }
        }
      }
      workers_[1].join();
    }
    ps_.update_request_test_hooks_ = nullptr;
  }

  CachePSUpdateOnceTestPeer(const CachePSUpdateOnceTestPeer&) = delete;
  CachePSUpdateOnceTestPeer&
  operator=(const CachePSUpdateOnceTestPeer&) = delete;

  std::future<bool> Start(size_t worker, std::function<bool()> update) {
    std::packaged_task<bool()> task(std::move(update));
    auto result         = task.get_future();
    workers_.at(worker) = std::thread(std::move(task));
    return result;
  }

  bool WaitForFirstUpdate() {
    std::unique_lock<std::mutex> lock(gate_mu_);
    return gate_cv_.wait_for(lock, kTimeout, [this] { return first_entered_; });
  }

  bool WaitForDuplicateWait() {
    std::unique_lock<std::mutex> lock(ps_.update_request_mu_);
    if (!hooks_.wait_entered.wait_for(lock, kTimeout, [this] {
          return hooks_.in_progress_observations > 0;
        })) {
      return false;
    }
    return ps_.update_request_.at(table_).at(request_id_)->state ==
           CachePS::UpdateRequestState::IN_PROGRESS;
  }

  void ReleaseFirstUpdate() {
    std::lock_guard<std::mutex> lock(gate_mu_);
    released_ = true;
    gate_cv_.notify_all();
  }

  void Join() {
    for (auto& worker : workers_) {
      if (worker.joinable()) {
        worker.join();
      }
    }
  }

  void SetLimits(size_t count, size_t bytes) {
    ps_.max_update_requests_      = count;
    ps_.max_update_request_bytes_ = bytes;
  }

  size_t UpdateCalls() {
    std::lock_guard<std::mutex> lock(gate_mu_);
    return update_calls_;
  }

  bool RequestIsUnknown() {
    std::lock_guard<std::mutex> lock(ps_.update_request_mu_);
    const auto& record = *ps_.update_request_.at(table_).at(request_id_);
    return record.state == CachePS::UpdateRequestState::UNKNOWN;
  }

  size_t WaitObservations() {
    std::lock_guard<std::mutex> lock(ps_.update_request_mu_);
    return hooks_.in_progress_observations;
  }

private:
  CachePS& ps_;
  const std::string table_;
  const std::string request_id_;
  CachePS::UpdateRequestTestHooks hooks_;
  std::mutex gate_mu_;
  std::condition_variable gate_cv_;
  bool first_entered_       = false;
  bool released_            = false;
  bool throw_before_update_ = false;
  size_t update_calls_      = 0;
  std::array<std::thread, 2> workers_;
};

namespace {

class CachePSUpdateOnceTest : public ::testing::Test {
protected:
  static constexpr uint64_t kKey      = 101;
  static constexpr int kDim           = 4;
  static constexpr unsigned kTid      = 0;
  static constexpr const char* kTable = "issue271_update_once";

  void SetUp() override {
    char path_template[] = "/dev/shm/recstore_issue271_update_once_XXXXXX";
    const char* created  = ::mkdtemp(path_template);
    ASSERT_NE(created, nullptr) << std::strerror(errno);
    storage_path_ = created;

    const json config = {
        {"num_threads", 2},
        {"optimizer", {{"type", "SGD"}, {"learning_rate", 0.01}}},
        {"base_kv_config",
         {{"engine_type", "KVEngineComposite"},
          {"capacity", 128},
          {"index", {{"type", "DRAM_PET_HASH"}}},
          {"value",
           {{"type", "DRAM_VALUE_STORE"},
            {"path", (storage_path_ / "value").string()},
            {"default_value_size_hint", 512},
            {"dram_allocator",
             {{"type", "CONCURRENT_SLAB_MEMORY_POOL"},
              {"capacity_bytes", 8 * 1024 * 1024}}}}}}}};

    RecStoreForceLinkKVEngineRegistrations();
    ps_ = std::make_unique<CachePS>(config);
    ASSERT_EQ(ps_->InitTable(kTable, 128, kDim, 0), 0);
  }

  void TearDown() override {
    ps_.reset();
    if (!storage_path_.empty()) {
      std::error_code error;
      std::filesystem::remove_all(storage_path_, error);
      EXPECT_FALSE(error) << "Cleanup failed for " << storage_path_ << ": "
                          << error.message();
    }
  }

  void PutInitialEmbedding() {
    const std::array<float, kDim> initial{10.0f, 0.0f, 0.0f, 0.0f};
    ps_->PutSingleParameter(kKey, initial.data(), kDim, kTid);
  }

  void ExpectEmbedding(const std::array<float, kDim>& expected) {
    ParameterPack actual;
    ASSERT_TRUE(ps_->GetParameterRun2Completion(kKey, actual, kTid));
    ASSERT_EQ(actual.key, kKey);
    ASSERT_EQ(actual.dim, kDim);
    ASSERT_NE(actual.emb_data, nullptr);
    for (int dimension = 0; dimension < kDim; ++dimension) {
      EXPECT_FLOAT_EQ(actual.emb_data[dimension], expected[dimension])
          << "dimension " << dimension;
    }
  }

  std::filesystem::path storage_path_;
  std::unique_ptr<CachePS> ps_;
};

TEST_F(CachePSUpdateOnceTest, BasicPutGet) {
  PutInitialEmbedding();
  ExpectEmbedding({10.0f, 0.0f, 0.0f, 0.0f});
}

TEST_F(CachePSUpdateOnceTest, SequentialDuplicate) {
  PutInitialEmbedding();
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({10.0f, 0.0f, 0.0f, 0.0f}));

  const std::array<float, kDim> gradient{100.0f, 0.0f, 0.0f, 0.0f};
  const ParameterPack gradient_pack(kKey, kDim, gradient.data());
  ParameterCompressor compressor;
  compressor.AddItem(gradient_pack, nullptr);
  std::string payload;
  compressor.ToBlock(&payload);

  const auto expected_bytes =
      sizeof(ParameterCompressReader) + sizeof(int) +
      ParameterCompressItem::GetSize(kDim);
  ASSERT_EQ(payload.size(), expected_bytes);
  const auto decoded = recstore::DecodeUpdatePayload(payload);

  const std::array<const char*, 3> request_ids{"A-1001", "A-1001", "A-1002"};
  const std::array<float, 3> expected_first_values{9.0f, 9.0f, 8.0f};
  for (size_t step = 0; step < request_ids.size(); ++step) {
    SCOPED_TRACE(::testing::Message()
                 << "step " << step << ", request " << request_ids[step]);
    EXPECT_TRUE(
        ps_->UpdateParameterOnce(kTable, decoded, kTid, request_ids[step]));
    ASSERT_NO_FATAL_FAILURE(
        ExpectEmbedding({expected_first_values[step], 0.0f, 0.0f, 0.0f}));
  }
}

TEST_F(CachePSUpdateOnceTest, ConcurrentDuplicate) {
  PutInitialEmbedding();
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({10.0f, 0.0f, 0.0f, 0.0f}));

  const std::array<float, kDim> gradient{100.0f, 0.0f, 0.0f, 0.0f};
  ParameterCompressor compressor;
  compressor.AddItem(ParameterPack(kKey, kDim, gradient.data()), nullptr);
  std::string payload;
  compressor.ToBlock(&payload);
  ASSERT_EQ(payload.size(),
            sizeof(ParameterCompressReader) + sizeof(int) +
                ParameterCompressItem::GetSize(kDim));
  const auto decoded = recstore::DecodeUpdatePayload(payload);

  const std::string request_id = "A-1001";
  CachePSUpdateOnceTestPeer peer(*ps_, kTable, request_id);
  auto first = peer.Start(0, [&] {
    return ps_->UpdateParameterOnce(kTable, decoded, kTid, request_id);
  });
  ASSERT_TRUE(peer.WaitForFirstUpdate());
  auto duplicate = peer.Start(1, [&] {
    return ps_->UpdateParameterOnce(kTable, decoded, kTid + 1, request_id);
  });
  ASSERT_TRUE(peer.WaitForDuplicateWait());
  EXPECT_EQ(first.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  EXPECT_EQ(duplicate.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  EXPECT_EQ(peer.UpdateCalls(), 1u);
  auto conflict         = decoded;
  conflict.gradients[0] = 200;
  EXPECT_FALSE(ps_->UpdateParameterOnce(kTable, conflict, kTid, request_id));
  EXPECT_EQ(duplicate.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({10.0f, 0.0f, 0.0f, 0.0f}));

  peer.ReleaseFirstUpdate();
  ASSERT_EQ(first.wait_for(CachePSUpdateOnceTestPeer::kTimeout),
            std::future_status::ready);
  ASSERT_EQ(duplicate.wait_for(CachePSUpdateOnceTestPeer::kTimeout),
            std::future_status::ready);
  peer.Join();
  EXPECT_TRUE(first.get());
  EXPECT_TRUE(duplicate.get());
  EXPECT_EQ(peer.UpdateCalls(), 1u);
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({9.0f, 0.0f, 0.0f, 0.0f}));
}

TEST_F(CachePSUpdateOnceTest, UnknownOnException) {
  PutInitialEmbedding();
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({10.0f, 0.0f, 0.0f, 0.0f}));

  const std::array<float, kDim> gradient{100.0f, 0.0f, 0.0f, 0.0f};
  ParameterCompressor compressor;
  compressor.AddItem(ParameterPack(kKey, kDim, gradient.data()), nullptr);
  std::string payload;
  compressor.ToBlock(&payload);
  ASSERT_EQ(payload.size(),
            sizeof(ParameterCompressReader) + sizeof(int) +
                ParameterCompressItem::GetSize(kDim));
  const auto decoded = recstore::DecodeUpdatePayload(payload);

  const std::string request_id = "A-1001";
  CachePSUpdateOnceTestPeer peer(*ps_, kTable, request_id, true);
  auto first = peer.Start(0, [&] {
    return ps_->UpdateParameterOnce(kTable, decoded, kTid, request_id);
  });
  ASSERT_TRUE(peer.WaitForFirstUpdate());
  auto waiting_duplicate = peer.Start(1, [&] {
    return ps_->UpdateParameterOnce(kTable, decoded, kTid + 1, request_id);
  });
  ASSERT_TRUE(peer.WaitForDuplicateWait());
  EXPECT_EQ(first.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  EXPECT_EQ(waiting_duplicate.wait_for(std::chrono::seconds(0)),
            std::future_status::timeout);
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({10.0f, 0.0f, 0.0f, 0.0f}));

  peer.ReleaseFirstUpdate();
  ASSERT_EQ(first.wait_for(CachePSUpdateOnceTestPeer::kTimeout),
            std::future_status::ready);
  ASSERT_EQ(waiting_duplicate.wait_for(CachePSUpdateOnceTestPeer::kTimeout),
            std::future_status::ready);
  peer.Join();
  EXPECT_THROW(first.get(), CachePSUpdateOnceTestPeer::InjectedUpdateException);
  EXPECT_FALSE(waiting_duplicate.get());
  ASSERT_TRUE(peer.RequestIsUnknown());
  EXPECT_EQ(peer.UpdateCalls(), 1u);
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({10.0f, 0.0f, 0.0f, 0.0f}));

  const auto waits_before_replay = peer.WaitObservations();
  auto replay                    = peer.Start(1, [&] {
    return ps_->UpdateParameterOnce(kTable, decoded, kTid + 1, request_id);
  });
  ASSERT_EQ(replay.wait_for(CachePSUpdateOnceTestPeer::kTimeout),
            std::future_status::ready);
  peer.Join();
  EXPECT_FALSE(replay.get());
  EXPECT_EQ(peer.WaitObservations(), waits_before_replay);
  EXPECT_EQ(peer.UpdateCalls(), 1u);
  ASSERT_TRUE(peer.RequestIsUnknown());
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({10.0f, 0.0f, 0.0f, 0.0f}));

  EXPECT_TRUE(ps_->UpdateParameterOnce(kTable, decoded, kTid, "A-1002"));
  EXPECT_EQ(peer.UpdateCalls(), 2u);
  EXPECT_TRUE(peer.RequestIsUnknown());
  ASSERT_NO_FATAL_FAILURE(ExpectEmbedding({9.0f, 0.0f, 0.0f, 0.0f}));
}

} // namespace

TEST_F(CachePSUpdateOnceTest, ConflictingDuplicate) {
  PutInitialEmbedding();
  const recstore::DecodedUpdatePayload original{{kKey}, {100, 0, 0, 0}, kDim};
  ASSERT_TRUE(ps_->UpdateParameterOnce(kTable, original, kTid, "conflict"));
  auto changed         = original;
  changed.gradients[0] = 200;
  EXPECT_FALSE(ps_->UpdateParameterOnce(kTable, changed, kTid, "conflict"));
  changed = original;
  changed.keys[0]++;
  EXPECT_FALSE(ps_->UpdateParameterOnce(kTable, changed, kTid, "conflict"));
  changed     = original;
  changed.dim = 2;
  changed.gradients.resize(2);
  EXPECT_THROW(ps_->UpdateParameterOnce(kTable, changed, kTid, "conflict"),
               std::invalid_argument);
  EXPECT_TRUE(ps_->UpdateParameterOnce(kTable, original, kTid, "conflict"));
  ExpectEmbedding({9, 0, 0, 0});
}

TEST(UpdatePayloadValidation, BasicAndMalformedPayload) {
  const std::array<float, 4> gradient{100.0f, 0.0f, 0.0f, 0.0f};

  ParameterCompressor compressor;
  compressor.AddItem(ParameterPack(101, 4, gradient.data()), nullptr);

  std::string payload;
  compressor.ToBlock(&payload);

  // 1. 正常 Payload
  ASSERT_FALSE(payload.empty());
  EXPECT_TRUE(recstore::ValidateUpdatePayload(payload));

  // 2. 截断一个字节
  EXPECT_FALSE(
      recstore::ValidateUpdatePayload(payload.substr(0, payload.size() - 1)));

  // 3. 伪造不合理的 Item 数量
  std::string bad_count   = payload;
  const int invalid_count = 10000;

  std::memcpy(bad_count.data(), &invalid_count, sizeof(invalid_count));

  EXPECT_FALSE(recstore::ValidateUpdatePayload(bad_count));

  // 4. 声称有五维梯度，但实际只有四维
  std::string bad_dim   = payload;
  const int invalid_dim = 5;

  const size_t dim_position =
      2 * sizeof(int) + offsetof(ParameterCompressItem, dim);

  std::memcpy(bad_dim.data() + dim_position, &invalid_dim, sizeof(invalid_dim));

  EXPECT_FALSE(recstore::ValidateUpdatePayload(bad_dim));

  // 5. 空 Payload
  EXPECT_FALSE(recstore::ValidateUpdatePayload(""));
}

TEST_F(CachePSUpdateOnceTest, ResetRejectedAndTableInitPreservesCommit) {
  PutInitialEmbedding();
  const recstore::DecodedUpdatePayload payload{{kKey}, {100, 0, 0, 0}, kDim};
  ASSERT_TRUE(ps_->UpdateParameterOnce(kTable, payload, kTid, "lifecycle"));
  EXPECT_THROW(ps_->Clear(), std::runtime_error);
  EXPECT_THROW(ps_->LoadFakeData(128, kDim), std::runtime_error);
  EXPECT_THROW(ps_->LoadCkpt({}, {}), std::runtime_error);
  EXPECT_THROW(ps_->LoadCheckpoint("unused", "{}"), std::runtime_error);
  EXPECT_EQ(ps_->InitTable(kTable, 128, kDim, 0), 0);
  EXPECT_EQ(ps_->InitTable(kTable, 128, kDim + 1, 0), -1);
  EXPECT_TRUE(ps_->UpdateParameterOnce(kTable, payload, kTid, "lifecycle"));
  ExpectEmbedding({9, 0, 0, 0});
}

TEST_F(CachePSUpdateOnceTest, ClearWaitsForInProgressUpdateThenRejects) {
  PutInitialEmbedding();
  const recstore::DecodedUpdatePayload payload{{kKey}, {100, 0, 0, 0}, kDim};
  CachePSUpdateOnceTestPeer peer(*ps_, kTable, "clear");
  auto update = peer.Start(0, [&] {
    return ps_->UpdateParameterOnce(kTable, payload, kTid, "clear");
  });
  ASSERT_TRUE(peer.WaitForFirstUpdate());
  std::promise<void> entered;
  auto ready = entered.get_future();
  auto clear = peer.Start(1, [&] {
    entered.set_value();
    ps_->Clear();
    return true;
  });
  ready.wait();
  EXPECT_EQ(clear.wait_for(std::chrono::milliseconds(50)),
            std::future_status::timeout);
  peer.ReleaseFirstUpdate();
  ASSERT_EQ(update.wait_for(CachePSUpdateOnceTestPeer::kTimeout),
            std::future_status::ready);
  ASSERT_EQ(clear.wait_for(CachePSUpdateOnceTestPeer::kTimeout),
            std::future_status::ready);
  peer.Join();
  EXPECT_TRUE(update.get());
  EXPECT_THROW(clear.get(), std::runtime_error);
  ExpectEmbedding({9, 0, 0, 0});
}

TEST_F(CachePSUpdateOnceTest, IdentityAndRetentionLimitsFailClosed) {
  PutInitialEmbedding();
  const recstore::DecodedUpdatePayload payload{{kKey}, {100, 0, 0, 0}, kDim};
  CachePSUpdateOnceTestPeer peer(*ps_, kTable, "retained");
  peer.ReleaseFirstUpdate();
  EXPECT_FALSE(ps_->UpdateParameterOnce(kTable, payload, kTid, ""));
  EXPECT_FALSE(
      ps_->UpdateParameterOnce(kTable, payload, kTid, std::string(513, 'x')));
  peer.SetLimits(1, 1024);
  ASSERT_TRUE(ps_->UpdateParameterOnce(kTable, payload, kTid, "retained"));
  EXPECT_THROW(ps_->UpdateParameterOnce(kTable, payload, kTid, "new"),
               std::runtime_error);
  peer.SetLimits(10, 1);
  // Retained records remain usable even when capacity is exhausted.
  EXPECT_TRUE(ps_->UpdateParameterOnce(kTable, payload, kTid, "retained"));
  peer.SetLimits(10, 64);
  EXPECT_THROW(ps_->UpdateParameterOnce(kTable, payload, kTid, "new"),
               std::runtime_error);
  EXPECT_EQ(peer.UpdateCalls(), 1u);
  ExpectEmbedding({9, 0, 0, 0});
}

TEST(UpdatePayloadValidation, UnalignedMultiItemAndBoundaryFailures) {
  const std::vector<float> gradient{1, 2, 3};
  ParameterCompressor compressor;
  compressor.AddItem(ParameterPack(101, 3, gradient.data()), nullptr);
  compressor.AddItem(ParameterPack(102, 3, gradient.data()), nullptr);
  std::string payload;
  compressor.ToBlock(&payload);
  std::vector<char> unaligned(payload.size() + 1);
  std::memcpy(unaligned.data() + 1, payload.data(), payload.size());
  const auto decoded = recstore::DecodeUpdatePayload(
      std::string_view(unaligned.data() + 1, payload.size()));
  EXPECT_EQ(decoded.keys, (std::vector<uint64_t>{101, 102}));
  EXPECT_EQ(decoded.gradients, (std::vector<float>{1, 2, 3, 1, 2, 3}));
  EXPECT_EQ(decoded.dim, 3);
  for (size_t length = 0; length < payload.size(); ++length) {
    EXPECT_FALSE(recstore::ValidateUpdatePayload(payload.substr(0, length)));
  }
  for (size_t position :
       {size_t(0),
        sizeof(int),
        2 * sizeof(int),
        3 * sizeof(int) + offsetof(ParameterCompressItem, dim)}) {
    for (int value : {-1, 0, INT_MAX}) {
      auto bad = payload;
      std::memcpy(bad.data() + position, &value, sizeof(value));
      EXPECT_FALSE(recstore::ValidateUpdatePayload(bad));
      EXPECT_THROW(recstore::DecodeUpdatePayload(bad), std::invalid_argument);
    }
  }
  EXPECT_FALSE(recstore::ValidateUpdatePayload(payload + "x"));
  ParameterCompressor mixed;
  mixed.AddItem(ParameterPack(101, 3, gradient.data()), nullptr);
  mixed.AddItem(ParameterPack(102, 2, gradient.data()), nullptr);
  mixed.ToBlock(&payload);
  EXPECT_TRUE(recstore::ValidateUpdatePayload(payload));
  EXPECT_THROW(recstore::DecodeUpdatePayload(payload), std::invalid_argument);
}
