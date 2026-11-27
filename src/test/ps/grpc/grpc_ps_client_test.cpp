#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include <chrono>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include <grpcpp/grpcpp.h>

#include "ps.grpc.pb.h"
#include "ps/base/parameters.h"

#include "base/array.h"
#include "base/factory.h"
#include "base/init.h"
#include "base/tensor.h"
#include "base/timer.h"
#include "ps/base/base_client.h"
#include "ps/grpc/grpc_ps_client.h"
#include "test/server_mgr/ps_server_launcher.h"

namespace {
constexpr int kGrpcTestPort0 = 15123;
constexpr int kGrpcTestPort1 = 15124;

base::RecTensor
OwnedEmbedding(int64_t n, int64_t d, const std::vector<float>& flat) {
  base::RecTensor t({n, d}, base::DataType::FLOAT32);
  if (t.data() != nullptr && !flat.empty()) {
    std::memcpy(
        t.data(),
        flat.data(),
        sizeof(float) *
            std::min(flat.size(), static_cast<size_t>(t.num_elements())));
  }
  return t;
}

bool TensorEq(const base::RecTensor& a, const std::vector<float>& b) {
  if (static_cast<size_t>(a.num_elements()) != b.size()) {
    return false;
  }
  if (b.empty()) {
    return true;
  }
  const float* p = a.data_as<float>();
  for (size_t i = 0; i < b.size(); ++i) {
    if (std::abs(p[i] - b[i]) > 1e-6f) {
      return false;
    }
  }
  return true;
}

// Binds an ephemeral loopback port and releases it, so the client can be
// pointed at an address that refuses connections.
int FindUnusedTcpPort() {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  CHECK(fd >= 0);
  sockaddr_in addr{};
  addr.sin_family      = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port        = 0;
  CHECK(::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  socklen_t len = sizeof(addr);
  CHECK(::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
  const int port = ntohs(addr.sin_port);
  ::close(fd);
  return port;
}
} // namespace

void TestFactoryClient(int grpc_port) {
  std::cout << "=== Testing Factory Pattern ===" << std::endl;

  json config = {{"host", "127.0.0.1"}, {"port", grpc_port}, {"shard", 0}};

  GRPCParameterClient client(config);
  std::vector<uint64_t> keys = {1, 2, 3};
  auto rightvalues = OwnedEmbedding(3, 3, {1, 0, 0, 2, 2, 0, 3, 3, 3});
  auto values      = OwnedEmbedding(3, 3, std::vector<float>(9, -1.0f));
  base::ConstArray<uint64_t> keys_array(keys);

  CHECK(client.PutParameter(keys, rightvalues));
  CHECK(client.GetParameter(keys_array, values) == 0);
  CHECK(TensorEq(values, {1, 0, 0, 2, 2, 0, 3, 3, 3}));

  client.ClearPS();
  CHECK(client.GetParameter(keys_array, values) == 0);

  std::cout << "load fake data" << std::endl;
  CHECK(client.LoadFakeData(100));
  std::cout << "load fake data done" << std::endl;
  std::cout << "dump fake data" << std::endl;
  CHECK(client.DumpFakeData(100));
  std::cout << "dump fake data done" << std::endl;
}

void TestAsyncReadWriteConcurrency(int grpc_port) {
  std::cout << "\n=== Testing gRPC Async Read/Write Concurrency ==="
            << std::endl;

  GRPCParameterClient client("127.0.0.1", grpc_port, 1);
  CHECK(client.ClearPS());

  struct CaseData {
    std::vector<uint64_t> keys;
    base::RecTensor values;
  };

  constexpr int kCaseNum     = 4;
  constexpr int kRowsPerCase = 12;
  constexpr int kDim         = 4;

  std::vector<CaseData> cases(kCaseNum);
  for (int c = 0; c < kCaseNum; ++c) {
    auto& cs = cases[c];
    cs.keys.reserve(kRowsPerCase);
    std::vector<float> flat;
    flat.reserve(kRowsPerCase * kDim);
    for (int i = 0; i < kRowsPerCase; ++i) {
      uint64_t key = 10000 + static_cast<uint64_t>(c * 100 + i);
      cs.keys.push_back(key);
      flat.push_back(static_cast<float>(key));
      flat.push_back(static_cast<float>(key + 1));
      flat.push_back(static_cast<float>(key + 2));
      flat.push_back(static_cast<float>(key + 3));
    }
    cs.values = OwnedEmbedding(kRowsPerCase, kDim, flat);
  }

  for (const auto& cs : cases) {
    CHECK(client.PutParameter(cs.keys, cs.values));
  }

  std::vector<uint64_t> prefetch_ids;
  prefetch_ids.reserve(cases.size());
  for (const auto& cs : cases) {
    base::ConstArray<uint64_t> keys_array(cs.keys);
    uint64_t prefetch_id = client.PrefetchParameter(keys_array);
    CHECK(prefetch_id != 0);
    prefetch_ids.push_back(prefetch_id);
  }

  for (size_t i = 0; i < cases.size(); ++i) {
    client.WaitForPrefetch(prefetch_ids[i]);
    base::RecTensor fetched({0, kDim}, base::DataType::FLOAT32);
    CHECK(client.GetPrefetchResult(prefetch_ids[i], fetched));
    CHECK(fetched.shape(0) == kRowsPerCase);
    CHECK(fetched.shape(1) == kDim);
    CHECK(TensorEq(
        fetched,
        {cases[i].values.data_as<float>(),
         cases[i].values.data_as<float>() + cases[i].values.num_elements()}));
  }

  CHECK(client.ClearPS());
}

void TestMultiBatchGet(int grpc_port) {
  std::cout << "\n=== Testing gRPC Multi-Batch Get ===" << std::endl;

  GRPCParameterClient client("127.0.0.1", grpc_port, 0);
  CHECK(client.ClearPS());

  constexpr int kRows = MAX_PARAMETER_BATCH + 1;
  constexpr int kDim  = 2;
  std::vector<uint64_t> keys(kRows);
  std::vector<float> flat(static_cast<size_t>(kRows) * kDim);
  for (int i = 0; i < kRows; ++i) {
    keys[i]            = 200000 + static_cast<uint64_t>(i);
    flat[i * kDim]     = static_cast<float>(i);
    flat[i * kDim + 1] = static_cast<float>(i) + 0.5f;
  }

  auto values = OwnedEmbedding(kRows, kDim, flat);
  CHECK(client.PutParameter(keys, values));

  auto fetched =
      OwnedEmbedding(kRows, kDim, std::vector<float>(flat.size(), -1.0f));
  base::ConstArray<uint64_t> keys_array(keys);
  CHECK(client.GetParameter(keys_array, fetched) == 0);
  CHECK(TensorEq(fetched, flat));

  CHECK(client.ClearPS());
}

void TestNormalUpdate(int grpc_port) {
  GRPCParameterClient client("127.0.0.1", grpc_port, 0);
  const recstore::EmbeddingTableConfig config{128, 4};
  CHECK_GE(client.InitEmbeddingTable("issue271_normal_update", config), 0);

  std::vector<uint64_t> keys{101};
  auto values = OwnedEmbedding(1, 4, {10.0f, 0.0f, 0.0f, 0.0f});
  CHECK(client.PutParameter(keys, values));

  base::ConstArray<uint64_t> keys_array(keys);

  auto fetched = OwnedEmbedding(1, 4, {-1.0f, -1.0f, -1.0f, -1.0f});
  CHECK_EQ(client.GetParameter(keys_array, fetched), 0);
  CHECK(TensorEq(fetched, {10.0f, 0.0f, 0.0f, 0.0f}));

  auto grads = OwnedEmbedding(1, 4, {100.0f, 0.0f, 0.0f, 0.0f});

  CHECK_EQ(client.UpdateParameterWithId(
               "issue271_normal_update", keys_array, grads, "A-1001"),
           0);

  auto updated = OwnedEmbedding(1, 4, {-1.0f, -1.0f, -1.0f, -1.0f});

  CHECK_EQ(client.GetParameter(keys_array, updated), 0);

  CHECK(TensorEq(updated, {9.0f, 0.0f, 0.0f, 0.0f}));
}

void TestDuplicateUpdate() {
  // 1. 初始化 Embedding = 10

  // 2. 使用 Request ID = A-1001 更新
  //    预期 Embedding = 9

  // 3. 再次使用 A-1001 更新
  //    预期 Embedding 仍然 = 9

  // 4. 使用新 Request ID = A-1002 更新
  //    预期 Embedding = 8
}

// A dead peer must surface as an error instead of zero-filled embeddings.
void TestRpcFailureReporting() {
  std::cout << "\n=== Testing gRPC Failure Reporting ===" << std::endl;

  GRPCParameterClient client("127.0.0.1", FindUnusedTcpPort(), 0);

  std::vector<uint64_t> keys = {1, 2, 3};
  base::ConstArray<uint64_t> keys_array(keys);
  auto values = OwnedEmbedding(3, 4, std::vector<float>(12, -1.0f));
  CHECK(client.GetParameter(keys_array, values) == -1);

  const uint64_t prefetch_id = client.PrefetchParameter(keys_array);
  CHECK(prefetch_id != 0);
  client.WaitForPrefetch(prefetch_id);
  CHECK(client.IsPrefetchDone(prefetch_id));
  base::RecTensor fetched({0, 4}, base::DataType::FLOAT32);
  CHECK(!client.GetPrefetchResult(prefetch_id, fetched));
}

void TestInvalidUpdatePayload(int grpc_port) {
  std::cout << "\n=== Testing Invalid Update Payload ===" << std::endl;

  // 1. 直接创建 gRPC Stub，绕过 GRPCParameterClient
  const std::string address = "127.0.0.1:" + std::to_string(grpc_port);

  auto channel =
      grpc::CreateChannel(address, grpc::InsecureChannelCredentials());

  auto stub = recstoreps::ParameterService::NewStub(channel);

  // 2. 先构造一份合法的四维梯度 Payload
  const std::vector<float> gradient{100.0f, 0.0f, 0.0f, 0.0f};

  ParameterCompressor compressor;

  compressor.AddItem(ParameterPack(101, 4, gradient.data()), nullptr);

  std::string valid_payload;
  compressor.ToBlock(&valid_payload);

  CHECK_GT(valid_payload.size(), sizeof(int));

  // 3. 构造三种不合法的 Payload

  // 情况 A：空 Payload
  const std::string empty_payload;

  // 情况 B：合法 Payload 被截断一个字节
  const std::string truncated_payload =
      valid_payload.substr(0, valid_payload.size() - 1);

  // 情况 C：篡改 count，声称存在 10000 条梯度
  std::string bad_count_payload = valid_payload;

  const int invalid_count = 10000;

  std::memcpy(bad_count_payload.data(), &invalid_count, sizeof(invalid_count));

  const std::vector<std::pair<std::string, std::string>> invalid_cases = {
      {"EmptyPayload", empty_payload},
      {"TruncatedPayload", truncated_payload},
      {"InvalidCount", bad_count_payload},
  };

  // 4. 逐个发送真实 gRPC 请求
  for (const auto& test_case : invalid_cases) {
    recstoreps::UpdateParameterRequest request;
    recstoreps::UpdateParameterResponse reply;

    request.set_table_name("issue271_normal_update");
    request.set_gradients(test_case.second);

    request.set_request_id("invalid-payload");

    grpc::ClientContext context;

    context.set_deadline(
        std::chrono::system_clock::now() + std::chrono::seconds(5));

    grpc::Status status = stub->UpdateParameter(&context, request, &reply);

    // 5. 必须返回 INVALID_ARGUMENT
    CHECK(!status.ok()) << "Case: " << test_case.first
                        << " unexpectedly succeeded";

    CHECK(status.error_code() == grpc::StatusCode::INVALID_ARGUMENT)
        << "Case: " << test_case.first << ", actual code: "
        << status.error_code() << ", message: " << status.error_message();

    std::cout << "[PASS] " << test_case.first << " -> INVALID_ARGUMENT"
              << std::endl;
  }
}

void TestGrpcUpdateDedup(int grpc_port) {
  std::cout << "\n=== Testing gRPC Request ID Dedup ===" << std::endl;

  const std::string table_name = "issue271_grpc_dedup";

  // 1. 初始化 Embedding Table
  GRPCParameterClient client("127.0.0.1", grpc_port, 0);

  const recstore::EmbeddingTableConfig config{128, 4};

  CHECK_GE(client.InitEmbeddingTable(table_name, config), 0);

  std::vector<uint64_t> keys{107};
  base::ConstArray<uint64_t> keys_array(keys);

  auto initial = OwnedEmbedding(1, 4, {10.0f, 0.0f, 0.0f, 0.0f});

  CHECK(client.PutParameter(keys, initial));

  // 2. 构造梯度 [100, 0, 0, 0]
  std::vector<float> gradient{100.0f, 0.0f, 0.0f, 0.0f};

  ParameterCompressor compressor;
  compressor.AddItem(ParameterPack(keys[0], 4, gradient.data()), nullptr);

  std::string payload;
  compressor.ToBlock(&payload);

  // 3. 创建底层 gRPC Stub
  const std::string address = "127.0.0.1:" + std::to_string(grpc_port);

  auto channel =
      grpc::CreateChannel(address, grpc::InsecureChannelCredentials());

  auto stub = recstoreps::ParameterService::NewStub(channel);

  // 4. 三次请求：同 ID、同 ID、新 ID
  const std::vector<std::string> request_ids{"A-1001", "A-1001", "A-1002"};

  const std::vector<float> expected_values{9.0f, 9.0f, 8.0f};

  for (size_t i = 0; i < request_ids.size(); ++i) {
    recstoreps::UpdateParameterRequest request;
    recstoreps::UpdateParameterResponse reply;

    request.set_table_name(table_name);
    request.set_gradients(payload);
    request.set_request_id(request_ids[i]);

    grpc::ClientContext context;
    context.set_deadline(
        std::chrono::system_clock::now() + std::chrono::seconds(5));

    // 真正发送 RPC
    grpc::Status status = stub->UpdateParameter(&context, request, &reply);

    CHECK(status.ok()) << "RPC failed: " << status.error_message();

    CHECK(reply.success()) << "Update failed at step " << i;

    // 5. 每次更新后读取 Embedding
    auto fetched = OwnedEmbedding(1, 4, {-1.0f, -1.0f, -1.0f, -1.0f});

    CHECK_EQ(client.GetParameter(keys_array, fetched), 0);

    CHECK(TensorEq(fetched, {expected_values[i], 0.0f, 0.0f, 0.0f}))
        << "Unexpected embedding at step " << i;

    std::cout << "[PASS] Request ID: " << request_ids[i]
              << ", Embedding[0] = " << expected_values[i] << std::endl;
  }
}

void TestGrpcClientUpdateWithId(int grpc_port) {
  std::cout << "\n=== Testing GRPCParameterClient UpdateWithId ==="
            << std::endl;

  // 1. 创建 RecStore gRPC Client
  GRPCParameterClient client("127.0.0.1", grpc_port, 0);

  const std::string table_name = "issue271_client_update_id";
  const recstore::EmbeddingTableConfig config{128, 4};

  CHECK_GE(client.InitEmbeddingTable(table_name, config), 0);

  // 2. 初始化 Embedding
  std::vector<uint64_t> keys{109};
  base::ConstArray<uint64_t> keys_array(keys);

  auto initial = OwnedEmbedding(1, 4, {10.0f, 0.0f, 0.0f, 0.0f});

  CHECK(client.PutParameter(keys, initial));

  // 3. 构造梯度
  auto grads = OwnedEmbedding(1, 4, {100.0f, 0.0f, 0.0f, 0.0f});

  // 4. 第一次 A-1001，第二次仍为 A-1001，
  //    第三次使用全新的 A-1002
  const std::vector<std::string> request_ids{"A-1001", "A-1001", "A-1002"};

  const std::vector<float> expected_values{9.0f, 9.0f, 8.0f};

  for (size_t i = 0; i < request_ids.size(); ++i) {
    // 关键：直接使用 RecStore Client 的新接口
    CHECK_EQ(client.UpdateParameterWithId(
                 table_name, keys_array, grads, request_ids[i]),
             0);

    // 每次调用后重新读取 Embedding
    auto fetched = OwnedEmbedding(1, 4, {-1.0f, -1.0f, -1.0f, -1.0f});

    CHECK_EQ(client.GetParameter(keys_array, fetched), 0);

    CHECK(TensorEq(fetched, {expected_values[i], 0.0f, 0.0f, 0.0f}));

    std::cout << "[PASS] Request ID: " << request_ids[i]
              << ", Embedding[0] = " << expected_values[i] << std::endl;
  }
}

int main(int argc, char** argv) {
  base::Init(&argc, &argv);
  xmh::Reporter::StartReportThread(2000);

  auto launch_options =
      recstore::test::PSServerLauncher::LoadOptionsFromEnvironment();
  launch_options.override_ps_type = "GRPC";
  launch_options.override_ports   = {kGrpcTestPort0, kGrpcTestPort1};
  const auto decision =
      recstore::test::PSServerLauncher::EvaluateLaunchDecision(launch_options);
  CHECK(decision.open_ports.empty())
      << "Test ports are occupied; refusing to reuse a server";
  recstore::test::ScopedPSServer server(launch_options, true);
  CHECK(server.Launcher().GetResult().started_new_process);

  TestFactoryClient(kGrpcTestPort0);
  TestAsyncReadWriteConcurrency(kGrpcTestPort0);
  TestMultiBatchGet(kGrpcTestPort0);
  TestRpcFailureReporting();
  TestInvalidUpdatePayload(kGrpcTestPort0);
  TestNormalUpdate(kGrpcTestPort0);
  TestGrpcClientUpdateWithId(kGrpcTestPort0);
  TestGrpcUpdateDedup(kGrpcTestPort0);
  return 0;
}
