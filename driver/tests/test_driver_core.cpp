#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

#include "freehands_ipc.h"
#include "shm_reader.hpp"

static int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n";        \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

#define EXPECT_NEAR(a, b, eps, msg)                                                 \
    EXPECT_TRUE(std::abs((a) - (b)) <= (eps), msg << " got=" << (a) << " exp=" << (b))

static void testAbiLayout() {
    EXPECT_TRUE(sizeof(FhBoneTransform) == 32, "FhBoneTransform size");
    EXPECT_TRUE(sizeof(FhHmdState) == 88, "FhHmdState size");
    EXPECT_TRUE(sizeof(FhControllerState) == 1112, "FhControllerState size");
    EXPECT_TRUE(sizeof(FhHapticFeedback) == 32, "FhHapticFeedback size");
    EXPECT_TRUE(sizeof(FhSharedState) == 2376, "FhSharedState size");
}

static void testKinematicExtrapolation() {
    const double pos[3] = {1.0, 1.5, -0.5};
    const double rot[4] = {1.0, 0.0, 0.0, 0.0};
    const float vel[3] = {2.0f, -1.0f, 0.5f};
    const float ang_vel[3] = {0.0f, 3.14159265f, 0.0f}; // 180 deg/s around +Y

    // Normal dt = 0.02s -> 3.6 deg around Y
    const auto p1 = freehands::extrapolatePose(pos, rot, vel, ang_vel, 0.02, 0.06);
    EXPECT_NEAR(p1.pos[0], 1.04, 1e-6, "pos.x extrap");
    EXPECT_NEAR(p1.pos[1], 1.48, 1e-6, "pos.y extrap");
    EXPECT_NEAR(p1.pos[2], -0.49, 1e-6, "pos.z extrap");
    const double qnorm = std::sqrt(
        p1.rot_wxyz[0] * p1.rot_wxyz[0] + p1.rot_wxyz[1] * p1.rot_wxyz[1] +
        p1.rot_wxyz[2] * p1.rot_wxyz[2] + p1.rot_wxyz[3] * p1.rot_wxyz[3]
    );
    EXPECT_NEAR(qnorm, 1.0, 1e-9, "unit quaternion norm");
    EXPECT_TRUE(p1.rot_wxyz[2] > 0.02, "positive Y rotation component");

    // Safety clamp dt = 1.0s -> clamped to 0.06s
    const auto p2 = freehands::extrapolatePose(pos, rot, vel, ang_vel, 1.0, 0.06);
    EXPECT_NEAR(p2.applied_dt_s, 0.06, 1e-9, "dt safety clamp");
    EXPECT_NEAR(p2.pos[0], 1.12, 1e-6, "clamped pos.x");

    // 90 Hz SLERP smoothing midpoint check (0 deg -> 90 deg around Y at alpha=0.5 -> 45 deg)
    const std::array<double, 4> q0 = {1.0, 0.0, 0.0, 0.0};
    const std::array<double, 4> q90 = {0.70710678, 0.0, 0.70710678, 0.0};
    const auto q45 = freehands::slerpQuat(q0, q90, 0.5);
    EXPECT_NEAR(q45[0], std::cos(3.14159265 / 8.0), 1e-5, "slerp midpoint w");
    EXPECT_NEAR(q45[2], std::sin(3.14159265 / 8.0), 1e-5, "slerp midpoint y");
    const double a90 = freehands::expSmoothAlpha(1.0 / 90.0, 0.030);
    EXPECT_TRUE(a90 > 0.25 && a90 < 0.40, "90Hz exp smooth alpha range");
}

static void testSeqlockConcurrency() {
#ifdef _WIN32
    const char* test_shm = "Local\\FreeHands_Test_Seqlock_Unit";
    HANDLE hMap = CreateFileMappingA(
        INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(FhSharedState), test_shm
    );
    EXPECT_TRUE(hMap != nullptr, "CreateFileMappingA");
    auto* shared = static_cast<FhSharedState*>(
        MapViewOfFile(hMap, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(FhSharedState))
    );
    EXPECT_TRUE(shared != nullptr, "MapViewOfFile");
    std::memset(shared, 0, sizeof(FhSharedState));
    shared->magic = FH_IPC_MAGIC;
    shared->version = FH_IPC_VERSION;

    std::atomic<bool> done{false};
    std::thread writer([&]() {
        uint64_t seq = 0;
        for (uint64_t i = 1; i <= 50000; ++i) {
            shared->seq = ++seq; // odd
            std::atomic_thread_fence(std::memory_order_release);
            shared->timestamp_qpc_us = static_cast<int64_t>(i);
            shared->hmd.pos[0] = static_cast<double>(i);
            shared->controllers[1].pos[2] = static_cast<double>(i) * 2.0;
            std::atomic_thread_fence(std::memory_order_release);
            shared->seq = ++seq; // even
        }
        done.store(true);
    });

    freehands::ShmReader reader(test_shm);
    FhSharedState snap{};
    int consistent_reads = 0;
    int torn_reads = 0;
    while (!done.load() || consistent_reads < 100) {
        if (reader.readLatest(snap)) {
            ++consistent_reads;
            if (snap.timestamp_qpc_us > 0) {
                if (std::abs(snap.hmd.pos[0] - static_cast<double>(snap.timestamp_qpc_us)) > 1e-6 ||
                    std::abs(snap.controllers[1].pos[2] - static_cast<double>(snap.timestamp_qpc_us) * 2.0) > 1e-6) {
                    ++torn_reads;
                }
            }
        }
    }
    writer.join();
    reader.detach();
    UnmapViewOfFile(shared);
    CloseHandle(hMap);

    EXPECT_TRUE(consistent_reads >= 100, "seqlock read count");
    EXPECT_TRUE(torn_reads == 0, "zero torn reads under contention");
#endif
}

static int runLiveCrossProcessCheck(const std::string& shm_name) {
    freehands::ShmReader reader(shm_name);
    FhSharedState snap{};
    if (!reader.readLatest(snap)) {
        std::cerr << "Failed to read live shared memory: " << shm_name << "\n";
        return 2;
    }
    // Emit JSON-like line for Python pytest cross-process ABI verification
    std::cout
        << "{\"magic\":" << snap.magic
        << ",\"version\":" << snap.version
        << ",\"seq\":" << snap.seq
        << ",\"flags\":" << snap.flags
        << ",\"hmd_y\":" << snap.hmd.pos[1]
        << ",\"r_trigger\":" << snap.controllers[FH_HAND_RIGHT].trigger
        << ",\"r_buttons\":" << snap.controllers[FH_HAND_RIGHT].buttons
        << ",\"r_bone30_x\":" << snap.controllers[FH_HAND_RIGHT].bones[30].pos[0]
        << "}\n";
    // Also exercise reverse haptic write so Python verifies bidirectional IPC!
    reader.writeHapticPulse(FH_HAND_RIGHT, 0.75f, 0.12f);
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--live-shm-check") {
        return runLiveCrossProcessCheck(argv[2]);
    }

    testAbiLayout();
    testKinematicExtrapolation();
    testSeqlockConcurrency();

    if (g_failures == 0) {
        std::cout << "[PASS] All C++ driver core tests passed.\n";
        return 0;
    }
    std::cerr << "[FAIL] " << g_failures << " test(s) failed.\n";
    return 1;
}
