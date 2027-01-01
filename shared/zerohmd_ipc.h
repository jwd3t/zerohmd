#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZH_IPC_MAGIC 0x444D485Au /* "ZHMD" */
#define ZH_IPC_VERSION 1u
#define ZH_MAX_BONES 31
#define ZH_HAND_LEFT 0
#define ZH_HAND_RIGHT 1
#define ZH_SHM_NAME_A "Local\\ZeroHMD_VR_SharedMem_v1"

/* ZhSharedState::flags bitmasks */
#define ZH_FLAG_ACTIVE (1u << 0)
#define ZH_FLAG_CALIBRATED (1u << 1)
#define ZH_FLAG_PAUSED (1u << 2)
#define ZH_FLAG_OCULUS_PROFILE (1u << 3)

/* ZhControllerState::buttons bitmasks */
#define ZH_BTN_TRIGGER_CLICK (1u << 0)
#define ZH_BTN_TRIGGER_TOUCH (1u << 1)
#define ZH_BTN_GRIP_TOUCH (1u << 2)
#define ZH_BTN_A_CLICK (1u << 3)
#define ZH_BTN_A_TOUCH (1u << 4)
#define ZH_BTN_B_CLICK (1u << 5)
#define ZH_BTN_B_TOUCH (1u << 6)
#define ZH_BTN_THUMBSTICK_CLICK (1u << 7)
#define ZH_BTN_THUMBSTICK_TOUCH (1u << 8)
#define ZH_BTN_SYSTEM_CLICK (1u << 9)
#define ZH_BTN_SYSTEM_TOUCH (1u << 10)
#define ZH_BTN_TRACKPAD_TOUCH (1u << 11)

#pragma pack(push, 8)

/* Matches OpenVR VRBoneTransform_t layout (parent-relative local bone pose). */
typedef struct ZhBoneTransform {
    float pos[4]; /* x, y, z, w=1.0f */
    float rot[4]; /* w, x, y, z (OpenVR HmdQuaternionf_t order) */
} ZhBoneTransform;

typedef struct ZhHmdState {
    double pos[3];            /* meters, OpenVR right-handed (+X right, +Y up, -Z forward) */
    double rot[4];            /* w, x, y, z (OpenVR HmdQuaternion_t order) */
    float vel[3];             /* m/s */
    float ang_vel[3];         /* rad/s */
    float playspace_yaw_rad;  /* accumulated snap/smooth turn yaw */
    uint32_t valid;           /* 1 if actively tracked */
} ZhHmdState;

typedef struct ZhControllerState {
    double pos[3];            /* meters */
    double rot[4];            /* w, x, y, z */
    float vel[3];             /* m/s */
    float ang_vel[3];         /* rad/s */
    float trigger;            /* [0.0, 1.0] */
    float grip;               /* [0.0, 1.0] */
    float thumbstick_x;       /* [-1.0, 1.0] */
    float thumbstick_y;       /* [-1.0, 1.0] */
    float trackpad_x;         /* [-1.0, 1.0] */
    float trackpad_y;         /* [-1.0, 1.0] */
    float confidence;         /* [0.0, 1.0] tracking quality */
    uint32_t buttons;         /* ZH_BTN_* bitmask */
    uint32_t connected;       /* 1 if virtual controller active */
    uint32_t skeleton_valid;  /* 1 if bones[0..30] populated */
    ZhBoneTransform bones[ZH_MAX_BONES];
} ZhControllerState;

/* Driver -> Engine reverse haptic pulse channel (written only by SteamVR driver). */
typedef struct ZhHapticFeedback {
    uint64_t left_seq;
    float left_amplitude;
    float left_duration_s;
    uint64_t right_seq;
    float right_amplitude;
    float right_duration_s;
} ZhHapticFeedback;

typedef struct ZhSharedState {
    uint32_t magic;
    uint32_t version;
    uint64_t seq;             /* Seqlock counter: odd = write in progress, even = committed */
    int64_t timestamp_qpc_us; /* Monotonic Windows QPC timestamp in microseconds */
    uint32_t flags;           /* ZH_FLAG_* bitmask */
    uint32_t reserved;
    ZhHmdState hmd;
    ZhControllerState controllers[2]; /* 0 = Left, 1 = Right */
    ZhHapticFeedback haptics;
} ZhSharedState;

#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(ZhBoneTransform) == 32, "ZhBoneTransform ABI size mismatch");
static_assert(sizeof(ZhHmdState) == 88, "ZhHmdState ABI size mismatch");
static_assert(sizeof(ZhControllerState) == 1112, "ZhControllerState ABI size mismatch");
static_assert(sizeof(ZhHapticFeedback) == 32, "ZhHapticFeedback ABI size mismatch");
static_assert(sizeof(ZhSharedState) == 2376, "ZhSharedState ABI size mismatch");
static_assert(offsetof(ZhSharedState, seq) == 8, "seq offset mismatch");
static_assert(offsetof(ZhSharedState, hmd) == 32, "hmd offset mismatch");
static_assert(offsetof(ZhSharedState, controllers) == 120, "controllers offset mismatch");
static_assert(offsetof(ZhSharedState, haptics) == 2344, "haptics offset mismatch");
}
#endif
