#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FH_IPC_MAGIC 0x46485652u /* "FHVR" */
#define FH_IPC_VERSION 1u
#define FH_MAX_BONES 31
#define FH_HAND_LEFT 0
#define FH_HAND_RIGHT 1
#define FH_SHM_NAME_A "Local\\FreeHands_VR_SharedMem_v1"

/* FhSharedState::flags bitmasks */
#define FH_FLAG_ACTIVE (1u << 0)
#define FH_FLAG_CALIBRATED (1u << 1)
#define FH_FLAG_PAUSED (1u << 2)
#define FH_FLAG_OCULUS_PROFILE (1u << 3)

/* FhControllerState::buttons bitmasks */
#define FH_BTN_TRIGGER_CLICK (1u << 0)
#define FH_BTN_TRIGGER_TOUCH (1u << 1)
#define FH_BTN_GRIP_TOUCH (1u << 2)
#define FH_BTN_A_CLICK (1u << 3)
#define FH_BTN_A_TOUCH (1u << 4)
#define FH_BTN_B_CLICK (1u << 5)
#define FH_BTN_B_TOUCH (1u << 6)
#define FH_BTN_THUMBSTICK_CLICK (1u << 7)
#define FH_BTN_THUMBSTICK_TOUCH (1u << 8)
#define FH_BTN_SYSTEM_CLICK (1u << 9)
#define FH_BTN_SYSTEM_TOUCH (1u << 10)
#define FH_BTN_TRACKPAD_TOUCH (1u << 11)

#pragma pack(push, 8)

/* Matches OpenVR VRBoneTransform_t layout (parent-relative local bone pose). */
typedef struct FhBoneTransform {
    float pos[4]; /* x, y, z, w=1.0f */
    float rot[4]; /* w, x, y, z (OpenVR HmdQuaternionf_t order) */
} FhBoneTransform;

typedef struct FhHmdState {
    double pos[3];            /* meters, OpenVR right-handed (+X right, +Y up, -Z forward) */
    double rot[4];            /* w, x, y, z (OpenVR HmdQuaternion_t order) */
    float vel[3];             /* m/s */
    float ang_vel[3];         /* rad/s */
    float playspace_yaw_rad;  /* accumulated snap/smooth turn yaw */
    uint32_t valid;           /* 1 if actively tracked */
} FhHmdState;

typedef struct FhControllerState {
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
    uint32_t buttons;         /* FH_BTN_* bitmask */
    uint32_t connected;       /* 1 if virtual controller active */
    uint32_t skeleton_valid;  /* 1 if bones[0..30] populated */
    FhBoneTransform bones[FH_MAX_BONES];
} FhControllerState;

/* Driver -> Engine reverse haptic pulse channel (written only by SteamVR driver). */
typedef struct FhHapticFeedback {
    uint64_t left_seq;
    float left_amplitude;
    float left_duration_s;
    uint64_t right_seq;
    float right_amplitude;
    float right_duration_s;
} FhHapticFeedback;

typedef struct FhSharedState {
    uint32_t magic;
    uint32_t version;
    uint64_t seq;             /* Seqlock counter: odd = write in progress, even = committed */
    int64_t timestamp_qpc_us; /* Monotonic Windows QPC timestamp in microseconds */
    uint32_t flags;           /* FH_FLAG_* bitmask */
    uint32_t reserved;
    FhHmdState hmd;
    FhControllerState controllers[2]; /* 0 = Left, 1 = Right */
    FhHapticFeedback haptics;
} FhSharedState;

#pragma pack(pop)

#ifdef __cplusplus
static_assert(sizeof(FhBoneTransform) == 32, "FhBoneTransform ABI size mismatch");
static_assert(sizeof(FhHmdState) == 88, "FhHmdState ABI size mismatch");
static_assert(sizeof(FhControllerState) == 1112, "FhControllerState ABI size mismatch");
static_assert(sizeof(FhHapticFeedback) == 32, "FhHapticFeedback ABI size mismatch");
static_assert(sizeof(FhSharedState) == 2376, "FhSharedState ABI size mismatch");
static_assert(offsetof(FhSharedState, seq) == 8, "seq offset mismatch");
static_assert(offsetof(FhSharedState, hmd) == 32, "hmd offset mismatch");
static_assert(offsetof(FhSharedState, controllers) == 120, "controllers offset mismatch");
static_assert(offsetof(FhSharedState, haptics) == 2344, "haptics offset mismatch");
}
#endif
