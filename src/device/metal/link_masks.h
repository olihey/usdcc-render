// Shadow linking within the 8 bits Metal has for an instance's mask, for the device and the kernels.
//
// The device numbers the linking categories so that those that shadows ask for come first
// (metal_device.mm). Up to 7 of them fit beside UCR_LINK_EVERYONE. Where a scene has more, its
// instance acceleration structure is made once for every 7, and a shadow ray takes the one that
// has its light's (UCR_FEATURE_SHADOW_GROUPS).
#pragma once

#include "kernel/scene/scene_types.h"

#define UCR_SHADOW_GROUP_BITS 7u

// The bits of a link mask in the acceleration structure of a group: UCR_LINK_EVERYONE and the group's.
inline uint32_t ucr_shadow_group_mask(uint32_t linkMask, uint32_t group)
{
    return (linkMask & UCR_LINK_EVERYONE) | ((linkMask >> (group * UCR_SHADOW_GROUP_BITS)) & 0xfeu);
}
