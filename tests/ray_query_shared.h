#pragma once
#include <NoGraphicsAPIUtility/shader_types.h>

struct RayQueryRay
{
    float3 origin;
    float3 direction;
};

struct RayQueryHit
{
    float distance; // -1 for a miss
    uint32 instance;
    uint32 geometry;
    uint32 primitive;
};

struct RayQueryRoot
{
    uint64 scene;
    RayQueryRay* rays;
    RayQueryHit* hits;
    uint32 padding[2];
};

#if !defined(__SLANG__)
static_assert(sizeof(RayQueryRoot) == 32 && sizeof(RayQueryRay) == 24 && sizeof(RayQueryHit) == 16);
#endif
