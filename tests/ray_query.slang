#include <NoGraphicsAPI/shader.slang>
#include "ray_query_shared.h"
GPU_ROOT(RayQueryRoot, root, 16);

// Takes every opaque hit, and of non-opaque triangles only the odd ones, as a cutout texture would
[numthreads(8, 1, 1)]
void computeMain(uint lane : SV_DispatchThreadID)
{
    const RayQueryRay input = root.rays[lane];
    const RayDesc ray = {input.origin, 0.0f, input.direction, 100.0f};
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(RaytracingAccelerationStructure(root.scene), RAY_FLAG_NONE, 0xff, ray);
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE && (query.CandidatePrimitiveIndex() & 1) != 0)
            query.CommitNonOpaqueTriangleHit();
    }
    RayQueryHit hit = {-1.0f, 0, 0, 0};
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        hit = {query.CommittedRayT(), query.CommittedInstanceID(), query.CommittedGeometryIndex(), query.CommittedPrimitiveIndex()};
    root.hits[lane] = hit;
}
