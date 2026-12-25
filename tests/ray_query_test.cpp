#include "shader_code.h"
#include "ray_query_shared.h"
#include <math.h>
#include <string.h>

using namespace gpu;

static const uint32 ray_count = 8;
static const uint32 vertex_stride = 20; // Positions inside larger vertices.

static byte* take(byte*& at, SizeAlign size) noexcept
{
    const uintptr aligned = (reinterpret_cast<uintptr>(at) + size.align - 1) / size.align * size.align;
    at = reinterpret_cast<byte*>(aligned + size.size);
    return reinterpret_cast<byte*>(aligned);
}

static SizeAlign larger(SizeAlign a, SizeAlign b) noexcept
{
    return {.size = a.size > b.size ? a.size : b.size, .align = a.align};
}

// Two unit triangles that share the plane z: the first spans x 0 to 1, the second x 2 to 3.
static void write_triangles(byte* cpu, float z) noexcept
{
    const float positions[6][3] = {{0, 0, z}, {1, 0, z}, {0, 1, z}, {2, 0, z}, {3, 0, z}, {2, 1, z}};
    for (uint32 vertex = 0; vertex < 6; ++vertex) memcpy(cpu + vertex * vertex_stride, positions[vertex], sizeof(positions[vertex]));
}

int main()
{
    const Span<byte> code = read_shader(NOGRAPHICSAPI_RAY_QUERY_PATH);
    if (!code.data) return 1;
    const DeviceInit initialized = create_device({.timestamp_query_count = 0, .allow_descriptor_buffer_fallback = true, .ray_query = true});
    if (initialized.error != Error::none) { free(code.data); return initialized.error == Error::unsupported ? 77 : 1; }
    Device* device = initialized.device;
    if (!get_device_caps(device).ray_query)
    {
        printf("The device has no ray queries.\n");
        free(code.data);
        destroy_device(device);
        return 77;
    }
    PSO* pso = create_compute_pso(device, {.code = {code.data, code.size}, .entry_point = "computeMain", .threadgroup_size = {.x = 8, .y = 1, .z = 1}});
    free(code.data);
    if (!pso) { destroy_device(device); return 1; }

    // Upload: root, rays, vertices of the opaque and the cutout geometry, indices, instances
    const GpuHeap upload = create_gpu_heap(device, 4096);
    const GpuHeap data = create_gpu_heap(device, 4096, MemoryType::gpu_only);
    const GpuHeap readback = create_gpu_heap(device, 256, MemoryType::readback);
    const uint64 rays_at = 1024, opaque_at = 1536, cutout_at = 1792, indices_at = 2048, instances_at = 2304, upload_size = 2560;
    const uint16 indices[6] = {3, 4, 5, 0, 1, 2}; // The indexed geometry lists its triangles the other way round.

    const AccelerationStructureTriangles triangles[2] = {
        {.vertices_gpu = data.range.gpu + opaque_at, .vertex_stride = vertex_stride, .vertex_count = 6, .triangle_count = 2},
        {.vertices_gpu = data.range.gpu + cutout_at, .vertex_stride = vertex_stride, .vertex_count = 6, .indices_gpu = data.range.gpu + indices_at,
         .index_type = IndexType::uint16, .triangle_count = 2, .opaque = false},
    };
    const AccelerationStructureDesc bottom_desc{.triangles = {triangles, 2}, .allow_update = true};
    const AccelerationStructureDesc top_desc{.type = AccelerationStructureType::top_level, .instances_gpu = data.range.gpu + instances_at,
                                             .instance_count = 2, .allow_update = true};
    const AccelerationStructureSizes bottom_sizes = get_acceleration_structure_sizes(device, bottom_desc);
    const AccelerationStructureSizes top_sizes = get_acceleration_structure_sizes(device, top_desc);
    const SizeAlign scratch_size = larger(larger(bottom_sizes.build_scratch, bottom_sizes.update_scratch), larger(top_sizes.build_scratch, top_sizes.update_scratch));
    const GpuHeap structures = create_gpu_heap(device, bottom_sizes.storage.size + top_sizes.storage.size + scratch_size.size +
        2 * bottom_sizes.storage.align + scratch_size.align, MemoryType::gpu_only);
    byte* at = structures.range.gpu;
    AccelerationStructure* bottom = create_acceleration_structure(device, bottom_desc.type,
        {.gpu = take(at, bottom_sizes.storage), .size = bottom_sizes.storage.size});
    AccelerationStructure* top = create_acceleration_structure(device, top_desc.type, {.gpu = take(at, top_sizes.storage), .size = top_sizes.storage.size});
    const GpuRange scratch{.gpu = take(at, scratch_size), .size = scratch_size.size};
    if (!bottom || !top) return 1;

    CommandPool* pool = create_command_pool(device);
    TimelinePoint completion{.semaphore = create_timeline_semaphore(device)};
    bool valid = true;
    for (uint32 pass = 0; pass < 2; ++pass)
    {
        const bool update = pass == 1;
        const float opaque_z = update ? 6.0f : 4.0f; // The update moves the triangles, and the second instance from x 10 to x 20.
        const float second_x = update ? 20.0f : 10.0f;
        const RayQueryRoot root{.scene = get_acceleration_structure_address(top), .rays = reinterpret_cast<RayQueryRay*>(data.range.gpu + rays_at),
                                .hits = reinterpret_cast<RayQueryHit*>(data.range.gpu)};
        const float xs[ray_count] = {0.2f, 2.2f, 1.5f, 10.2f, 12.2f, 20.2f, 22.2f, -1.0f};
        RayQueryRay rays[ray_count];
        for (uint32 ray = 0; ray < ray_count; ++ray) rays[ray] = {.origin = {.x = xs[ray], .y = 0.2f, .z = 0.0f}, .direction = {.x = 0.0f, .y = 0.0f, .z = 1.0f}};
        AccelerationStructureInstance instances[2];
        for (uint32 index = 0; index < 2; ++index)
        {
            instances[index].custom_index_and_mask = 0xff000000u | (index + 7u);
            instances[index].bottom_level = get_acceleration_structure_address(bottom);
        }
        instances[1].transform[0][3] = second_x;
        memcpy(upload.range.cpu, &root, sizeof(root));
        memcpy(upload.range.cpu + rays_at, rays, sizeof(rays));
        write_triangles(upload.range.cpu + opaque_at, opaque_z);
        write_triangles(upload.range.cpu + cutout_at, opaque_z - 1.0f);
        memcpy(upload.range.cpu + indices_at, indices, sizeof(indices));
        memcpy(upload.range.cpu + instances_at, instances, sizeof(instances));

        CommandBuffer* commands = begin_commands(pool);
        copy_memory(commands, {.gpu = upload.range.gpu + rays_at, .size = upload_size - rays_at}, {.gpu = data.range.gpu + rays_at, .size = upload_size - rays_at});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::acceleration_structure_build | Stage::compute,
                Access::acceleration_structure_input_read | Access::shader_read);
        build_acceleration_structure(commands, bottom_desc, bottom, scratch, update ? bottom : nullptr);
        barrier(commands, Stage::acceleration_structure_build, Access::acceleration_structure_write, Stage::acceleration_structure_build,
                Access::acceleration_structure_read | Access::acceleration_structure_write);
        build_acceleration_structure(commands, top_desc, top, scratch, update ? top : nullptr);
        barrier(commands, Stage::acceleration_structure_build, Access::acceleration_structure_write, Stage::compute, Access::acceleration_structure_read);
        bind_pso(commands, pso);
        dispatch(commands, upload.range.gpu, {.x = 1, .y = 1, .z = 1});
        barrier(commands, Stage::compute, Access::shader_write, Stage::transfer, Access::transfer_read);
        copy_memory(commands, {.gpu = data.range.gpu, .size = sizeof(RayQueryHit) * ray_count}, {.gpu = readback.range.gpu, .size = sizeof(RayQueryHit) * ray_count});
        barrier(commands, Stage::transfer, Access::transfer_write, Stage::host, Access::host_read);
        end_commands(commands);
        submit(device, {.commands = {commands}, .completion = {.semaphore = completion.semaphore, .value = ++completion.value}});
        wait_timeline(completion);
        reset_command_pool(pool);

        // The cutout lies in front. It lets rays through its first triangle in index order, which is the one at x 2 to 3.
        const RayQueryHit cutout{.distance = opaque_z - 1.0f, .instance = 7, .geometry = 1, .primitive = 1};
        const RayQueryHit opaque{.distance = opaque_z, .instance = 7, .geometry = 0, .primitive = 1};
        const RayQueryHit miss{.distance = -1.0f};
        RayQueryHit expected[ray_count] = {cutout, opaque, miss, miss, miss, miss, miss, miss};
        const uint32 second = update ? 5 : 3;
        expected[second] = cutout;
        expected[second + 1] = opaque;
        expected[second].instance = expected[second + 1].instance = 8;
        RayQueryHit hits[ray_count];
        memcpy(hits, readback.range.cpu, sizeof(hits));
        bool passed = true;
        for (uint32 ray = 0; ray < ray_count; ++ray)
        {
            const RayQueryHit& hit = hits[ray];
            if (fabsf(hit.distance - expected[ray].distance) <= 1e-4f && hit.instance == expected[ray].instance &&
                hit.geometry == expected[ray].geometry && hit.primitive == expected[ray].primitive) continue;
            printf("Ray %u: distance %g, instance %u, geometry %u, primitive %u; expected %g, %u, %u, %u\n", ray, hit.distance, hit.instance, hit.geometry,
                   hit.primitive, expected[ray].distance, expected[ray].instance, expected[ray].geometry, expected[ray].primitive);
            passed = false;
        }
        printf("Ray queries after %s: %s\n", update ? "an update" : "a build", passed ? "passed" : "failed");
        valid &= passed;
    }
    wait_idle(device);
    destroy_acceleration_structure(top);
    destroy_acceleration_structure(bottom);
    destroy_command_pool(pool);
    destroy_timeline_semaphore(completion.semaphore);
    destroy_gpu_heap(structures);
    destroy_gpu_heap(readback);
    destroy_gpu_heap(data);
    destroy_gpu_heap(upload);
    destroy_pso(pso);
    destroy_device(device);
    return valid ? 0 : 1;
}
