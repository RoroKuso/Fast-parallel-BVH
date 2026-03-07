struct Triangle {
    v0: vec3<f32>, pad0: f32,
    v1: vec3<f32>, pad1: f32,
    v2: vec3<f32>, pad2: f32,
};

struct AABB {
    min: vec3<f32>, pad0: f32,
    max: vec3<f32>, pad1: f32,
};

// bindings
@group(0) @binding(0) var<storage, read> inputTriangles: array<Triangle>;
@group(0) @binding(1) var<storage, read> inputAABBs: array<AABB>;
@group(0) @binding(2) var<storage, read_write> outputAABBs: array<AABB>;

// shared memory
var<workgroup> sharedMin: array<vec3<f32>, 256>;
var<workgroup> sharedMax: array<vec3<f32>, 256>;

@compute @workgroup_size(256)
fn reduce_triangles(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(workgroup_id) group_id: vec3<u32>) {
    let tid = local_id.x;
    let index = global_id.x;

    if (index < arrayLength(&inputTriangles)) {
        let t = inputTriangles[index];
        sharedMin[tid] = min(min(t.v0, t.v1), t.v2);
        sharedMax[tid] = max(max(t.v0, t.v1), t.v2);
    } else {
        sharedMin[tid] = vec3<f32>(1e30);
        sharedMax[tid] = vec3<f32>(-1e30);
    }
    workgroupBarrier();

    // reduce 256 -> 128 -> ...
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sharedMin[tid] = min(sharedMin[tid], sharedMin[tid + s]);
            sharedMax[tid] = max(sharedMax[tid], sharedMax[tid + s]);
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        outputAABBs[group_id.x].min = sharedMin[0];
        outputAABBs[group_id.x].max = sharedMax[0];
    }
}

@compute @workgroup_size(256)
fn reduce_aabbs(@builtin(global_invocation_id) global_id: vec3<u32>, @builtin(local_invocation_id) local_id: vec3<u32>, @builtin(workgroup_id) group_id: vec3<u32>) {
    let tid = local_id.x;
    let index = global_id.x;

    if (index < arrayLength(&inputAABBs)) {
        sharedMin[tid] = inputAABBs[index].min;
        sharedMax[tid] = inputAABBs[index].max;
    } else {
        sharedMin[tid] = vec3<f32>(1e30);
        sharedMax[tid] = vec3<f32>(-1e30);
    }
    workgroupBarrier();

    // reduce
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            sharedMin[tid] = min(sharedMin[tid], sharedMin[tid + s]);
            sharedMax[tid] = max(sharedMax[tid], sharedMax[tid + s]);
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        outputAABBs[group_id.x].min = sharedMin[0];
        outputAABBs[group_id.x].max = sharedMax[0];
    }
}