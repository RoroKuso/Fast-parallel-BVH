// compute centroids of triangles and convert them to morton code using AABB for normalization
// The morton code are 30 bits sequences
// Hence each x, y, z coordinate has to be coded on 10 bits

struct Triangle {
    v0: vec3<f32>, pad0: f32,
    v1: vec3<f32>, pad1: f32,
    v2: vec3<f32>, pad2: f32,
};

struct AABB {
    min: vec3<f32>, pad0: f32,
    max: vec3<f32>, pad1: f32,
};

struct MortonCode {
    code: u32,
    triangleIndex: u32,
};

// bindings
@group(0) @binding(0) var<storage, read> inputTriangles : array<Triangle>;
@group(0) @binding(1) var<storage, read> sceneBounds : array<AABB>;
@group(0) @binding(2) var<storage, read_write> outputCode : array<MortonCode>;


// xxxxxxxxxx -> ..x..x..x..x..x
fn expandBits(v: u32) -> u32 {
    var x = v;
    x = (x * 0x00010001u) & 0xFF0000FFu;
    x = (x * 0x00000101u) & 0x0F00F00Fu;
    x = (x * 0x00000011u) & 0xC30C30C3u;
    x = (x * 0x00000005u) & 0x49249249u;
    return x;
}

// Calculates the 30-bit Morton code for a 3D point in [0,1]
fn morton3D(pos: vec3<f32>) -> u32 {
    let x = u32(min(max(pos.x * 1024.0, 0.0), 1023.0));
    let y = u32(min(max(pos.y * 1024.0, 0.0), 1023.0));
    let z = u32(min(max(pos.z * 1024.0, 0.0), 1023.0));

    return expandBits(x) | (expandBits(y) << 1u) | (expandBits(z) << 2u);
}

@compute @workgroup_size(256)
fn generate_keys(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= arrayLength(&inputTriangles)) { return; }

    let tri = inputTriangles[index];
    let centroid = (tri.v0 + tri.v1 + tri.v2) / 3.0;
    
    let globalBounds = sceneBounds[0];
    let normalizedPos = (centroid - globalBounds.min) / max(globalBounds.max - globalBounds.min, vec3<f32>(0.0001));

    let code = morton3D(normalizedPos);
    
    outputCode[index].code = code;
    outputCode[index].triangleIndex = index;
}

