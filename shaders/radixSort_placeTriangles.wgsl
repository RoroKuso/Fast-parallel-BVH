
struct MortonCode {
    code: u32,
    triangleIndex: u32,
};

struct Uniforms {
    shift: u32,
};


// Bindings
@group(0) @binding(0) var<storage, read> keys: array<MortonCode>;
@group(0) @binding(1) var<storage, read> offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> sortedKeys: array<MortonCode>;
@group(0) @binding(3) var<uniform> shiftUniform: Uniforms;

var<workgroup> local_bins: array<u32, 256>; // thread to bin id
var<workgroup> local_offsets: array<u32, 256>; // thread to offset
var<workgroup> local_counts: array<u32, 16>; // number of element in bins (updated each time we add an element), used to offset


@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let tid = local_id.x;
    let index = global_id.x;
    
    var bin = 16u; // default
    if (index < arrayLength(&keys)) {
        let morton_seq = keys[index].code;
        bin = (morton_seq >> shiftUniform.shift) & 0xFu;
    }
    local_bins[tid] = bin;
    workgroupBarrier();

    // stable scan, thread 0 only
    if (tid == 0u) {
        // initialize local counts
        for (var b = 0u; b < 16u; b++) {
            local_counts[b] = 0u;
        }
        // Loop from thread 0 to 255 to maintain stability
        for (var i = 0u; i < 256u; i++) {
            let b = local_bins[i];
            if (b < 16u) {
                local_offsets[i] = local_counts[b];
                local_counts[b]++;
            }
        }
    }
    workgroupBarrier();

    if (index < arrayLength(&keys)) {
        let global_bin_start = offsets[(group_id.x * 16u) + bin];
        let final_destination = global_bin_start + local_offsets[tid];
        sortedKeys[final_destination] = keys[index];
        // sortedKeys[index] = keys[index];
        // sortedKeys[index].triangleIndex = 9999u;
    }

}