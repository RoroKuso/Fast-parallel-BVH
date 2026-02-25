// This compute shader is the first step for radix sort. It counts the number of triangles in each bin.

struct MortonCode {
    code: u32,
    triangleIndex: u32,
};

struct Uniforms {
    shift: u32,
};

// Bindings
@group(0) @binding(0) var<storage, read> keys: array<MortonCode>;
@group(0) @binding(1) var<storage, read_write> histograms: array<u32>;
@group(0) @binding(2) var<uniform> shiftUniform: Uniforms;

// Shared memory
var<workgroup> local_hist: array<atomic<u32>, 16>; // we go over the morton code 4 bits at a time, hence the 16 bins 

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let tid = local_id.x;
    let index = global_id.x;
    

    // 16 shared bins. first 16 thread initialize them
    if (tid < 16u) {
        atomicStore(&local_hist[tid], 0u);
    }
    workgroupBarrier(); // all threads have to wait until initialization done

    // All 256 threads using to count the morton code in the bins
    if (index < arrayLength(&keys)) {
        let morton_seq = keys[index].code;
        // take the 4 bits of the current shift
        let bin = (morton_seq >> shiftUniform.shift) & 0xFu;
        atomicAdd(&local_hist[bin], 1u);
    }
    workgroupBarrier();

    // write results to global array
    if (tid < 16u) {
        let count = atomicLoad(&local_hist[tid]);
        let global_hist_index = (group_id.x * 16u) + tid;
        histograms[global_hist_index] = count;
    }
}