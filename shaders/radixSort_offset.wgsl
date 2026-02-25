// This compute shader is the 2nd step of the radix sort. It takes the histogram array for the bins, and returns the offset for each bin so that we can later know at which bin index to place sorted triangles.
// Intentionally sequential (since we use group of size 1). We could do it on CPU but that would require moving the buffer from GPU to CPU and then again to GPU which might be too inefficient.
// Also there are ways to do this in parallel but I am not doing that for now.

// Bindings
@group(0) @binding(0) var<storage, read> histograms: array<u32>;
@group(0) @binding(1) var<storage, read_write> offsets: array<u32>;


@compute @workgroup_size(1) 
fn main() {
    var running_total = 0u;
    let num_workgroups = arrayLength(&histograms) / 16u;

    for (var bin = 0u; bin < 16u; bin++) {
        for (var wg = 0u; wg < num_workgroups; wg++) {
            let index = (wg * 16u) + bin;

            let count = histograms[index];
            offsets[index] = running_total;
            running_total += count;
        }
    }
}