// Construction of a radix tree that will serve as initial BVH. Based on Karras 2012.

struct MortonCode {
    code: u32,
    triangleIndex: u32,
};

struct TreeNode {
    leftChild: u32,
    rightChild: u32,
    parent: u32,
    visited: atomic<u32>,
    aabbMin: vec4<f32>, 
    aabbMax: vec4<f32>,
};

struct Uniforms {
    num_leaves: u32,
};

@group(0) @binding(0) var<storage, read> keys: array<MortonCode>; // ordered keys
@group(0) @binding(1) var<storage, read_write> treeNodes: array<TreeNode>;
@group(0) @binding(2) var<uniform> bvhUniforms: Uniforms;

// Compute length of longest common prefix between keys i and j
fn delta(i: i32, j: i32, num_leaves: i32) -> i32 {
    if (j < 0 || j >= num_leaves) {
        return -1;
    }

    let ki = keys[i].code;
    let kj = keys[j].code;
    
    if (ki != kj) {
        return i32(countLeadingZeros(ki ^ kj));
    }
    
    // if ki = kj, use i and j as a fallback (karras 2012) 
    return 32 + i32(countLeadingZeros(u32(i) ^ u32(j)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let i = i32(global_id.x);
    let num_leaves = i32(bvhUniforms.num_leaves);

    if (i >= num_leaves - 1) {
        return;
    }

    var d = -1;
    if (delta(i, i+1, num_leaves) > delta(i, i-1, num_leaves)) {
        d = 1;
    }
    

    // Compute upper bound for the length of the range
    let delta_min = delta(i, i - d, num_leaves);
    var l_max = 2;
    while (delta(i, i + l_max * d, num_leaves) > delta_min) {
        l_max = l_max * 2;
    }

    // Find the other end using binary search
    var l = 0;
    for (var t = l_max / 2; t >= 1; t = t / 2) {
        if (delta(i, i + (l + t)*d, num_leaves) > delta_min) {
            l = l + t;
        }
    }
    let j = i + l * d;

    // Find the split position using binary search
    // let delta_node = delta(i, j, num_leaves);
    // var s = 0;
    // var tmp_l = l;
    // var ts = (tmp_l+1) / 2;
    // while (ts >= 1) {
    //     if (delta(i, i + (s + ts) * d, num_leaves) > delta_node) {
    //         s = s + ts;
    //     }
    //     tmp_l = (tmp_l+1) / 2;
    //     ts = (tmp_l+1) / 2;
    // }
    let delta_node = delta(i, j, num_leaves);
    var s = 0;
    var ts = l_max / 2;
    
    while (ts >= 1) {
        if (s + ts <= l) {
            if (delta(i, i + (s + ts) * d, num_leaves) > delta_node) {
                s = s + ts;
            }
        }
        ts = ts / 2;
    }

    var gamma = i + s * d;
    if (d < 0) {
        gamma = gamma - 1;
    }

    // Output child pointers
    let min_ij = min(i, j);
    let max_ij = max(i, j);
    var left: u32;
    var right: u32;

    // [0, num_leaves - 1) are internal nodes
    if (min_ij == gamma) {
        left = u32((num_leaves - 1) + gamma); // left is a leaf
    } else {
        left = u32(gamma); // left is an internal node
    }

    if (max_ij == gamma + 1) { 
        right = u32((num_leaves - 1) + gamma + 1);
    } else {
        right = u32(gamma + 1);
    }

    treeNodes[i].leftChild = left;
    treeNodes[i].rightChild = right;
    treeNodes[left].parent = u32(i);
    treeNodes[right].parent = u32(i);
    atomicStore(&treeNodes[i].visited, 0u);
}