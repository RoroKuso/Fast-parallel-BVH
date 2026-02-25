// We now fill the radix tree nodes with AABB boxes, using a parallel bottom-up method.

struct Triangle {
    v0: vec3<f32>, pad0: f32,
    v1: vec3<f32>, pad1: f32,
    v2: vec3<f32>, pad2: f32,
};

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

struct AABB {
    min: vec3<f32>, pad0: f32,
    max: vec3<f32>, pad1: f32,
};


@group(0) @binding(0) var<storage, read> inputTriangles: array<Triangle>;
@group(0) @binding(1) var<storage, read> keys: array<MortonCode>;
@group(0) @binding(2) var<storage, read_write> treeNodes: array<TreeNode>;


@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    let num_leaves = arrayLength(&keys);

    if (index >= num_leaves) {
        return;
    }

    // first initialize aabb of leafs
    let t_idx = keys[index].triangleIndex;
    let t = inputTriangles[t_idx];
    let node_idx = num_leaves - 1 + index;
    let minBound = min(min(t.v0, t.v1), t.v2);
    let maxBound = max(max(t.v0, t.v1), t.v2);
    treeNodes[node_idx].aabbMin = vec4<f32>(minBound, 0.0);
    treeNodes[node_idx].aabbMax = vec4<f32>(maxBound, 0.0);

    // Now go up the tree starting from the leaves. Update internal node when visited twice to make sure all children are updated
    var current_node = node_idx;
    while (current_node != 0) {
        current_node = treeNodes[current_node].parent;

        let old_visited = atomicAdd(&treeNodes[current_node].visited, 1u);
        if (old_visited == 0) { // visited once, skip
            break;
        }

        // visited twice, can update
        let left_idx = treeNodes[current_node].leftChild;
        let right_idx = treeNodes[current_node].rightChild;
        let minBound = min(treeNodes[left_idx].aabbMin.xyz, treeNodes[right_idx].aabbMin.xyz);
        let maxBound = max(treeNodes[left_idx].aabbMax.xyz, treeNodes[right_idx].aabbMax.xyz);
        treeNodes[current_node].aabbMin = vec4<f32>(minBound, 0.0);
        treeNodes[current_node].aabbMax = vec4<f32>(maxBound, 0.0);
        
    }
}