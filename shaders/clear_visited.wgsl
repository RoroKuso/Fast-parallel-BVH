struct TreeNode {
    _pad0: vec3<u32>,
    visited: u32,
    _pad1: vec4<f32>, _pad2: vec4<f32>,
};

@group(0) @binding(0) var<storage, read_write> treeNodes: array<TreeNode>;
@group(0) @binding(1) var<uniform> num_leaves: u32;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < num_leaves - 1u) {
        treeNodes[id.x].visited = 0u;
    }
}