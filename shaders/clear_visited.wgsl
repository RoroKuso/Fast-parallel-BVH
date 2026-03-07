struct TreeNode {
    leftChild: u32,
    rightChild: u32,
    parent: u32,
    visited: u32,
    aabbMin: vec4<f32>, 
    aabbMax: vec4<f32>,
};

struct Uniforms {
    num_leaves: u32,
};

@group(0) @binding(0) var<storage, read_write> treeNodes: array<TreeNode>;
@group(0) @binding(1) var<uniform> uniforms: Uniforms;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let total_nodes = uniforms.num_leaves * 2u - 1u;
    
    if (id.x < total_nodes) {
        treeNodes[id.x].visited = 0u;
    }
}