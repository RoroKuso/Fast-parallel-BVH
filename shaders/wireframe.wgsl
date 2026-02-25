struct TreeNode {
    leftChild: u32, 
    rightChild: u32, 
    parent: u32, 
    visited: u32,
    aabbMin: vec4<f32>, 
    aabbMax: vec4<f32>,
};

struct Uniforms {
    viewProjectionMatrix : mat4x4<f32>,
    color : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(2) var<storage, read> treeNodes: array<TreeNode>;

struct VertexOutput {
    @builtin(position) position : vec4<f32>,
};

@vertex
fn vert_main(@location(0) position : vec3<f32>, @builtin(instance_index) instanceIdx: u32) -> VertexOutput {
    let node = treeNodes[instanceIdx];
    let worldPos = node.aabbMin.xyz + position * (node.aabbMax.xyz - node.aabbMin.xyz);
    var output : VertexOutput;
    output.position = uniforms.viewProjectionMatrix * vec4<f32>(worldPos, 1.0);
    return output;
}

@fragment
fn frag_main() -> @location(0) vec4<f32> {
    // return uniforms.color; // Draw solid color (e.g., Green)
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}