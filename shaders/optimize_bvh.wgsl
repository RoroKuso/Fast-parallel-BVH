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

@group(0) @binding(0) var<storage, read_write> treeNodes: array<TreeNode>;
@group(0) @binding(1) var<uniform> uniforms: Uniforms;

fn surface_area(aabbMin: vec3<f32>, aabbMax: vec3<f32>) -> f32 {
    let d = max(aabbMax - aabbMin, vec3<f32>(0.0));
    return 2.0 * (d.x * d.y + d.x * d.z + d.y * d.z);
}

fn union_min(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> { return min(a, b); }
fn union_max(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> { return max(a, b); }

const TREELET_SIZE: u32 = 7u;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let leaf_idx = global_id.x;
    let num_leaves = uniforms.num_leaves;
    if (leaf_idx >= num_leaves) { return; }

    var current_node = (num_leaves - 1u) + leaf_idx;

    while (current_node != 0u) {
        let parent_idx = treeNodes[current_node].parent;

        let old_val = atomicAdd(&treeNodes[parent_idx].visited, 1u);
        if (old_val == 0u) {
            return; 
        } 
        current_node = parent_idx;

        //  Karras Section 4.1: treelet Formation
        var treelet_leaves: array<u32, 7>;
        var leaf_count = 1u;
        treelet_leaves[0] = current_node;

        var recycled_internals: array<u32, 6>;
        var recycled_count = 0u;

        for (var step = 0u; step < TREELET_SIZE - 1u; step++) {
            var best_leaf_idx = 0u;
            var max_area = -1.0;
            var split_index = 0u;

            for (var i = 0u; i < leaf_count; i++) {
                let idx = treelet_leaves[i];
                if (idx < num_leaves - 1u) { // internal node
                    let area = surface_area(treeNodes[idx].aabbMin.xyz, treeNodes[idx].aabbMax.xyz);
                    if (area > max_area) {
                        max_area = area;
                        best_leaf_idx = idx;
                        split_index = i;
                    }
                }
            }

            if (max_area < 0.0) { break; } // No more internal nodes

            treelet_leaves[split_index] = treeNodes[best_leaf_idx].leftChild;
            treelet_leaves[leaf_count] = treeNodes[best_leaf_idx].rightChild;
            leaf_count++;

            if (best_leaf_idx != current_node) {
                recycled_internals[recycled_count] = best_leaf_idx;
                recycled_count++;
            }
        }

        // Karras Algorithm 2: dp
        var costs: array<f32, 128>;
        var optimal_splits: array<u32, 128>;
        var mask_aabb_min: array<vec3<f32>, 128>;
        var mask_aabb_max: array<vec3<f32>, 128>;

        let max_mask = (1u << leaf_count) - 1u;

        for (var s = 1u; s <= max_mask; s++) {
            var aabb_min = vec3<f32>(999999.0);
            var aabb_max = vec3<f32>(-999999.0);
            for (var i = 0u; i < leaf_count; i++) {
                if ((s & (1u << i)) != 0u) {
                    let idx = treelet_leaves[i];
                    aabb_min = union_min(aabb_min, treeNodes[idx].aabbMin.xyz);
                    aabb_max = union_max(aabb_max, treeNodes[idx].aabbMax.xyz);
                }
            }
            mask_aabb_min[s] = aabb_min;
            mask_aabb_max[s] = aabb_max;
        }

        for (var i = 0u; i < leaf_count; i++) {
            let s = 1u << i;
            costs[s] = surface_area(mask_aabb_min[s], mask_aabb_max[s]);
        }

        for (var k = 2u; k <= leaf_count; k++) {
            for (var s = 1u; s <= max_mask; s++) {
                if (countOneBits(s) == k) {
                    var c_s = 999999999.0;
                    var p_s = 0u;

                    let delta = (s - 1u) & s;
                    var p = (~delta + 1u) & s; 
                    loop {
                        let c = costs[p] + costs[s ^ p];
                        if (c < c_s) {
                            c_s = c;
                            p_s = p;
                        }
                        p = (p - delta) & s;
                        if (p == 0u) { break; }
                    }

                    let a_s = surface_area(mask_aabb_min[s], mask_aabb_max[s]);
                    costs[s] = a_s + c_s;
                    optimal_splits[s] = p_s;
                }
            }
        }

        // Tree reconstruction
        var mask_stack: array<u32, 7>;
        var parent_stack: array<u32, 7>;
        var is_left_stack: array<bool, 7>;
        var stack_ptr = 0u;

        let initial_split = optimal_splits[max_mask];
        let initial_opposite = max_mask ^ initial_split;

        treeNodes[current_node].aabbMin = vec4<f32>(mask_aabb_min[max_mask], 0.0);
        treeNodes[current_node].aabbMax = vec4<f32>(mask_aabb_max[max_mask], 0.0);
        
        mask_stack[stack_ptr] = initial_opposite;
        parent_stack[stack_ptr] = current_node;
        is_left_stack[stack_ptr] = false;
        stack_ptr++;

        mask_stack[stack_ptr] = initial_split;
        parent_stack[stack_ptr] = current_node;
        is_left_stack[stack_ptr] = true;
        stack_ptr++;
        
        var used_internal = 0u;

        while (stack_ptr > 0u) {
            stack_ptr--;
            let s = mask_stack[stack_ptr];
            let parent_idx = parent_stack[stack_ptr];
            let is_left = is_left_stack[stack_ptr];

            if (countOneBits(s) == 1u) {
                var leaf_idx = 0u;
                for (var i = 0u; i < 7u; i++) {
                    if ((s & (1u << i)) != 0u) {
                        leaf_idx = treelet_leaves[i];
                        break;
                    }
                }
                if (is_left) { 
                    treeNodes[parent_idx].leftChild = leaf_idx; 
                } 
                else { 
                    treeNodes[parent_idx].rightChild = leaf_idx; 
                }
                treeNodes[leaf_idx].parent = parent_idx;
            } else {
                let new_node_idx = recycled_internals[used_internal];
                used_internal++;

                if (is_left) { 
                    treeNodes[parent_idx].leftChild = new_node_idx; 
                } 
                else { 
                    treeNodes[parent_idx].rightChild = new_node_idx; 
                }
                treeNodes[new_node_idx].parent = parent_idx;

                treeNodes[new_node_idx].aabbMin = vec4<f32>(mask_aabb_min[s], 0.0);
                treeNodes[new_node_idx].aabbMax = vec4<f32>(mask_aabb_max[s], 0.0);

                let split = optimal_splits[s];
                let opp_split = s ^ split;

                mask_stack[stack_ptr] = opp_split;
                parent_stack[stack_ptr] = new_node_idx;
                is_left_stack[stack_ptr] = false;
                stack_ptr++;

                mask_stack[stack_ptr] = split;
                parent_stack[stack_ptr] = new_node_idx;
                is_left_stack[stack_ptr] = true;
                stack_ptr++;
            }
        }
    }
}