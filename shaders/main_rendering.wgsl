const PI = 3.14159265358979323846;
const INV_PI = 1.0/3.14159265358979323846;
const EPSILON = 1e-6;

struct LightSource {
    position: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    angle: f32,
    spot: vec3<f32>,
    rayTracedShadows: u32,
};

struct Material {
    albedo: vec3<f32>,
    roughness: f32,
    metalness: f32,
    _pad2: vec2<f32> // Required for uniform buffer alignment
};

struct Camera {
    modelMat: mat4x4<f32>,
    viewMat: mat4x4<f32>,
    invViewMat: mat4x4<f32>,
    transInvViewMat: mat4x4<f32>,
    projMat: mat4x4<f32>,
    fov: f32,
    aspectRatio: f32,
    _pad: vec2<f32> // Required for uniform buffer alignment
};

struct Mesh {
    posOffset: u32, // in vertices, used for all attribute buffer for now
    triOffset: u32, // in triangles
    numOfTriangles: u32,  
    materialIndex: u32, // index over the material buffer
};

struct Scene {
    camera: Camera,
    numOfMeshes: f32,
    numOfLightSources: f32,
    showBVH: f32,
    numLeaves: f32,
    showHeatmap: f32,
    _pad: vec3<f32>,
};

struct AABB {
    min: vec3<f32>, pad0: f32,
    max: vec3<f32>, pad1: f32,
};

struct MortonCode {
    code: u32,
    triangleIndex: u32,
};

struct TreeNode {
    leftChild: u32,
    rightChild: u32,
    parent: u32,
    visited: u32,
    aabbMin: vec4<f32>, 
    aabbMax: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> scene : Scene; // The only uniform buffer, as the camera paramters change frequently

@group(0) @binding(1)
var<storage, read> positions : array<f32>; // Packed positions for all meshes

@group(0) @binding(2)
var<storage, read> normals : array<f32>; // Packed normals for all meshes

@group(0) @binding(3)
var<storage, read> triangles : array<u32>; // Packed triangles for all meshes

@group(0) @binding(4)
var<storage, read> meshes : array<Mesh>; // The scene's meshes

@group(0) @binding(5)
var<storage, read> materials : array<Material>; // matei

@group(0) @binding(6)
var<storage, read> lightSources : array<LightSource>;

@group(0) @binding(7) 
var<storage, read> treeNodes : array<TreeNode>;

@group(0) @binding(8) 
var<storage, read> keys : array<MortonCode>;

struct RasterVertexInput {
    @builtin(vertex_index) vertexIndex: u32,
    @builtin(instance_index) meshIndex: u32
};

struct RasterVertexOutput {
    @builtin(position) builtInPos : vec4f,
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) @interpolate(flat) materialIndex: u32,
};

fn getVertPos(vertIndex: u32) -> vec3f {
    return vec3f (positions[3*vertIndex], positions[3*vertIndex+1], positions[3*vertIndex+2]);
}

fn getVertNormal(vertIndex: u32) -> vec3f {
    return vec3f (normals[3*vertIndex], normals[3*vertIndex+1], normals[3*vertIndex+2]);
}

fn getTriangle(triIndex: u32) -> vec3u {
    return vec3u (triangles[3*triIndex], triangles[3*triIndex+1], triangles[3*triIndex+2]);
}

fn sqr(x: f32) -> f32 { 
    return x*x; 
}

fn attenuation(dist: f32, coneDecay: f32) -> f32 {
    return coneDecay * (1.0 / sqr(dist));
}

fn TrowbridgeReitzNDF(wh : vec3f, n : vec3f, roughness: f32) -> f32 {
    let alpha2 = sqr(roughness);
    return alpha2 / (PI * sqr(1.0 + (alpha2 - 1.0) * sqr(dot (n, wh))));
}

fn SchlickFresnel(wi: vec3f, wh: vec3f, F0: vec3f) -> vec3f {
    return F0 + (1.0 - F0) * pow(1.0 - max(0.0, dot(wi, wh)), 5.0);
}

fn SmithG1(w: vec3f, n : vec3f, roughness: f32) -> f32 {
    let NdotW = dot(n,w);
    let alpha2 = sqr (roughness);
    return (2.0 * NdotW) / (NdotW + sqrt(alpha2 + (1-alpha2)*sqr(NdotW)));
}

fn SmithGGX(wi : vec3f, wo : vec3f, n: vec3f, roughness : f32) -> f32 {
    return SmithG1(wi, n, roughness) * SmithG1(wo, n, roughness);
}

fn BRDF(
    wi: vec3f, 
    wo: vec3f, 
    n: vec3f, 
    albedo: vec3f, 
    roughness: f32, 
    metalness: f32
    ) -> vec3f {
    let diffuseColor = albedo * (1.0 - metalness);
    let specularColor = mix(vec3f(0.08), albedo, metalness);
    let alpha = roughness * roughness; // To approach a linear behavior
    let NdotL = max(0.0, dot(n, wi));
    let NdotV = max(0.0, dot(n, wo));

    if (NdotL <= 0.0) { // Not in the reflection hemisphere
        return vec3f (0.0); 
    }

    let wh = normalize(wi + wo);
    let NdotH = max(0.0, dot(n, wh));
    let VdotH = max(0.0, dot(wo, wh));

    // Normal distribution function, sometimes coined "GGX"
    let D = TrowbridgeReitzNDF(wh, n, alpha);

    // Schlick approximation to the Fresnel term
    let F = SchlickFresnel(wi, wh, specularColor);

    // Masking-Shadowing term
    let G = SmithGGX(wi, wo, n, alpha);

    // "A" reasonable combination of diffuse and specular responses
    let fd = diffuseColor * (vec3f(1.0) - specularColor) / PI;
    let fs = F * D * G / (4.0);

    return (fd + fs);
}

    // Operate in view space i.e., in the local frame of the camera
fn lightShade(position: vec3f, normal: vec3f, materialIndex: u32, lightSourceIndex: u32, wo: vec3f) -> vec3f {
    let light = lightSources[lightSourceIndex];
    let cam = scene.camera;
    let viewLightPos = cam.viewMat * vec4(light.position, 1.0);
    let viewLightTarget = cam.viewMat * vec4(light.spot, 1.0);
    let viewLightDir = normalize(viewLightTarget.xyz - viewLightPos.xyz);
    var wi = viewLightPos.xyz - position;
    let di = length(wi);
    wi = normalize(wi);
    var spotConeDecay = dot(-wi, viewLightDir) - light.angle;
    if (spotConeDecay <= 0.0) {
        return vec3f(0.0); // Out of spot light cone
    }
    let att = attenuation(di, spotConeDecay);
    let ir = light.color * light.intensity * att;
    let m = materials[materialIndex];
    let fr = BRDF(wi, wo, normal, m.albedo, m.roughness, m.metalness);
    let colorResponse = ir * fr * max (0.0, dot (wi, normal));
    return colorResponse;
    }

    fn computeRadiance(position: vec3f, normal: vec3f, materialIndex: u32, wo: vec3f) -> vec3f {
    var colorResponse = vec3f (0.0);
    let numOfLights = u32(scene.numOfLightSources);
    for (var lightSourceIndex = 0u; lightSourceIndex < numOfLights; lightSourceIndex++) {
        colorResponse += lightShade(position, normal, materialIndex, lightSourceIndex, wo);
    }
    return colorResponse;
}


//-----------------------------------------------------------------------
// Rasterization shaders 
//-----------------------------------------------------------------------

@vertex
fn rasterVertexMain(input: RasterVertexInput) -> RasterVertexOutput {
    let cam = scene.camera;
    var mesh = meshes[input.meshIndex];
    let vID = input.vertexIndex;

    // Recovering triangle and vertex from the draw index
    let triIndex = vID / 3u;
    let triVertIndex = vID % 3u;
    let triangle = getTriangle(mesh.triOffset + triIndex);
    let vertIndex = mesh.posOffset + triangle[triVertIndex];
    
    var output: RasterVertexOutput;
    let p = cam.viewMat * cam.modelMat * vec4f(getVertPos(vertIndex), 1.0); 
    output.builtInPos = cam.projMat * p; // Fires rasterization
    output.position = p.xyz;
    let n = cam.transInvViewMat * vec4f(getVertNormal(vertIndex), 1.0);
    output.normal = normalize(n.xyz);
    output.materialIndex = mesh.materialIndex; 
    return output; 
}

@fragment
fn rasterFragmentMain(input: RasterVertexOutput) -> @location(0) vec4f {
    let position = input.position;
    let normal = normalize(input.normal);
    let wo = normalize(-position);
    let colorResponse = computeRadiance(position, normal, input.materialIndex, wo);
    return vec4f(colorResponse, 1.0);
}

//-----------------------------------------------------------------------
// Ray tracing pipeline shaders
//-----------------------------------------------------------------------

struct RayVertexInput {
    @builtin(vertex_index) vertexIndex: u32
};

struct RayVertexOutput {
    @builtin(position) pos : vec4f,
}; 

struct RayFragmentInput {
    @builtin(position) fragPos : vec4f,
};

struct Ray {
    origin: vec3f,
    direction: vec3f,
};

struct Hit{
    meshIndex: u32,
    triIndex: u32,
    u: f32, // barycentric coordinates of the intersection
    v: f32,
    t: f32, // distance to ray's origin of the intersection
};

struct HitInfo {
    hit: bool,
    tNear: f32,
    tFar: f32,
};

fn intersectAABB(rayOrigin: vec3<f32>, rayDir: vec3<f32>, boxMin: vec3<f32>, boxMax: vec3<f32>) -> HitInfo {
    let tMin = (boxMin - rayOrigin) / rayDir;
    let tMax = (boxMax - rayOrigin) / rayDir;
    
    let t1 = min(tMin, tMax);
    let t2 = max(tMin, tMax);
    
    let tNear = max(max(t1.x, t1.y), t1.z);
    let tFar = min(min(t2.x, t2.y), t2.z);
    
    var result: HitInfo;
    result.hit = tNear <= tFar && tFar > 0.0;
    result.tNear = tNear; // Distance to entry point
    result.tFar = tFar;
    return result;
}

fn isEdge(p: vec3<f32>, min: vec3<f32>, max: vec3<f32>, thickness: f32) -> bool {
    let dMin = abs(p - min);
    let dMax = abs(p - max);
    let dist = min(dMin, dMax); // Smallest distance to any wall

    // Check if close to at least 2 axes
    let onX = (dist.y < thickness && dist.z < thickness);
    let onY = (dist.x < thickness && dist.z < thickness);
    let onZ = (dist.x < thickness && dist.y < thickness);

    return onX || onY || onZ;
}

fn interpolate(x0: vec3f, x1: vec3f, x2: vec3f, uvw: vec3f) -> vec3f {
    return uvw.z * x0 + uvw.x * x1 + uvw.y * x2;
}

fn rayAt(uv: vec2f, camera : Camera) -> Ray {
    var ray : Ray;
    let viewRight = normalize(camera.invViewMat[0].xyz);
    let viewUp = normalize(camera.invViewMat[1].xyz);
    let viewDir = -normalize(camera.invViewMat[2].xyz);
    let eye = camera.invViewMat[3].xyz;
    let w = 2.0 * tan(0.5 * camera.fov); 
    ray.origin = eye;
    ray.direction = normalize(viewDir + ((uv.x - 0.5) * camera.aspectRatio * w) * viewRight + ((uv.y) - 0.5) * w * viewUp);  
    return ray;
}

fn intersectTriangle(
                    ray: Ray, 
                    p0: vec3f, 
                    p1: vec3f, 
                    p2: vec3f, 
                    backFaceCulling: bool,
                    tMin: f32,
                    tMax: f32,
                    hit: ptr<function, Hit>
                    ) -> bool {
    const EPSILON = 1e-6;
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let dxe2 = cross(ray.direction, e2);
    let det = dot(e1, dxe2);
    if ((backFaceCulling && det < EPSILON) || (!backFaceCulling && abs(det) < EPSILON)) {
        return false;
    }
    let invDet = 1.0 / det;
    let op0 = ray.origin - p0;
    (*hit).u = dot(op0, dxe2) * invDet;
    if ((*hit).u < 0.0 || (*hit).u > 1.f) {
        return false;
    }
    let op0xe1 = cross(op0, e1);
    (*hit).t = dot(e2, op0xe1) * invDet;
    if ((*hit).t < tMin || (*hit).t > tMax) {
        return false;
    }
    (*hit).v = dot(ray.direction, op0xe1) * invDet;
    if ((*hit).v >= 0.0 && (*hit).u + (*hit).v <= 1.0) {
        return true;
    }
    return false;
}

fn rayTrace(
            ray: Ray, 
            maxDistance: f32, // Ignore intersections found further away
            anyHit: bool, // Return as soon as an intersection is found if true
            hit: ptr<function, Hit>, // Filled only if an intersection is found and anyHit is false
            traversal_steps: ptr<function, u32>
            ) -> bool {
    var intersectionFound = false;
    var closest_t = maxDistance;
    let numOfMeshes = u32(scene.numOfMeshes);
    for (var meshIndex = 0u; meshIndex < numOfMeshes - 1u; meshIndex++) { // go trough all meshes but not the last one (main one)
        let mesh = meshes[meshIndex];
        for (var triIndex = 0u; triIndex < mesh.numOfTriangles; triIndex++) {
            let triangle = getTriangle(mesh.triOffset + triIndex);
            var triHit: Hit;
            triHit.meshIndex = meshIndex;
            triHit.triIndex = triIndex;
            let p0 = getVertPos(mesh.posOffset + triangle.x);
            let p1 = getVertPos(mesh.posOffset + triangle.y);
            let p2 = getVertPos(mesh.posOffset + triangle.z);
            if (intersectTriangle(ray, p0, p1, p2, true, 0.0, closest_t, &triHit) == true) {
                if (!intersectionFound || (intersectionFound && triHit.t < closest_t)) {
                    if (anyHit == true) {
                        return true;
                    }
                    *hit = triHit;
                    closest_t = hit.t;
                    intersectionFound = true;
                }
            }
        }
    }

    let mainMeshIndex = numOfMeshes - 1u;
    let mainMesh = meshes[mainMeshIndex];

    var stack: array<u32, 64>;
    var stack_ptr = 0u;
    stack[0] = 0u;

    while(stack_ptr != 0xffffffffu) { 
        *traversal_steps = *traversal_steps + 1u;
        let node_idx = stack[stack_ptr];
        stack_ptr--;

        let node = treeNodes[node_idx];
        let hitInfo = intersectAABB(ray.origin, ray.direction, node.aabbMin.xyz, node.aabbMax.xyz);
        
        // If the ray hits the box and the box is closer than the best triangle hit
        if (hitInfo.hit && hitInfo.tNear <= closest_t) {
            //*traversal_steps = *traversal_steps + 1u; 
            
            // Check if it is a leaf node (leaves are stored in the second half of the array)
            if (node_idx >= u32(scene.numLeaves) - 1u) {
                let morton_idx = node_idx - (u32(scene.numLeaves) - 1u);
                let tri_idx = keys[morton_idx].triangleIndex;
                
                let triangle = getTriangle(mainMesh.triOffset + tri_idx);
                var triHit: Hit;
                triHit.meshIndex = mainMeshIndex;
                triHit.triIndex = tri_idx;
                let p0 = getVertPos(mainMesh.posOffset + triangle.x);
                let p1 = getVertPos(mainMesh.posOffset + triangle.y);
                let p2 = getVertPos(mainMesh.posOffset + triangle.z);
                
                // only accept if it's closer than closest_t
                if (intersectTriangle(ray, p0, p1, p2, true, 0.0, closest_t, &triHit)) {
                    *hit = triHit;
                    closest_t = triHit.t;
                    intersectionFound = true;
                    if (anyHit) { return true; }
                }
            } else {
                stack_ptr++;
                stack[stack_ptr] = node.leftChild;
                stack_ptr++;
                stack[stack_ptr] = node.rightChild;
            }
        }
    }

    return intersectionFound;
}

fn shadeRT(hit: Hit) -> vec4f {
    let cam = scene.camera;
    let mesh = meshes[hit.meshIndex];
    let tri = getTriangle(mesh.triOffset + hit.triIndex);
    let uvw = vec3f(hit.u, hit.v, 1.0 - hit.u - hit.v);
    let position = interpolate(getVertPos(mesh.posOffset + tri.x), getVertPos(mesh.posOffset + tri.y), getVertPos(mesh.posOffset + tri.z), uvw);
    var normal = normalize(interpolate(getVertNormal(mesh.posOffset + tri.x), getVertNormal(mesh.posOffset + tri.y), getVertNormal(mesh.posOffset + tri.z), uvw));
    normal = (cam.transInvViewMat * vec4(normal, 1.0)).xyz;
    var colorResponse = vec3f(0.0);
    let viewPosition = (cam.viewMat * cam.modelMat * vec4f(position, 1.0)).xyz;
    let wo = normalize(-viewPosition);
    let numOfLights = u32(scene.numOfLightSources);
    var shadow_steps: u32 = 0u; // not used

    for (var lightSourceIndex = 0u; lightSourceIndex < numOfLights; lightSourceIndex++) {
        let l = lightSources[lightSourceIndex];
        if (bool(l.rayTracedShadows) == true) {
            var shadowRay : Ray;
            const shadowBias = 0.0001;
            let pos2light = l.position - position;
            let lightDist = length(pos2light);
            shadowRay.direction = normalize(pos2light);
            shadowRay.origin = position + shadowBias * normal;
            var shadowHit : Hit;
            let inShadow = rayTrace(shadowRay, lightDist + EPSILON, true, &shadowHit, &shadow_steps);
            if (inShadow == false || (inShadow == true && shadowHit.t > lightDist)) {
                colorResponse += lightShade(viewPosition, normal, mesh.materialIndex, lightSourceIndex, wo); 
            }
        } else {
            colorResponse += lightShade(viewPosition, normal, mesh.materialIndex, lightSourceIndex, wo);
        }
    }
    return vec4f (colorResponse, 1.0);
}

@vertex
fn rayVertexMain(input: RayVertexInput) -> RayVertexOutput {
    var output: RayVertexOutput;
    const screenPos = array<vec2<f32>, 6>(
        vec2f(-1.0, -1.0),
        vec2f( 1.0, -1.0),
        vec2f(-1.0,  1.0),
        vec2f(-1.0,  1.0),
        vec2f( 1.0, -1.0),
        vec2f( 1.0,  1.0),
    );
    output.pos = vec4f(screenPos[input.vertexIndex], 0.0, 1.0);
    return output;
}

@fragment
fn rayFragmentMain(input: RayFragmentInput) -> @location(0) vec4f {
    const MAX_DISTANCE = 1e8;
    let coord = vec2f(input.fragPos.x/1024, 1.0-input.fragPos.y/768);
    let ray = rayAt(coord, scene.camera);
    var colorResponse = vec4f(0.0, 0.0, 0.0, 1.0);
    var hit: Hit;
    var traversal_steps: u32 = 0u;
    let is_hit = rayTrace(ray, MAX_DISTANCE, false, &hit, &traversal_steps);

    if (scene.showHeatmap > 0.0) {

        let mainMeshIndex = u32(scene.numOfMeshes) - 1u;

        if (is_hit && hit.meshIndex == mainMeshIndex) {
            let heat = min(f32(traversal_steps) / 160, 1.0);
            return vec4f(heat, 0.0, 0.0, 1.0);
        } else {
            return vec4f(0.0, 0.0, 0.0, 1.0);
        }
    }

    if (is_hit == true) {
        colorResponse = shadeRT(hit);
    }

    if (scene.showBVH == 0.0) {
        return colorResponse;
    }

    // wireframe stuff
    let tScene = hit.t;
    let aabbMin = treeNodes[0].aabbMin.xyz; 
    let aabbMax = treeNodes[0].aabbMax.xyz;

    let hitInfo = intersectAABB(ray.origin, ray.direction, aabbMin, aabbMax);
    
    if (hitInfo.hit) {
        
        let thickness = 0.01;
        
        if (!is_hit || hitInfo.tNear < tScene) {
            let hitPoint = ray.origin + ray.direction * hitInfo.tNear;
            if (isEdge(hitPoint, aabbMin, aabbMax, thickness)) {
                return vec4<f32>(0.0, 1.0, 0.0, 1.0);
            }
        }

        if (!is_hit || hitInfo.tFar < tScene) {
            let hitPoint = ray.origin + ray.direction * hitInfo.tFar;
            if (isEdge(hitPoint, aabbMin, aabbMax, thickness)) {
                return vec4<f32>(0.0, 1.0, 0.0, 1.0); 
            }
        }
    }

    return colorResponse;
}