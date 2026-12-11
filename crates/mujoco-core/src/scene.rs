use nalgebra::{Isometry3, Vector3};
use std::rc::Rc;

mod capsule;
pub(crate) mod image;
mod texture;
pub use capsule::{CapsuleVertex, capsule_vertices};
pub use texture::TextureRgba8;

pub type Pose = Isometry3<f64>;
type Vec3 = Vector3<f64>;

#[derive(Clone, Copy, Debug)]
pub struct Drag {
    pub body: usize,
    pub local_point: Vec3,
    pub target: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointKind {
    Slide,
    Hinge,
    Ball,
    Free,
}

impl JointKind {
    pub(crate) fn widths(self) -> (usize, usize) {
        match self {
            Self::Slide | Self::Hinge => (1, 1),
            Self::Ball => (4, 3),
            Self::Free => (7, 6),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    Plane,
    HeightField(usize),
    Sphere,
    Capsule,
    Ellipsoid,
    Box,
    Mesh(usize),
    Cylinder,
}

impl Shape {
    #[cfg(feature = "rust-engine")]
    pub(crate) const fn mujoco_type(self) -> i32 {
        match self {
            Self::Plane => 0,
            Self::HeightField(_) => 1,
            Self::Sphere => 2,
            Self::Capsule => 3,
            Self::Ellipsoid => 4,
            Self::Cylinder => 5,
            Self::Box => 6,
            Self::Mesh(_) => 7,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Geom {
    pub name: String,
    pub body: usize,
    pub pose: Pose,
    pub shape: Shape,
    pub size: Vec3,
    pub rgba: [f32; 4],
    pub group: u32,
    pub material: Option<usize>,
    /// Whether the geom casts shadows when illuminated by a shadow-casting light.
    pub cast_shadow: bool,
}

#[derive(Clone, Debug)]
pub struct Mesh {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<[u32; 3]>,
}

/// Normals and texture coordinates indexed independently at each mesh face corner.
#[derive(Clone, Debug, Default)]
pub struct MeshAttributes {
    pub normals: Vec<[f32; 3]>,
    pub texcoords: Vec<[f32; 2]>,
    /// A negative index indicates a corner without a normal.
    pub face_normals: Vec<[i32; 3]>,
    /// A negative index indicates a corner without a texture coordinate.
    pub face_texcoords: Vec<[i32; 3]>,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureKind {
    TwoDimensional,
    Cube,
    Skybox,
}

impl TextureKind {
    pub(crate) fn from_code(code: i32) -> Option<Self> {
        [Self::TwoDimensional, Self::Cube, Self::Skybox]
            .get(code as usize)
            .copied()
    }
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureColorSpace {
    Auto,
    Linear,
    Srgb,
}

impl TextureColorSpace {
    pub(crate) fn from_code(code: i32) -> Option<Self> {
        [Self::Auto, Self::Linear, Self::Srgb]
            .get(code as usize)
            .copied()
    }
}

#[derive(Clone, Debug)]
pub struct Texture {
    pub name: String,
    pub kind: TextureKind,
    pub color_space: TextureColorSpace,
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub(crate) pixels: Rc<[u8]>,
    pub(crate) ktx: bool,
}

impl Texture {
    /// Texture data in MuJoCo's layout. KTX textures store the original file bytes.
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// The embedded KTX payload. MuJoCo stores its byte count as the texture width
    /// and sets height and channels to one.
    pub fn ktx_bytes(&self) -> Option<&[u8]> {
        (self.ktx && !self.pixels.is_empty()).then_some(&self.pixels)
    }
}

pub(crate) const KTX_CONTENT_TYPE: &str = "image/ktx";

pub(crate) fn asset_content_type<'a>(content_type: &'a str, path: &str) -> &'a str {
    if !content_type.is_empty() {
        let Some(slash) = content_type
            .find('/')
            .filter(|&i| i + 1 < content_type.len())
        else {
            return "";
        };
        return match content_type.find(';') {
            None => content_type,
            Some(end) if end > slash && content_type.find('=').is_some_and(|eq| eq > end) => {
                &content_type[..end]
            }
            Some(_) => "",
        };
    }
    let Some((_, extension)) = path.rsplit_once('.') else {
        return "";
    };
    [
        ("stl", "model/stl"),
        ("obj", "model/obj"),
        ("ply", "model/ply"),
        ("msh", "model/vnd.mujoco.msh"),
        ("png", "image/png"),
        ("ktx", KTX_CONTENT_TYPE),
    ]
    .into_iter()
    .find_map(|(suffix, mime)| suffix.eq_ignore_ascii_case(extension).then_some(mime))
    .unwrap_or("")
}

pub(crate) fn is_ktx_file(content_type: &str, path: &str) -> bool {
    asset_content_type(content_type, path) == KTX_CONTENT_TYPE
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureRole {
    User,
    Rgb,
    Occlusion,
    Roughness,
    Metallic,
    Normal,
    Opacity,
    Emissive,
    Rgba,
    Orm,
}

#[derive(Clone, Debug)]
pub struct Material {
    pub name: String,
    pub textures: [Option<usize>; 10],
    pub repeat: [f32; 2],
    pub uniform: bool,
    pub rgba: [f32; 4],
    pub emission: f32,
    pub specular: f32,
    pub shininess: f32,
    pub reflectance: f32,
    pub metallic: f32,
    pub roughness: f32,
}

impl Material {
    pub fn texture(&self, role: TextureRole) -> Option<usize> {
        self.textures[role as usize]
    }
}

pub(crate) fn appearance(rgba: [f32; 4], material: Option<&Material>) -> [f32; 4] {
    match material {
        Some(material) if rgba == [0.5, 0.5, 0.5, 1.] => material.rgba,
        _ => rgba,
    }
}

/// Elevations in ascending local Y and X, with X varying fastest.
#[derive(Clone, Debug)]
pub struct HeightField {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    /// X and Y half extents, elevation scale, and depth below zero.
    pub size: [f64; 4],
    pub(crate) elevations: Rc<[f32]>,
}

impl HeightField {
    pub fn elevations(&self) -> &[f32] {
        &self.elevations
    }

    pub fn vertex(&self, row: usize, col: usize) -> Vec3 {
        let [x, y, elevation, _] = self.size;
        Vec3::new(
            2. * x * col as f64 / (self.cols - 1) as f64 - x,
            2. * y * row as f64 / (self.rows - 1) as f64 - y,
            f64::from(self.elevations[row * self.cols + col]) * elevation,
        )
    }

    /// The two upward-facing facets of one cell.
    pub fn cell_triangles(&self, row: usize, col: usize) -> [[Vec3; 3]; 2] {
        let lower_left = self.vertex(row, col);
        let upper_left = self.vertex(row + 1, col);
        let lower_right = self.vertex(row, col + 1);
        let upper_right = self.vertex(row + 1, col + 1);
        [
            [lower_left, upper_right, upper_left],
            [lower_left, lower_right, upper_right],
        ]
    }

    /// Triangles of the surface, sides, and base in local coordinates.
    pub fn triangles(&self) -> impl Iterator<Item = [Vec3; 3]> + '_ {
        let top = (0..self.rows - 1).flat_map(move |row| {
            (0..self.cols - 1).flat_map(move |col| self.cell_triangles(row, col))
        });
        let [x, y, _, base] = self.size;
        let lower = move |point: Vec3| Vec3::new(point.x, point.y, -base);
        let a = Vec3::new(-x, -y, -base);
        let b = Vec3::new(x, -y, -base);
        let c = Vec3::new(x, y, -base);
        let d = Vec3::new(-x, y, -base);
        let edges = (0..self.cols - 1)
            .flat_map(move |col| {
                [
                    [self.vertex(0, col), self.vertex(0, col + 1)],
                    [
                        self.vertex(self.rows - 1, col + 1),
                        self.vertex(self.rows - 1, col),
                    ],
                ]
            })
            .chain((0..self.rows - 1).flat_map(move |row| {
                [
                    [self.vertex(row + 1, 0), self.vertex(row, 0)],
                    [
                        self.vertex(row, self.cols - 1),
                        self.vertex(row + 1, self.cols - 1),
                    ],
                ]
            }));
        let sides = edges.flat_map(move |[start, end]| {
            [[start, lower(start), lower(end)], [start, lower(end), end]]
        });
        top.chain(sides).chain([[a, c, b], [a, d, c]])
    }
}

#[derive(Clone, Debug)]
pub struct Site {
    pub name: String,
    pub body: usize,
    pub pose: Pose,
    pub size: Vec3,
    pub shape: Shape,
    pub rgba: [f32; 4],
    pub group: u32,
    pub material: Option<usize>,
}

/// Layout of a named or unnamed sensor in the simulation's sensor data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SensorInfo {
    pub name: String,
    pub address: usize,
    pub dimension: usize,
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub name: String,
    pub body: usize,
    pub pose: Pose,
    pub fovy: f64,
    pub orthographic: bool,
    pub ipd: f64,
    pub resolution: [i32; 2],
    /// MuJoCo camera output flags for RGB, depth, distance, normals and segmentation.
    pub output: i32,
    pub intrinsics: CameraIntrinsics,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraIntrinsics {
    /// Physical image sensor width and height.
    pub sensor_size: [f32; 2],
    /// Horizontal and vertical focal lengths in the same units as the sensor size.
    pub focal_length: [f32; 2],
    /// Horizontal and vertical offsets from the center of the sensor.
    pub principal_point: [f32; 2],
}

impl Camera {
    /// Camera-space projection with an OpenGL depth range of -1 to 1.
    pub fn projection(&self, aspect: f64, near: f64, far: f64) -> nalgebra::Matrix4<f64> {
        let near = near as f32;
        let far = far as f32;
        let [left, right, bottom, top] = if self.orthographic {
            let height = (self.fovy / 2.) as f32;
            let width = height * aspect as f32;
            [-width, width, -height, height]
        } else if self.intrinsics.sensor_size[1] != 0. {
            let [width, height] = self.intrinsics.sensor_size.map(|size| size / 2.);
            let [fx, fy] = self.intrinsics.focal_length;
            let [cx, cy] = self.intrinsics.principal_point;
            [
                -near / fx * (width - cx),
                near / fx * (width + cx),
                -near / fy * (height + cy),
                near / fy * (height - cy),
            ]
        } else {
            let height = (f64::from(near) * (self.fovy.to_radians() / 2.).tan()) as f32;
            let width = height * aspect as f32;
            [-width, width, -height, height]
        }
        .map(f64::from);
        let (near, far) = (f64::from(near), f64::from(far));
        if left == right || bottom == top || near == far {
            return nalgebra::Matrix4::identity();
        }
        if self.orthographic {
            return nalgebra::Orthographic3::new(left, right, bottom, top, near, far)
                .to_homogeneous();
        }

        let mut projection = nalgebra::Matrix4::zeros();
        projection[(0, 0)] = 2. * near / (right - left);
        projection[(1, 1)] = 2. * near / (top - bottom);
        projection[(0, 2)] = (right + left) / (right - left);
        projection[(1, 2)] = (top + bottom) / (top - bottom);
        projection[(2, 2)] = -(far + near) / (far - near);
        projection[(2, 3)] = -2. * far * near / (far - near);
        projection[(3, 2)] = -1.;
        projection
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum LightKind {
    Spot = 0,
    Directional = 1,
    Point = 2,
    Image = 3,
}

impl LightKind {
    pub(crate) fn from_code(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Spot),
            1 => Some(Self::Directional),
            2 => Some(Self::Point),
            3 => Some(Self::Image),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Light {
    pub name: String,
    pub body: usize,
    pub position: Vec3,
    pub direction: Vec3,
    pub kind: LightKind,
    /// Whether `kind` is `LightKind::Directional`.
    pub directional: bool,
    pub texture: Option<usize>,
    pub cast_shadow: bool,
    pub ambient: [f32; 3],
    pub diffuse: [f32; 3],
    pub specular: [f32; 3],
    /// Constant, linear, and quadratic distance coefficients.
    pub attenuation: [f32; 3],
    /// Spotlight half-angle in degrees.
    pub cutoff: f32,
    pub softness: f32,
    pub exponent: f32,
    pub intensity: f32,
    pub range: f32,
    pub bulb_radius: f32,
}

impl Light {
    /// Projects world coordinates into the classic shadow volume, with clip depth in `[0, 1]`.
    /// Use the world-space pose from `Data::light_pose`.
    pub fn shadow_transform(
        &self,
        position: Vec3,
        direction: Vec3,
        statistics: &crate::SceneStatistics,
        visual: &crate::VisualSettings,
    ) -> Option<nalgebra::Matrix4<f64>> {
        use nalgebra::{Isometry3, Matrix4, Orthographic3, Perspective3, Point3};

        if !self.cast_shadow || visual.quality.shadowsize <= 0 {
            return None;
        }
        let near = f64::from(visual.map.znear) * statistics.extent;
        let far = f64::from(visual.map.zfar) * statistics.extent;
        if !near.is_finite() || !far.is_finite() || near <= 0. || far <= near {
            return None;
        }
        let projection = match self.kind {
            LightKind::Directional => {
                let half_size = f64::from(visual.map.shadowclip) * statistics.extent;
                if !half_size.is_finite() || half_size <= 0. {
                    return None;
                }
                Orthographic3::new(-half_size, half_size, -half_size, half_size, near, far)
                    .to_homogeneous()
            }
            LightKind::Spot => {
                let fovy = 2. * f64::from(self.cutoff) * f64::from(visual.map.shadowscale);
                if !fovy.is_finite() || fovy <= 0. {
                    return None;
                }
                Perspective3::new(1., fovy.min(160.).to_radians(), near, far).to_homogeneous()
            }
            LightKind::Point | LightKind::Image => return None,
        };
        let direction = direction.try_normalize(1e-15)?;
        let mut up = direction.cross(&-Vec3::x());
        if up.norm_squared() <= 0.01 {
            up = direction.cross(&Vec3::y());
        }
        let mut view = Isometry3::look_at_rh(&Point3::origin(), &Point3::from(direction), &up);
        view.translation.vector = -(view.rotation * position);
        let mut depth = Matrix4::identity();
        depth[(2, 2)] = 0.5;
        depth[(2, 3)] = 0.5;
        Some(depth * projection * view.to_homogeneous())
    }
}

#[derive(Clone, Debug)]
pub struct TendonInfo {
    pub name: String,
    pub width: f64,
    pub rgba: [f32; 4],
    pub material: Option<usize>,
    pub group: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TendonPoint {
    Site(Vec3),
    Pulley,
    Wrap { position: Vec3, geom: usize },
}

/// Compiled flex connectivity. Edges and surface triangles index the flex's vertex range.
#[derive(Clone, Debug)]
pub struct Flex {
    pub name: String,
    pub dimension: u32,
    pub vertices: std::ops::Range<usize>,
    pub edges: Vec<[usize; 2]>,
    /// Triangles of a sheet or exterior faces of a volume.
    pub triangles: Vec<[usize; 3]>,
    /// Texture coordinates in triangle corner order. Empty for an untextured flex.
    pub triangle_texcoords: Vec<[[f32; 2]; 3]>,
    pub radius: f64,
    pub rgba: [f32; 4],
    pub group: u32,
    pub material: Option<usize>,
}

pub(crate) fn flex_triangle_texcoords(
    dimension: u32,
    triangles: &[[usize; 3]],
    coordinates: &[[f32; 2]],
    element_indices: &[i32],
) -> Vec<[[f32; 2]; 3]> {
    if coordinates.is_empty() {
        return Vec::new();
    }
    triangles
        .iter()
        .enumerate()
        .map(|(index, vertices)| {
            std::array::from_fn(|corner| {
                let vertex = vertices[corner];
                let texcoord = if dimension == 2 {
                    element_indices
                        .get(3 * index + corner)
                        .map_or(vertex, |&index| index as usize)
                } else {
                    vertex
                };
                coordinates.get(texcoord).copied().unwrap_or_default()
            })
        })
        .collect()
}

/// World-space box for one rectangular rod element.
#[derive(Clone, Copy, Debug)]
pub struct FlexBox {
    pub pose: Pose,
    pub half_size: Vec3,
}

#[derive(Default)]
pub(crate) struct Scene {
    pub name: String,
    pub timestep: f64,
    pub visual: crate::VisualSettings,
    pub statistics: crate::SceneStatistics,
    pub geoms: Vec<Geom>,
    pub meshes: Rc<Vec<Mesh>>,
    pub mesh_attributes: Vec<MeshAttributes>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub heightfields: Vec<HeightField>,
    pub flexes: Vec<Flex>,
    pub skins: Vec<crate::Skin>,
    pub sites: Vec<Site>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
    pub bodies: Vec<(String, bool)>,
    pub body_mocap_ids: Rc<[Option<usize>]>,
    pub joints: Vec<(String, JointKind, usize, usize)>,
    pub actuator_names: Vec<String>,
    pub equality_names: Vec<String>,
    pub actuator_outputs: Vec<std::ops::Range<usize>>,
    pub actuator_controls: Vec<(std::ops::Range<usize>, i32)>,
    pub controller_names: Vec<String>,
    pub keyframe_names: Vec<String>,
    pub sensors: Vec<SensorInfo>,
    pub tendons: Vec<TendonInfo>,
    pub custom: crate::custom::CustomData,
    pub user_data: crate::user_data::ObjectUserData,
}
