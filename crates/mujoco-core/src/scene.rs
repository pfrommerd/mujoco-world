use nalgebra::{Isometry3, Vector3};
use std::collections::BTreeMap;
use std::rc::Rc;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureKind {
    TwoDimensional,
    Cube,
    Skybox,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureColorSpace {
    Auto,
    Linear,
    Srgb,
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
}

impl Texture {
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureRole {
    User, Rgb, Occlusion, Roughness, Metallic, Normal, Opacity, Emissive, Rgba, Orm,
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
}

#[derive(Clone, Debug)]
pub struct Light {
    pub body: usize,
    pub position: Vec3,
    pub direction: Vec3,
    pub directional: bool,
    pub ambient: [f32; 3],
    pub diffuse: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct TendonInfo {
    pub name: String,
    pub width: f64,
    pub rgba: [f32; 4],
    pub group: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TendonPoint {
    Site(Vec3),
    Pulley,
    Wrap { position: Vec3, geom: usize },
}

#[derive(Default)]
pub(crate) struct Scene {
    pub name: String,
    pub timestep: f64,
    pub geoms: Vec<Geom>,
    pub meshes: Vec<Mesh>,
    pub mesh_attributes: Vec<MeshAttributes>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub heightfields: Vec<HeightField>,
    pub sites: Vec<Site>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
    pub bodies: Vec<(String, bool)>,
    pub joints: Vec<(String, JointKind, usize, usize)>,
    pub actuator_names: Vec<String>,
    pub controller_names: Vec<String>,
    pub keyframe_names: Vec<String>,
    pub sensors: Vec<SensorInfo>,
    pub tendons: Vec<TendonInfo>,
    pub custom_text: BTreeMap<String, String>,
}
