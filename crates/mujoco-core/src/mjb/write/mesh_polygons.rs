//! Convex polygons and vertex adjacency for mesh contacts and site queries.

use super::Image;
use crate::mjcf::MeshPolygon;

#[derive(Default)]
pub(super) struct Offsets {
    faces: usize,
    indices: usize,
    map: usize,
    max_polygon_size: usize,
    max_vertex_degree: usize,
}

impl Offsets {
    pub(super) fn write(&mut self, image: &mut Image, vertices: usize, polygons: &[MeshPolygon]) {
        image.int("mesh_polyadr", self.faces as i32);
        image.int("mesh_polynum", polygons.len() as i32);
        let mut adjacency = vec![Vec::new(); vertices];
        for (face, polygon) in polygons.iter().enumerate() {
            self.max_polygon_size = self.max_polygon_size.max(polygon.vertices.len());
            image.int("mesh_polyvertadr", self.indices as i32);
            image.int("mesh_polyvertnum", polygon.vertices.len() as i32);
            image.doubles("mesh_polynormal", polygon.normal.as_slice());
            for &vertex in &polygon.vertices {
                image.int("mesh_polyvert", vertex as i32);
                adjacency[vertex].push(face as i32);
            }
            self.indices += polygon.vertices.len();
        }
        for faces in adjacency {
            self.max_vertex_degree = self.max_vertex_degree.max(faces.len());
            image.int("mesh_polymapadr", self.map as i32);
            image.int("mesh_polymapnum", faces.len() as i32);
            image.integers("mesh_polymap", &faces);
            self.map += faces.len();
        }
        self.faces += polygons.len();
    }

    pub(super) fn finish(self, image: &mut Image) {
        image.count("nmeshpoly", self.faces);
        image.count("nmeshpolyvert", self.indices);
        image.count("nmeshpolymap", self.map);
        image.count("npolygonmax", self.max_polygon_size);
        image.count("nmeshdegmax", self.max_vertex_degree);
    }
}
