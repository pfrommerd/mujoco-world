use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::{
    Compiler, ContactMaterial, Element, Equality, EqualityKind, FlexContact, Integrator, Model,
    Softness, Vec3, valid_dimension, values,
};
use crate::{
    Flex,
    mjb::{
        EdgeFlex, FlexBvhNode, FlexEdge, FlexElasticity, FlexGrid, FlexTopology, RodBend,
        RodBendKind, RodChain,
    },
    scene::{appearance, flex_triangle_texcoords},
};

pub(super) mod component;
mod elasticity;

pub(super) fn scale_plastic(flex: &EdgeFlex, state: &mut [f64]) {
    let (Some(start), Some(topology)) = (flex.elasticity.plastic_address, &flex.source) else {
        return;
    };
    let stretch = flex.plastic_stretch_size();
    let (stretch_state, bend_state) =
        state[start..start + flex.plastic_size()].split_at_mut(stretch);
    for value in stretch_state {
        *value *= topology.length_scale.powi(2);
    }
    for value in bend_state {
        *value *= topology.bending_plastic_scale;
    }
}

impl Compiler<'_> {
    fn rod_twist_joints(&self, name: &str) -> BTreeMap<String, usize> {
        if name.is_empty() {
            return BTreeMap::new();
        }
        self.model
            .bodies
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(id, body)| {
                let joint = body.joints.start;
                if body.parent != 0 || body.joints.len() != 1 {
                    return None;
                }
                let suffix = self.model.joints[joint].name.strip_prefix(name)?;
                if !suffix.starts_with("_twist")
                    || self.model.geoms.iter().any(|geom| geom.body == id)
                    || self
                        .model
                        .bodies
                        .iter()
                        .skip(1)
                        .any(|child| child.parent == id)
                {
                    return None;
                }
                Some((suffix.to_owned(), joint))
            })
            .collect()
    }

    fn bind_rod_twist_joints(
        &self,
        hinges: &mut [RodBend],
        vertices: &[(usize, Vec3)],
        candidates: &BTreeMap<String, usize>,
        is_box: bool,
    ) -> Result<(), String> {
        let Some(first) = hinges.first() else {
            return Ok(());
        };
        if !hinges
            .iter()
            .all(|hinge| matches!(hinge.kind, RodBendKind::Single { .. }))
            || !hinges
                .windows(2)
                .all(|hinges| hinges[0].vertices[1..] == hinges[1].vertices[..2])
        {
            return Ok(());
        }
        let last = hinges.last().unwrap();
        if last.vertices[1..].contains(&first.vertices[0]) {
            return Ok(());
        }
        let root_clamped = vertices[first.vertices[0]].0 == vertices[first.vertices[1]].0;
        let tail_clamped =
            hinges.len() > 1 && vertices[last.vertices[1]].0 == vertices[last.vertices[2]].0;
        let edges = hinges.len() + 1;
        let mut joints = Vec::with_capacity(edges);
        for edge in 0..edges {
            let suffix = if edge + 1 == edges {
                "_twist".to_owned()
            } else {
                format!("_twist_{edge}")
            };
            let joint = candidates.get(&suffix).copied();
            if let Some(joint) = joint {
                if self.model.joints[joint].kind != crate::JointKind::Hinge {
                    return Err(format!("1D flex twist joint {suffix:?} must be a hinge"));
                }
                if (edge == 0 && root_clamped) || (edge + 1 == edges && tail_clamped) {
                    return Err(format!(
                        "1D flex twist joint {suffix:?} belongs to a clamped edge"
                    ));
                }
            }
            joints.push(joint);
        }
        if !is_box && joints.iter().all(Option::is_none) {
            return Ok(());
        }
        if joints[usize::from(root_clamped)..edges - usize::from(tail_clamped)]
            .iter()
            .any(Option::is_none)
        {
            return Err("1D flex requires twist joints on every unclamped edge".into());
        }
        if !root_clamped && joints[0].unwrap().checked_add(1) != joints[1] {
            return Err("The first rod twist joint must immediately precede the second".into());
        }
        for (hinge, joint) in hinges.iter_mut().zip(joints.into_iter().skip(1)) {
            if let RodBendKind::Single { next_joint, .. } = &mut hinge.kind {
                *next_joint = joint;
            }
        }
        Ok(())
    }

    pub(super) fn flexes(
        &mut self,
        section: &Element,
        equalities: Option<&Element>,
    ) -> Result<(), String> {
        section.check("")?;
        let strain_targets: BTreeSet<_> = equalities
            .into_iter()
            .flat_map(|section| &section.children)
            .filter(|node| node.tag == "flexstrain")
            .filter_map(|node| node.attr("flex"))
            .collect();
        let poses = self.model.reference_body_poses();
        let mut names = BTreeSet::new();
        let mut first_vertex = 0;
        for node in &section.children {
            if node.tag != "flex" {
                return Err(format!("Unsupported MJCF deformable <{}>", node.tag));
            }
            node.check("name dim body vertex element radius group material rgba flatskin node nodecoord dof cellcount texcoord elemtexcoord")?;
            let name = node.name();
            if !name.is_empty() && !names.insert(name.clone()) {
                return Err(format!("Duplicate flex {name:?}"));
            }
            let dimension = node.integer("dim", 2)?;
            if !matches!(dimension, 1..=3) {
                return Err("Flex dimension must be between 1 and 3".into());
            }
            let body_names = node
                .required("body")?
                .split_whitespace()
                .collect::<Vec<_>>();
            let offsets = node
                .attr("vertex")
                .map(values)
                .transpose()?
                .unwrap_or_default();
            let vertex_count = if offsets.is_empty() {
                body_names.len()
            } else {
                offsets.len() / 3
            };
            if !offsets.len().is_multiple_of(3)
                || vertex_count == 0
                || !(body_names.len() == 1 || body_names.len() == vertex_count)
            {
                return Err("Flex requires one body or a body for each vertex".into());
            }
            let body_ids = body_names
                .iter()
                .map(|name| {
                    self.model
                        .bodies
                        .iter()
                        .position(|body| body.name == *name)
                        .ok_or_else(|| format!("Unknown flex body {name:?}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let containers = body_names
                .iter()
                .map(|name| self.body_containers.get(*name).copied().unwrap_or(0))
                .collect::<Vec<_>>();
            let scale = self.containers.common_scale(containers.iter().copied());
            let vertices = (0..vertex_count)
                .map(|i| {
                    let attachment = if body_ids.len() == 1 { 0 } else { i };
                    let offset = if offsets.is_empty() {
                        Vec3::zeros()
                    } else {
                        Vec3::from_row_slice(&offsets[3 * i..3 * i + 3])
                    };
                    (
                        body_ids[attachment],
                        self.containers.scale(containers[attachment]).point(offset),
                    )
                })
                .collect::<Vec<_>>();
            let positions = vertices
                .iter()
                .map(|&(body, offset)| poses[body].transform_point(&offset.into()).coords)
                .collect::<Vec<_>>();
            let elements = node
                .required("element")?
                .split_whitespace()
                .map(|entry| {
                    entry
                        .parse::<usize>()
                        .ok()
                        .filter(|&id| id < vertex_count)
                        .ok_or_else(|| format!("Invalid flex vertex index {entry:?}"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (texcoords, texcoord_indices) = flex_texcoords(node, vertex_count, &elements)?;

            let mut contact = None;
            let mut stiffness = 0.;
            let mut damping = 0.;
            let mut elasticity = None;
            let mut seen = BTreeSet::new();
            for child in &node.children {
                if !seen.insert(child.tag.as_str()) {
                    return Err(format!("Duplicate flex <{}>", child.tag));
                }
                match child.tag.as_str() {
                    "contact" => contact = Some(child),
                    "edge" => {
                        child.leaf("stiffness damping")?;
                        stiffness = child.number("stiffness", 0.)? * scale.force(0);
                        damping = child.number("damping", 0.)? * scale.force(0);
                    }
                    "elasticity" => elasticity = Some(child),
                    tag => return Err(format!("Unsupported flex <{tag}>")),
                }
            }
            let contact = flex_contact(contact, scale.length)?;
            let radius = node.number("radius", 0.005)? * scale.length;
            if radius < 0.
                || (dimension < 3 && radius == 0.)
                || damping < 0.
                || stiffness < 0.
                || (dimension != 1 && stiffness != 0.)
            {
                return Err("Invalid flex radius, edge stiffness, or edge damping".into());
            }
            let material = self.material_id(node.attr("material"))?;
            let rgba = node.array("rgba", [0.5, 0.5, 0.5, 1.])?.map(|x| x as f32);
            let (edges, elements, layers, source) = topology(
                dimension as usize,
                elements,
                &positions,
                FlexTopology {
                    element_edges: Vec::new(),
                    shell: Vec::new(),
                    texcoords,
                    texcoord_indices,
                    rgba,
                    flat_skin: node.boolean("flatskin", false)?,
                    length_scale: scale.length,
                    bending_plastic_scale: scale.force(-1),
                },
            )?;
            let rigid = vertices.iter().all(|vertex| vertex.0 == vertices[0].0);
            let order = match node.attr("dof") {
                Some("trilinear") => 1,
                Some("quadratic") => 2,
                None | Some("full" | "radial" | "2d") => 0,
                Some(other) => return Err(format!("Invalid flex dof {other:?}")),
            };
            if node.attr("node").is_some() != (order != 0) {
                return Err(
                    "Interpolated flex requires both node bodies and trilinear or quadratic dof"
                        .into(),
                );
            }
            let grid = node
                .attr("node")
                .map(|bodies| {
                    self.flex_grid(
                        node,
                        bodies,
                        order,
                        &poses,
                        &positions,
                        elasticity,
                        scale,
                        strain_targets.contains(name.as_str()),
                    )
                })
                .transpose()?;
            let twist_joints = if dimension == 1 && elasticity.is_some() {
                self.rod_twist_joints(&name)
            } else {
                BTreeMap::new()
            };
            let has_twist = ["_twist", "_twist_0", "_twist_1"]
                .iter()
                .any(|suffix| twist_joints.contains_key(*suffix));
            let mut elasticity = elasticity
                .filter(|_| grid.is_none())
                .map(|node| {
                    elasticity::compile(
                        node,
                        dimension as usize,
                        scale,
                        &positions,
                        &edges,
                        &elements,
                        &source,
                        rigid,
                        radius,
                        has_twist,
                    )
                })
                .transpose()?
                .unwrap_or_default();
            let grid = grid.map(|(grid, material)| {
                elasticity = material;
                grid
            });
            let box_half_size = elasticity.rod.first().and_then(|hinge| match hinge.kind {
                RodBendKind::Single {
                    signed_half_size, ..
                } if signed_half_size != 0. => Some(signed_half_size.abs()),
                _ => None,
            });
            let radius = if let Some(minor) = box_half_size {
                if radius != 0.005 * scale.length && (radius - minor).abs() > 1e-6 * minor {
                    return Err("1D flex box radius must match the minor half-size".into());
                }
                minor
            } else {
                radius
            };
            if has_twist || box_half_size.is_some() {
                self.bind_rod_twist_joints(
                    &mut elasticity.rod,
                    &vertices,
                    &twist_joints,
                    box_half_size.is_some(),
                )?;
                elasticity.rod_chain = RodChain::from_hinges(
                    &elasticity.rod,
                    &vertices,
                    &elements,
                    self.model.joints.len(),
                )?;
            }
            if !rigid
                && grid.is_none()
                && elasticity.is_active()
                && (dimension != 1 || elasticity.damping > 0.)
                && vertices.iter().any(|&(body, _)| {
                    self.model.bodies[self.model.bodies[body].weld]
                        .mocap_id
                        .is_some()
                })
            {
                return Err("Flex elasticity does not support mocap attachments".into());
            }
            let triangles: Vec<_> = match dimension {
                2 => &elements,
                3 => &source.shell,
                _ => &[][..],
            }
            .chunks_exact(3)
            .map(|indices| [indices[0], indices[1], indices[2]])
            .collect();
            let triangle_texcoords = flex_triangle_texcoords(
                dimension,
                &triangles,
                &source.texcoords,
                &source.texcoord_indices,
            );
            let active_edges = edges
                .iter()
                .filter(|_| grid.is_none())
                .filter_map(|&endpoints| {
                    let [a, b] = endpoints.map(|id| self.model.bodies[vertices[id].0].weld);
                    (a != b).then(|| FlexEdge {
                        endpoints,
                        rest_length: (positions[endpoints[1]] - positions[endpoints[0]]).norm(),
                        inverse_weight: 0.,
                    })
                })
                .collect();
            if let Some(target) = node.keyframe_target {
                self.keyframe_targets.insert(
                    target,
                    super::attached_keyframe::Target::Flex(self.model.flexes.len()),
                );
            }
            let collision_bvh = FlexBvhNode::build(
                dimension as usize,
                &elements,
                &layers,
                &positions,
                contact.active_layers,
                radius,
            );
            self.model.flexes.push(EdgeFlex {
                compiled_rigid: None,
                elements,
                layers,
                grid,
                contact,
                interpolation: false,
                collision_bvh,
                info: Flex {
                    name,
                    dimension,
                    vertices: first_vertex..first_vertex + vertex_count,
                    edges,
                    triangles,
                    triangle_texcoords,
                    radius,
                    rgba: appearance(rgba, material.map(|id| &self.model.materials[id])),
                    group: node.parse_integer("group", 0_i32)? as u32,
                    material,
                },
                vertices,
                active_edges,
                stiffness,
                damping,
                elasticity,
                source: Some(source),
            });
            first_vertex += vertex_count;
        }
        Ok(())
    }

    fn flex_grid(
        &self,
        node: &Element,
        bodies: &str,
        mut order: i32,
        poses: &[super::Pose],
        positions: &[Vec3],
        elasticity: Option<&Element>,
        scale: super::Scale,
        strain: bool,
    ) -> Result<(FlexGrid, FlexElasticity), String> {
        let coordinates = node
            .attr("nodecoord")
            .map(values)
            .transpose()?
            .unwrap_or_else(|| vec![0.; 3 * bodies.split_whitespace().count()]);
        let nodes = bodies
            .split_whitespace()
            .enumerate()
            .map(|(index, name)| {
                let body = self
                    .model
                    .bodies
                    .iter()
                    .position(|body| body.name == name)
                    .ok_or_else(|| format!("Unknown flex node body {name:?}"))?;
                let offset = coordinates
                    .get(3 * index..3 * index + 3)
                    .ok_or("Missing flex node offset")?;
                let offset = Vec3::from_column_slice(offset);
                let container = self.body_containers.get(name).copied().unwrap_or(0);
                Ok((body, self.containers.scale(container).point(offset)))
            })
            .collect::<Result<Vec<_>, String>>()?;
        if coordinates.len() != 3 * nodes.len() {
            return Err("Flex grid requires one offset per node".into());
        }
        let world: Vec<_> = nodes
            .iter()
            .map(|&(body, offset)| poses[body].transform_point(&offset.into()).coords)
            .collect();
        let cells = node
            .attr("cellcount")
            .unwrap_or("1 1 1")
            .split_whitespace()
            .map(|n| n.parse::<usize>().map_err(|_| "Invalid flex cellcount"))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .map_err(|_| "Flex cellcount requires three values")?;
        let mut settings = FlexElasticity::default();
        let mut bending = 0.;
        let mut thickness = 0.;
        let material = if let Some(material) = elasticity {
            material.leaf("young poisson damping thickness elastic2d yield")?;
            let young = material.number("young", 0.)? * scale.force(-1);
            let poisson = material.number("poisson", 0.)?;
            thickness = material.number("thickness", 0.)? * scale.length;
            settings.damping = material.number("damping", 0.)?;
            settings.yield_strain = material.partial_array("yield", [0.; 2])?;
            if young < 0.
                || !(0. ..0.5).contains(&poisson)
                || settings.damping < 0.
                || settings.yield_strain[0] < 0.
                || settings.yield_strain[1] != 0.
            {
                return Err("Invalid interpolated flex elasticity".into());
            }
            let mode = material.attr("elastic2d").unwrap_or("none");
            if strain && young > 0. && mode != "bend" {
                return Err(
                    "Flex strain equality and stretch elasticity cannot both be present".into(),
                );
            }
            match mode {
                "none" => {}
                "stretch" | "bend" | "both" => order = -order,
                _ => return Err("Invalid interpolated shell elasticity mode".into()),
            }
            if order < 0 && thickness <= 0. {
                return Err("Interpolated shell elasticity requires positive thickness".into());
            }
            if matches!(mode, "bend" | "both") {
                bending = young * thickness.powi(3) / (12. * (1. - poisson.powi(2)));
            }
            (young > 0. && mode != "bend").then_some([young, poisson, thickness])
        } else {
            None
        };
        let material = if strain {
            Some([10., 0.3, thickness])
        } else {
            material
        };
        Ok((
            FlexGrid::from_nodes(
                nodes,
                &world,
                positions,
                cells,
                order,
                material,
                bending,
                strain,
                node.cut_cells.as_deref(),
            )?,
            settings,
        ))
    }

    pub(super) fn flex_strain_equalities(&mut self, node: &Element) -> Result<(), String> {
        node.leaf("flex active solref solimp")?;
        let name = node.required("flex")?;
        let flex = self.flex_id(name)?;
        let grid = self.model.flexes[flex].grid.as_ref().ok_or_else(|| {
            format!("Flex strain equality requires an interpolated flex {name:?}")
        })?;
        if grid.rigid {
            return Err(format!("Rigid flex {name:?} in strain equality"));
        }
        if self.model.equalities.iter().any(|equality| {
            matches!(equality.kind, EqualityKind::FlexEdges(id) | EqualityKind::FlexStrain { flex: id, .. } if id == flex)
        }) {
            return Err(format!("Repeated equality on interpolated flex {name:?}"));
        }
        let mut softness = Softness::read(node, false)?;
        softness.impedance[2] *= self.model.flexes[flex]
            .source
            .as_ref()
            .unwrap()
            .length_scale;
        let active = node.boolean("active", true)?;
        self.model
            .equalities
            .extend((0..grid.elements.len()).map(|element| Equality {
                name: String::new(),
                kind: EqualityKind::FlexStrain { flex, element },
                active,
                softness,
            }));
        Ok(())
    }

    pub(super) fn flex_equality(&self, node: &Element) -> Result<(EqualityKind, f64), String> {
        node.leaf("name flex active solref solimp")?;
        let name = node.required("flex")?;
        let id = self.flex_id(name)?;
        let flex = &self.model.flexes[id];
        if let Some(grid) = &flex.grid {
            if grid.rigid || grid.has_stretch() {
                return Err(format!(
                    "Flex equality requires a nonrigid flex without stretch elasticity: {name:?}"
                ));
            }
            if grid.strain {
                return Err(format!(
                    "Cannot combine edge and strain equalities on flex {name:?}"
                ));
            }
            return Ok((
                EqualityKind::FlexEdges(id),
                flex.source.as_ref().unwrap().length_scale,
            ));
        }
        if flex
            .vertices
            .iter()
            .all(|vertex| vertex.0 == flex.vertices[0].0)
            || flex.stiffness != 0.
            || flex.elasticity.stretch.is_some()
        {
            return Err(format!(
                "Flex equality requires a nonrigid flex without stretch elasticity: {name:?}"
            ));
        }
        Ok((
            EqualityKind::FlexEdges(id),
            flex.source.as_ref().unwrap().length_scale,
        ))
    }

    fn flex_id(&self, name: &str) -> Result<usize, String> {
        self.model
            .flexes
            .iter()
            .position(|flex| !name.is_empty() && flex.info.name == name)
            .ok_or_else(|| format!("Unknown equality flex {name:?}"))
    }
}

fn texcoord_pairs(text: &str) -> Result<Vec<[f32; 2]>, String> {
    let values: Vec<_> = text
        .split_whitespace()
        .map(|value| {
            value
                .parse::<f32>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| format!("Invalid flex texture coordinate {value:?}"))
        })
        .collect::<Result<_, _>>()?;
    if !values.len().is_multiple_of(2) {
        return Err("Flex texture coordinates require pairs".into());
    }
    Ok(values
        .chunks_exact(2)
        .map(|pair| [pair[0], pair[1]])
        .collect())
}

fn flex_texcoords(
    node: &Element,
    vertices: usize,
    elements: &[usize],
) -> Result<(Vec<[f32; 2]>, Vec<i32>), String> {
    let texcoords = texcoord_pairs(node.attr("texcoord").unwrap_or_default())?;
    let indices = if let Some(indices) = node.attr("elemtexcoord") {
        let indices = indices
            .split_whitespace()
            .map(|value| {
                value
                    .parse::<usize>()
                    .ok()
                    .filter(|&index| index < texcoords.len())
                    .ok_or_else(|| format!("Invalid flex texture coordinate index {value:?}"))
                    .map(|index| index as i32)
            })
            .collect::<Result<Vec<_>, _>>()?;
        if indices.len() != elements.len() {
            return Err("Flex texture coordinate indices must match the element corners".into());
        }
        indices
    } else if !texcoords.is_empty() {
        if texcoords.len() != vertices {
            return Err("Flex requires one texture coordinate pair per vertex".into());
        }
        elements.iter().map(|&index| index as i32).collect()
    } else {
        Vec::new()
    };
    Ok((texcoords, indices))
}

fn flex_contact(node: Option<&Element>, length: f64) -> Result<FlexContact, String> {
    let default = Element {
        tag: "contact".into(),
        ..Element::default()
    };
    let node = node.unwrap_or(&default);
    node.leaf("contype conaffinity condim friction priority solmix solref solimp margin gap selfcollide activelayers passive")?;
    let dimension = node.integer("condim", 3)?;
    if !valid_dimension(dimension) {
        return Err("Invalid flex contact dimensionality".into());
    }
    let mut softness = Softness::read(node, false)?;
    softness.margin *= length;
    softness.impedance[2] *= length;
    let mut friction = node.partial_array("friction", [1., 0.005, 0.0001])?;
    friction[1] *= length;
    friction[2] *= length;
    let self_collision = match node.attr("selfcollide").unwrap_or("auto") {
        "none" => 0,
        "narrow" => 1,
        "bvh" => 2,
        "sap" => 3,
        "auto" => 4,
        value => return Err(format!("Invalid flex selfcollide mode {value:?}")),
    };
    Ok(FlexContact {
        masks: [
            node.collision_mask("contype")?,
            node.collision_mask("conaffinity")?,
        ],
        material: ContactMaterial {
            dimension,
            softness,
            friction,
            gap: node.number("gap", 0.)? * length,
            adhesion: 0.,
            priority: node
                .attr("priority")
                .unwrap_or("0")
                .parse()
                .map_err(|_| "Invalid flex priority")?,
            solmix: node.number("solmix", 1.)?,
        },
        self_collision,
        active_layers: node
            .integer("activelayers", 1)?
            .try_into()
            .map_err(|_| "Invalid flex activelayers")?,
        passive: node.boolean("passive", false)?,
    })
}

impl Model {
    pub(crate) fn validate_flex_options(&self) -> Result<(), String> {
        if self.ipc {
            if self.integrator != Integrator::Discrete {
                return Err("IPC requires integrator='discrete'".into());
            }
            if self.solver == super::Solver::ProjectedGaussSeidel {
                return Err("IPC requires solver='Newton' or 'CG'".into());
            }
            if self.forward_inverse_enabled || self.sleep {
                return Err("IPC is incompatible with fwdinv and sleep".into());
            }
        }
        let passive_contact = !self.ipc && self.flexes.iter().any(EdgeFlex::uses_passive_contact);
        if self.integrator != Integrator::Discrete {
            if self.flexes.iter().any(|flex| {
                flex.elasticity
                    .stretch
                    .as_ref()
                    .and_then(|stretch| stretch.elements.first())
                    .is_some_and(|element| element.snh_reference.is_some())
            }) {
                return Err("Stable Neo-Hookean elasticity requires integrator='discrete'".into());
            }
            if passive_contact {
                return Err("Passive flex contact requires the discrete integrator".into());
            }
            if matches!(
                self.integrator,
                Integrator::Implicit | Integrator::ImplicitFast
            ) && self.flexes.iter().any(EdgeFlex::has_elasticity)
            {
                return Err("Unsupported implicit integration of flex elasticity".into());
            }
            return Ok(());
        }
        if self
            .flexes
            .iter()
            .any(|flex| !flex.is_rigid() && (flex.stiffness > 0. || flex.damping > 0.))
        {
            return Err(
                "The discrete integrator does not support flex edge stiffness or damping".into(),
            );
        }
        if self.solver == super::Solver::ProjectedGaussSeidel || self.noslip_iterations > 0 {
            if passive_contact {
                return Err("Passive flex contact requires a primal solver without NoSlip".into());
            }
            if self.flexes.iter().any(EdgeFlex::has_elasticity) {
                return Err(
                    "Discrete flex elasticity requires a primal solver without NoSlip".into(),
                );
            }
        }
        if self.sleep && !self.islands_enabled {
            return Err("The discrete integrator requires islands when sleep is enabled".into());
        }
        Ok(())
    }
}

fn topology(
    dimension: usize,
    mut elements: Vec<usize>,
    positions: &[Vec3],
    mut source: FlexTopology,
) -> Result<(Vec<[usize; 2]>, Vec<usize>, Vec<i32>, FlexTopology), String> {
    let vertices_per_element = dimension + 1;
    if elements.is_empty() || !elements.len().is_multiple_of(vertices_per_element) {
        return Err("Invalid flex element data".into());
    }
    let (edge_indices, facet_indices): (&[[usize; 2]], &[&[usize]]) = match dimension {
        1 => (&[[0, 1]], &[&[0], &[1]]),
        2 => (&[[1, 2], [2, 0], [0, 1]], &[&[0, 1], &[2, 0], &[1, 2]]),
        3 => (
            &[[0, 1], [1, 2], [2, 0], [2, 3], [0, 3], [1, 3]],
            &[&[0, 1, 2], &[0, 3, 1], &[0, 2, 3], &[1, 3, 2]],
        ),
        _ => unreachable!(),
    };
    let mut edges = Vec::new();
    let mut edge_ids = BTreeMap::new();
    let mut facets = BTreeMap::<Vec<usize>, Vec<(usize, Vec<usize>)>>::new();
    for (id, vertices) in elements.chunks_exact_mut(vertices_per_element).enumerate() {
        if vertices.iter().collect::<BTreeSet<_>>().len() != vertices.len() {
            return Err("Flex elements require distinct vertices".into());
        }
        if dimension == 3 {
            let origin = positions[vertices[0]];
            let [a, b, c] = [1, 2, 3].map(|i| positions[vertices[i]] - origin);
            if a.cross(&b).dot(&c) > 0. {
                vertices.swap(1, 2);
                if !source.texcoord_indices.is_empty() {
                    source.texcoord_indices.swap(id * 4 + 1, id * 4 + 2);
                }
            }
        }
        for indices in edge_indices {
            let mut edge = indices.map(|i| vertices[i]);
            edge.sort_unstable();
            source
                .element_edges
                .push(*edge_ids.entry(edge).or_insert_with(|| {
                    let id = edges.len();
                    edges.push(edge);
                    id
                }));
        }
        for indices in facet_indices {
            let facet = indices.iter().map(|&i| vertices[i]).collect::<Vec<_>>();
            let mut key = facet.clone();
            key.sort_unstable();
            facets.entry(key).or_default().push((id, facet));
        }
    }
    let count = elements.len() / vertices_per_element;
    let mut layers = vec![0; count];
    let mut adjacent = vec![Vec::new(); count];
    let mut boundary = VecDeque::new();
    for entries in facets.values() {
        if let [(element, facet)] = entries.as_slice() {
            source.shell.extend(facet);
            boundary.push_back(*element);
        }
        for pair in entries.windows(2) {
            let (a, b) = (pair[0].0, pair[1].0);
            adjacent[a].push(b);
            adjacent[b].push(a);
        }
    }
    if dimension == 3 {
        layers.fill(count as i32 + 1);
        for &element in &boundary {
            layers[element] = 0;
        }
        while let Some(element) = boundary.pop_front() {
            let layer = layers[element] + 1;
            for &neighbor in &adjacent[element] {
                if layer < layers[neighbor] {
                    layers[neighbor] = layer;
                    boundary.push_back(neighbor);
                }
            }
        }
    }
    Ok((edges, elements, layers, source))
}

#[test]
#[cfg(feature = "native-bindings")]
fn interpolated_elastic_flex_accepts_mocap_nodes() {
    use crate::{Assets, Model, State, backends::native::Model as Native};

    if std::env::var_os("MUJOCO_CORE_LIBRARY").is_none() {
        return;
    }
    let assets = Assets::new();
    let xml = r#"<mujoco>
        <option gravity="0 0 0"/>
        <worldbody>
            <body name="n000" mocap="true"/>
            <body name="n001" pos="0 0 1"/>
            <body name="n010" pos="0 1 0"/>
            <body name="n011" pos="0 1 1"/>
            <body name="n100" pos="1 0 0">
                <joint type="slide" axis="1 0 0"/>
                <joint type="slide" axis="0 1 0"/>
                <joint type="slide" axis="0 0 1"/>
                <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
            </body>
            <body name="n101" pos="1 0 1"/>
            <body name="n110" pos="1 1 0"/>
            <body name="n111" pos="1 1 1"/>
        </worldbody>
        <deformable><flex name="f" dim="3" dof="trilinear"
            node="n000 n001 n010 n011 n100 n101 n110 n111"
            body="world world world world" vertex="0 0 0  1 0 0  0 1 0  0 0 1"
            element="0 1 2 3">
            <contact contype="0" conaffinity="0"/>
            <elasticity young="100" poisson=".2"/>
        </flex></deformable>
    </mujoco>"#;
    let native = Native::from_xml(xml, &assets).unwrap();
    let rust = Model::from_xml(xml, &assets).unwrap();
    let imported =
        Model::from_bytes("flex.mjb", &native.to_hermetic_mjb().unwrap(), &assets).unwrap();
    let mut expected = native.make_data().unwrap();
    expected
        .set_state(State::MocapPosition, &[0.125, 0., 0.])
        .unwrap();
    expected.forward().unwrap();
    assert!(expected.qfrc_passive()[0].abs() > 1e-6);
    for (model, from_native) in [(&rust, false), (&imported, true)] {
        let mut actual = model.make_data().unwrap();
        actual
            .set_state(State::MocapPosition, &[0.125, 0., 0.])
            .unwrap();
        actual.forward().unwrap();
        assert!((actual.flex_positions()[0] - expected.flex_positions()[0]).norm() < 1e-10);
        assert!(actual.qfrc_passive()[0] > 1e-6);
        if from_native {
            for (actual, expected) in actual.qfrc_passive().iter().zip(expected.qfrc_passive()) {
                assert!((actual - expected).abs() < 1e-9, "{actual} vs {expected}");
            }
        }
    }
}

#[test]
fn explicit_interpolation_nodes_drive_flex_vertices() {
    use crate::{Assets, Model};
    let assets = Assets::new();
    for (dof, order) in [("trilinear", 1), ("quadratic", 2)] {
        let mut bodies = String::new();
        let mut names = Vec::new();
        let mut offsets = Vec::new();
        for i in 0..=order {
            for j in 0..=order {
                for k in 0..=order {
                    let name = format!("n{i}{j}{k}");
                    let [x, y, z] = [i, j, k].map(|v| v as f64 / order as f64);
                    let x = if order == 2 { x - 0.25 } else { x };
                    bodies.push_str(&format!(
                        r#"<body name="{name}" pos="{x} {y} {z}">
                        <joint type="slide" axis="1 0 0"/>
                        <inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>
                    </body>"#
                    ));
                    names.push(name);
                    offsets.push("0.25 0 0");
                }
            }
        }
        let coords = if order == 1 {
            String::new()
        } else {
            format!(r#"nodecoord="{}""#, offsets.join(" "))
        };
        let xml = format!(
            r#"<mujoco><worldbody>{bodies}</worldbody><deformable>
            <flex name="f" dim="3" dof="{dof}" node="{}" {coords}
              body="world world world world" vertex="0 0 0  1 0 0  0 1 0  0 0 1" element="0 1 2 3">
              <contact contype="0" conaffinity="0"/>
              <elasticity young="100" poisson=".2"/>
            </flex></deformable></mujoco>"#,
            names.join(" ")
        );
        let model = Model::from_xml(&xml, &assets).unwrap();
        let bytes = model.to_hermetic_mjb().unwrap();
        let imported = Model::from_bytes("f.mjb", &bytes, &assets).unwrap();
        let check = |m: &Model| {
            let mut data = m.make_data().unwrap();
            data.qpos_mut()[0] = 0.125;
            data.forward().unwrap();
            assert!((data.flex_positions()[0].x - 0.125).abs() < 1e-8);
            data.step().unwrap();
        };
        check(&model);
        check(&imported);
        #[cfg(all(feature = "native-bindings", not(target_arch = "wasm32")))]
        {
            use crate::backends::native::Model as Native;
            let native = Native::from_xml(&xml, &assets).unwrap();
            let native_bytes = native.to_hermetic_mjb().unwrap();
            check(&Model::from_bytes("native.mjb", &native_bytes, &assets).unwrap());
            for m in [
                native,
                Native::from_bytes("f.mjb", &bytes, &assets).unwrap(),
            ] {
                let mut data = m.make_data().unwrap();
                data.qpos_mut()[0] = 0.125;
                data.forward().unwrap();
                assert!((data.flex_positions()[0].x - 0.125).abs() < 1e-8);
                data.step().unwrap();
            }
        }
        for bad in [
            xml.replace(&format!(r#"dof="{dof}""#), ""),
            xml.replace("n000 n001", "n000"),
        ] {
            assert!(Model::from_xml(&bad, &assets).is_err());
        }
    }
}
