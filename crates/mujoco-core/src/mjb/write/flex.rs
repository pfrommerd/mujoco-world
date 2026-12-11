use super::{Image, Model, Vec3, bvh, unsupported};

pub(super) fn write(image: &mut Image, model: &Model) -> Result<(), String> {
    if model.flexes.is_empty() {
        return Ok(());
    }
    let static_nodes = image.sizes.get("nbvhstatic").copied().unwrap_or(0);
    let mut bvh_nodes = static_nodes;
    let poses = model.reference_body_poses();
    let mut vertex_count = 0;
    let mut edge_address = 0;
    let mut node_address = 0;
    let mut element_address = 0;
    let mut element_data_address = 0;
    let mut element_edge_address = 0;
    let mut stiffness_address = 0;
    let mut bending_address = 0;
    let mut shell_address = 0;
    let mut texcoord_address = 0;
    let mut jacobian_address = 0;
    for (id, flex) in model.flexes.iter().enumerate() {
        let info = &flex.info;
        let source = flex
            .source
            .as_ref()
            .ok_or_else(|| unsupported("flex source topology"))?;
        let positions = flex
            .vertices
            .iter()
            .map(|&(body, offset)| poses[body].transform_point(&offset.into()).coords)
            .collect::<Vec<_>>();
        bvh_nodes += bvh::write_flex(image, &flex.collision_bvh, bvh_nodes);
        let (min, max) = positions
            .iter()
            .fold((positions[0], positions[0]), |(min, max), position| {
                (min.inf(position), max.sup(position))
            });
        let center = (min + max) * 0.5;
        let size = (max - min) * 0.5;
        let element_count = flex.layers.len();
        let has_equality = model.has_flex_equality(id);
        let elasticity = &flex.elasticity;
        let grid = flex.grid.as_ref();
        let has_grid_bending = grid.is_some_and(|grid| !grid.bending.is_empty());
        let grid_flaps = (info.dimension == 2 && has_grid_bending)
            .then(|| source.edge_flaps(&flex.elements, info.edges.len()));
        // Native allocates a continuum stiffness record for bending-only
        // non-interpolated shells, even though their stretch coefficients are zero.
        let has_stiffness = grid.is_some_and(|grid| grid.has_stretch() || grid.strain)
            || elasticity.stretch.is_some()
            || elasticity.shell_thickness > 0.
            || (grid.is_none() && info.dimension == 2 && !elasticity.bending.is_empty());
        let has_jacobian = grid.is_none()
            && (has_equality
                || flex.stiffness != 0.
                || flex.damping != 0.
                || elasticity.damping != 0.
                || elasticity.stretch.is_some());
        let rigid = flex.is_rigid();
        let centered = grid
            .map_or(&flex.vertices, |grid| &grid.nodes)
            .iter()
            .all(|vertex| vertex.1 == Vec3::zeros());
        for (key, value) in [
            ("flex_contype", flex.contact.masks[0] as i32),
            ("flex_conaffinity", flex.contact.masks[1] as i32),
            ("flex_condim", flex.contact.material.dimension as i32),
            ("flex_selfcollide", flex.contact.self_collision),
            ("flex_activelayers", flex.contact.active_layers),
            ("flex_passive", i32::from(flex.contact.passive)),
            ("flex_priority", flex.contact.material.priority),
            ("flex_dim", info.dimension as i32),
            ("flex_group", info.group as i32),
            ("flex_vertadr", info.vertices.start as i32),
            ("flex_vertnum", flex.vertices.len() as i32),
            ("flex_interp", grid.map_or(0, |grid| grid.interpolation())),
            ("flex_nodeadr", node_address as i32),
            (
                "flex_nodenum",
                grid.map_or(0, |grid| grid.nodes.len() as i32),
            ),
            ("flex_edgeadr", edge_address as i32),
            ("flex_edgenum", info.edges.len() as i32),
            ("flex_elemadr", element_address as i32),
            ("flex_elemnum", element_count as i32),
            ("flex_elemdataadr", element_data_address as i32),
            ("flex_elemedgeadr", element_edge_address as i32),
            (
                "flex_stiffnessadr",
                if has_stiffness {
                    stiffness_address as i32
                } else {
                    -1
                },
            ),
            (
                "flex_bendingadr",
                if !has_grid_bending && elasticity.bending.is_empty() && elasticity.rod.is_empty() {
                    -1
                } else {
                    bending_address as i32
                },
            ),
            (
                "flex_plasticadr",
                elasticity.plastic_address.map_or(-1, |start| start as i32),
            ),
            ("flex_plasticmode", flex.plastic_mode()),
            (
                "flex_shelldataadr",
                if source.shell.is_empty() {
                    -1
                } else {
                    shell_address as i32
                },
            ),
            (
                "flex_shellnum",
                (source.shell.len() / info.dimension as usize) as i32,
            ),
            (
                "flex_texcoordadr",
                if source.texcoords.is_empty() {
                    -1
                } else {
                    texcoord_address as i32
                },
            ),
            (
                "flex_edgeequality",
                if grid.is_some_and(|grid| grid.strain) {
                    3
                } else {
                    i32::from(has_equality)
                },
            ),
        ] {
            image.int(key, value);
        }
        image.integers(
            "flex_cellnum",
            &grid.map_or([1; 3], |grid| grid.cells().map(|n| n as i32)),
        );
        let contact = flex.contact.material;
        image.doubles("flex_solmix", &[contact.solmix]);
        image.doubles("flex_solref", &contact.softness.reference);
        image.doubles("flex_solimp", &contact.softness.impedance);
        image.doubles("flex_friction", &contact.friction);
        image.doubles("flex_margin", &[contact.softness.margin]);
        image.doubles("flex_gap", &[contact.gap]);
        let size = grid.map_or(size, |grid| {
            (grid.reference.last().unwrap() - grid.reference[0]) * 0.5
        });
        image.doubles("flex_size", size.as_slice());
        image.doubles("flex_radius", &[info.radius]);
        image.doubles("flex_edgestiffness", &[flex.stiffness]);
        image.doubles("flex_edgedamping", &[flex.damping]);
        image.doubles("flex_damping", &[elasticity.damping]);
        image.doubles("flex_yield", &elasticity.yield_strain);
        if let Some(grid) = grid {
            for (&(body, offset), reference) in grid.nodes.iter().zip(&grid.reference) {
                image.int("flex_nodebodyid", body as i32);
                image.doubles("flex_node", offset.as_slice());
                image.doubles("flex_node0", reference.as_slice());
            }
            node_address += grid.nodes.len();
            if has_stiffness {
                let (slots, dofs) = grid.stiffness_layout();
                let width = dofs * dofs;
                let zeros = vec![0.; width];
                let mut elements = grid.elements.iter().peekable();
                for index in 0..slots {
                    let Some(element) = elements.next_if(|element| element.index == index) else {
                        image.doubles("flex_stiffness", &zeros);
                        continue;
                    };
                    if grid.strain {
                        image.doubles(
                            "flex_stiffness",
                            &[(element.strain_modes.len() / dofs) as f64],
                        );
                        image.doubles("flex_stiffness", &element.strain_modes);
                        image.doubles(
                            "flex_stiffness",
                            &zeros[..width - 1 - element.strain_modes.len()],
                        );
                    } else {
                        image.doubles("flex_stiffness", &element.stiffness);
                    }
                }
                stiffness_address += slots * width;
            }
            if has_grid_bending {
                image.doubles("flex_bending", &[grid.bending.len() as f64]);
                for hinge in &grid.bending {
                    image.doubles("flex_bending", &hinge.record());
                }
                bending_address += 1 + 10 * grid.bending.len();
            }
        } else if has_stiffness {
            let stride = if info.dimension == 2 { 21 } else { 24 };
            for index in 0..element_count {
                let mut coefficients = elasticity
                    .stretch
                    .as_ref()
                    .map_or([0.; 24], |stretch| stretch.elements[index].stiffness);
                if index == 0 && elasticity.shell_thickness > 0. {
                    coefficients[6] = elasticity.shell_thickness;
                }
                image.doubles("flex_stiffness", &coefficients[..stride]);
                stiffness_address += stride;
            }
        }
        image.flag("flex_rigid", rigid);
        image.flag("flex_centered", centered);
        image.flag("flex_flatskin", source.flat_skin);
        image.floats("flex_rgba", &source.rgba);
        image.integers("flex_elemlayer", &flex.layers);
        if !elasticity.rod.is_empty() {
            image.doubles("flex_bending", &[elasticity.rod.len() as f64]);
            for hinge in &elasticity.rod {
                image.doubles("flex_bending", &hinge.record());
            }
            bending_address += 1 + 10 * elasticity.rod.len();
        }

        for (vertex, (&(body, offset), position)) in
            flex.vertices.iter().zip(&positions).enumerate()
        {
            image.doubles("flex_vert", offset.as_slice());
            if let Some(grid) = grid {
                image.int("flex_vertbodyid", -1);
                image.int(
                    "flex_vertcell",
                    grid.vertex_cells[vertex].map_or(-1, |cell| cell as i32),
                );
                image.doubles("flex_vert0", grid.coordinates[vertex].as_slice());
            } else {
                image.int("flex_vertbodyid", body as i32);
                image.int("flex_vertcell", -1);
                let normalized = std::array::from_fn::<_, 3, _>(|axis| {
                    (position[axis] - center[axis]) / (2. * size[axis]).max(1e-15) + 0.5
                });
                image.doubles("flex_vert0", &normalized);
            }
        }
        let mut active = flex.active_edges.iter();
        for (edge, &endpoints) in info.edges.iter().enumerate() {
            let [a, b] = endpoints.map(|vertex| &model.bodies[flex.vertices[vertex].0]);
            let rigid_edge = grid.is_none() && a.weld == b.weld;
            let (length, weight) = if grid.is_some() {
                (0., 0.)
            } else if rigid_edge {
                (
                    (positions[endpoints[1]] - positions[endpoints[0]]).norm(),
                    0.,
                )
            } else {
                let edge = active.next().unwrap();
                debug_assert_eq!(edge.endpoints, endpoints);
                (edge.rest_length, edge.inverse_weight)
            };
            image.integers("flex_edge", &endpoints.map(|vertex| vertex as i32));
            let mut opposite = grid_flaps
                .as_ref()
                .map_or([-1; 2], |flaps| flaps[edge].map(|vertex| vertex.map_or(-1, |id| id as i32)));
            if let Some(hinge) = elasticity.bending.get(edge) {
                opposite = hinge
                    .opposite
                    .map(|vertex| vertex.map_or(-1, |id| id as i32));
                image.doubles("flex_bending", &hinge.coefficients);
                bending_address += hinge.coefficients.len();
            }
            image.integers("flex_edgeflap", &opposite);
            image.flag("flexedge_rigid", rigid_edge);
            image.doubles("flexedge_length0", &[length]);
            image.doubles("flexedge_invweight0", &[weight]);
            image.int("flexedge_J_rowadr", jacobian_address as i32);
            let mut columns = Vec::new();
            if has_jacobian {
                columns.extend(
                    a.ancestors
                        .iter()
                        .chain(&b.ancestors)
                        .map(|&dof| dof as i32),
                );
                columns.sort_unstable();
                columns.dedup();
            }
            image.int("flexedge_J_rownnz", columns.len() as i32);
            image.integers("flexedge_J_colind", &columns);
            jacobian_address += columns.len();
        }
        for (corner, &vertex) in flex.elements.iter().enumerate() {
            image.int("flex_elem", vertex as i32);
            image.int(
                "flex_elemtexcoord",
                source
                    .texcoord_indices
                    .get(corner)
                    .copied()
                    .unwrap_or(vertex as i32),
            );
        }
        for coordinates in &source.texcoords {
            image.floats("flex_texcoord", coordinates);
        }
        texcoord_address += source.texcoords.len();
        for &edge in &source.element_edges {
            image.int("flex_elemedge", edge as i32);
        }
        for &vertex in &source.shell {
            image.int("flex_shell", vertex as i32);
        }
        for _ in 0..element_count {
            image.int(
                "flex_matid",
                info.material.map_or(-1, |material| material as i32),
            );
        }
        vertex_count += positions.len();
        edge_address += info.edges.len();
        element_address += element_count;
        element_data_address += flex.elements.len();
        element_edge_address += source.element_edges.len();
        shell_address += source.shell.len();
    }
    image.count("nbvh", bvh_nodes);
    image.count("nbvhdynamic", bvh_nodes - static_nodes);
    for (field, count) in [
        ("nflex", model.flexes.len()),
        ("nflexvert", vertex_count),
        ("nflexedge", edge_address),
        ("nflexnode", node_address),
        ("nflexelem", element_address),
        ("nflexelemdata", element_data_address),
        ("nflexelemedge", element_edge_address),
        ("nflexstiffness", stiffness_address),
        ("nflexbending", bending_address),
        ("nflexshelldata", shell_address),
        ("nflextexcoord", texcoord_address),
        ("nJfe", jacobian_address),
    ] {
        image.count(field, count);
    }
    Ok(())
}
