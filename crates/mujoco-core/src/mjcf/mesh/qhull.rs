use super::Vec3;

#[cfg(feature = "native-qhull")]
unsafe extern "C" {
    fn mujoco_core_qhull_graph(
        points: *const f64,
        numpoints: i32,
        maxhullvert: i32,
        graph: *mut i32,
        graph_capacity: i32,
    ) -> i32;
}

pub(super) struct Hull {
    pub faces: Vec<[u32; 3]>,
    pub graph: Option<Vec<i32>>,
}

pub(super) fn polygon_order(keys: &[(i32, i32)]) -> Vec<usize> {
    // MuJoCo 4.0.1's pinned oracle uses libc++ for its unordered map. Model
    // the bucket-linked iteration so a Rust build has deterministic order.
    let mut bucket_count = 0;
    let mut buckets = Vec::<(usize, Vec<usize>)>::new();
    for index in 0..keys.len() {
        if index + 1 > bucket_count {
            let requested = if bucket_count == 0 {
                index + 1
            } else {
                2 * bucket_count
                    + usize::from(!(bucket_count > 2 && bucket_count.is_power_of_two()))
            };
            bucket_count = next_prime(requested.max(index + 1).max(2));
            let old_order: Vec<_> = buckets
                .iter()
                .flat_map(|(_, indices)| indices.iter().copied())
                .collect();
            let mut expanded = Vec::<(usize, Vec<usize>)>::new();
            for old_index in rehash_order(&old_order, keys, bucket_count) {
                let bucket = bucket_index(keys[old_index], bucket_count);
                if let Some((_, indices)) = expanded.last_mut().filter(|(id, _)| *id == bucket) {
                    indices.push(old_index);
                } else {
                    expanded.push((bucket, vec![old_index]));
                }
            }
            buckets = expanded;
        }
        let bucket = bucket_index(keys[index], bucket_count);
        if let Some((_, indices)) = buckets.iter_mut().find(|(id, _)| *id == bucket) {
            indices.insert(0, index);
        } else {
            buckets.insert(0, (bucket, vec![index]));
        }
    }
    buckets
        .into_iter()
        .flat_map(|(_, indices)| indices)
        .collect()
}

fn rehash_order(order: &[usize], keys: &[(i32, i32)], bucket_count: usize) -> Vec<usize> {
    if order.is_empty() {
        return Vec::new();
    }
    let sentinel = order.len();
    let mut next = vec![None; sentinel + 1];
    for pair in order.windows(2) {
        next[pair[0]] = Some(pair[1]);
    }
    next[sentinel] = Some(order[0]);
    let mut bucket_predecessor = vec![None; bucket_count];
    let first_bucket = bucket_index(keys[order[0]], bucket_count);
    bucket_predecessor[first_bucket] = Some(sentinel);
    let mut previous_hash_bucket = first_bucket;
    let mut previous = sentinel;
    let mut current = Some(order[0]);
    while let Some(index) = current {
        let bucket = bucket_index(keys[index], bucket_count);
        if bucket == previous_hash_bucket {
            previous = index;
            current = next[index];
        } else if bucket_predecessor[bucket].is_none() {
            bucket_predecessor[bucket] = Some(previous);
            previous = index;
            previous_hash_bucket = bucket;
            current = next[index];
        } else {
            let predecessor = bucket_predecessor[bucket].unwrap();
            next[previous] = next[index];
            next[index] = next[predecessor];
            next[predecessor] = Some(index);
            current = next[previous];
        }
    }
    let mut result = Vec::with_capacity(order.len());
    let mut current = next[sentinel];
    while let Some(index) = current {
        result.push(index);
        current = next[index];
    }
    result
}

fn bucket_index(key: (i32, i32), bucket_count: usize) -> usize {
    let hash = pair_hash(key) as usize;
    if bucket_count.is_power_of_two() {
        hash & (bucket_count - 1)
    } else if hash < bucket_count {
        hash
    } else {
        hash % bucket_count
    }
}

fn next_prime(requested: usize) -> usize {
    let mut candidate = requested.max(2);
    if candidate > 2 {
        candidate |= 1;
    }
    loop {
        let limit = (candidate as f64).sqrt() as usize;
        if candidate == 2
            || (3..=limit)
                .step_by(2)
                .all(|divisor| candidate % divisor != 0)
        {
            return candidate;
        }
        candidate += 2;
    }
}

fn pair_hash((first, second): (i32, i32)) -> u64 {
    // libc++ hashes an eight-byte double by its bits. MuJoCo then combines
    // the component hashes with its PairHash expression.
    let first = (first as f64).to_bits();
    let second = (second as f64).to_bits();
    first
        ^ second
            .wrapping_add(0x9e37_79b9)
            .wrapping_add(first.wrapping_shl(6))
            .wrapping_add(first >> 2)
}

#[cfg(test)]
#[test]
fn polygon_hash_iteration_matches_libcxx_bucket_chains() {
    assert_eq!(
        polygon_order(&[
            (-157, 162),
            (314, 157),
            (0, 0),
            (0, 314),
            (0, 157),
            (157, 162),
        ]),
        [5, 4, 3, 1, 2, 0]
    );
}

#[cfg(feature = "native-qhull")]
pub(super) fn hull(points: &[Vec3], maxhullvert: Option<usize>) -> Result<Hull, String> {
    let flattened: Vec<_> = points
        .iter()
        .flat_map(|point| point.iter().copied())
        .collect();
    let capacity = points
        .len()
        .checked_mul(16)
        .and_then(|count| count.checked_add(64))
        .ok_or("mesh hull has too many vertices")?;
    let capacity = i32::try_from(capacity).map_err(|_| "mesh hull has too many vertices")?;
    let maxhullvert = maxhullvert
        .and_then(|count| i32::try_from(count).ok())
        .unwrap_or(-1);
    let mut graph = vec![0; capacity as usize];
    // SAFETY: the input is a contiguous array of triples and the output owns
    // `capacity` writable graph entries for the duration of the Qhull call.
    let count = unsafe {
        mujoco_core_qhull_graph(
            flattened.as_ptr(),
            i32::try_from(points.len()).map_err(|_| "mesh has too many vertices")?,
            maxhullvert,
            graph.as_mut_ptr(),
            capacity,
        )
    };
    if count < 0 {
        return Err(format!(
            "Qhull failed to construct a mesh hull ({})",
            -count
        ));
    }
    graph.truncate(count as usize);
    let face_count = graph[1] as usize;
    let face_start = graph.len() - 3 * face_count;
    let faces = graph[face_start..]
        .chunks_exact(3)
        .map(|face| [face[0] as u32, face[1] as u32, face[2] as u32])
        .collect();
    Ok(Hull {
        faces,
        graph: Some(graph),
    })
}

#[cfg(not(feature = "native-qhull"))]
pub(super) fn hull(points: &[Vec3], maxhullvert: Option<usize>) -> Result<Hull, String> {
    let faces = super::limited_hull::faces(points, maxhullvert.unwrap_or(points.len()))?;
    Ok(Hull { faces, graph: None })
}
