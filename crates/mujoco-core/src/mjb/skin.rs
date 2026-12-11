use super::{Image, checked_range, invalid};
use crate::{Skin, SkinBone};

pub(super) fn read(image: &Image<'_>) -> Result<Vec<Skin>, String> {
    let range = |address, number, index, count| {
        checked_range(
            image.int(address, index)?,
            image.int(number, index)?,
            image.count(count),
            address,
        )
    };
    let mut skins = Vec::new();
    for id in 0..image.count("nskin") {
        let vertex_range = range("skin_vertadr", "skin_vertnum", id, "nskinvert")?;
        let count = vertex_range.len();
        let vertices = vertex_range
            .map(|index| image.floats("skin_vert", index))
            .collect::<Result<_, _>>()?;
        let texcoords =
            match image.optional_index("skin_texcoordadr", id, image.count("nskintexvert"))? {
                None => Vec::new(),
                Some(start) => checked_range(
                    start as i32,
                    count as i32,
                    image.count("nskintexvert"),
                    "skin_texcoordadr",
                )?
                .map(|index| image.floats("skin_texcoord", index))
                .collect::<Result<_, _>>()?,
            };
        let triangles = range("skin_faceadr", "skin_facenum", id, "nskinface")?
            .map(|index| {
                Ok([
                    image.index("skin_face", 3 * index, count)?,
                    image.index("skin_face", 3 * index + 1, count)?,
                    image.index("skin_face", 3 * index + 2, count)?,
                ])
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut bones = Vec::new();
        for index in range("skin_boneadr", "skin_bonenum", id, "nskinbone")? {
            let weights = range(
                "skin_bonevertadr",
                "skin_bonevertnum",
                index,
                "nskinbonevert",
            )?
            .map(|row| {
                let [weight] = image.floats("skin_bonevertweight", row)?;
                Ok((image.index("skin_bonevertid", row, count)?, weight))
            })
            .collect::<Result<Vec<_>, String>>()?;
            bones.push(SkinBone {
                body: image.index("skin_bonebodyid", index, image.count("nbody"))?,
                bind_position: image.floats("skin_bonebindpos", index)?,
                bind_quaternion: image.floats("skin_bonebindquat", index)?,
                weights,
            });
        }
        if count == 0 || triangles.is_empty() || bones.is_empty() {
            return Err(invalid("skin geometry"));
        }
        let [inflate] = image.floats("skin_inflate", id)?;
        skins.push(Skin {
            name: image.name("name_skinadr", id)?,
            material: image.optional_index("skin_matid", id, image.count("nmat"))?,
            group: image.int("skin_group", id)?.clamp(0, 5) as u32,
            rgba: image.floats("skin_rgba", id)?,
            inflate,
            vertices,
            texcoords,
            triangles,
            bones,
        });
    }
    Ok(skins)
}
