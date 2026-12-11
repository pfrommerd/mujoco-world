use super::{Image, invalid};
use crate::Skin;

pub(super) fn write(image: &mut Image, skins: &[Skin]) -> Result<(), String> {
    let (mut vertices, mut texcoords, mut triangles, mut bones, mut weights) = (0_i32, 0, 0, 0, 0);
    for skin in skins {
        image.int("skin_matid", skin.material.map_or(-1, |id| id as i32));
        image.int("skin_group", skin.group as i32);
        image.floats("skin_rgba", &skin.rgba);
        image.floats("skin_inflate", &[skin.inflate]);
        image.int("skin_pathadr", -1);
        range(
            image,
            "skin_vertadr",
            "skin_vertnum",
            &mut vertices,
            skin.vertices.len(),
        )?;
        range(
            image,
            "skin_faceadr",
            "skin_facenum",
            &mut triangles,
            skin.triangles.len(),
        )?;
        range(
            image,
            "skin_boneadr",
            "skin_bonenum",
            &mut bones,
            skin.bones.len(),
        )?;
        image.int(
            "skin_texcoordadr",
            if skin.texcoords.is_empty() {
                -1
            } else {
                texcoords
            },
        );
        let texcoord_count =
            i32::try_from(skin.texcoords.len()).map_err(|_| invalid("nskintexvert"))?;
        texcoords = texcoords
            .checked_add(texcoord_count)
            .ok_or_else(|| invalid("nskintexvert"))?;
        for vertex in &skin.vertices {
            image.floats("skin_vert", vertex);
        }
        for coord in &skin.texcoords {
            image.floats("skin_texcoord", coord);
        }
        for triangle in &skin.triangles {
            image.integers("skin_face", &triangle.map(|index| index as i32));
        }
        for bone in &skin.bones {
            range(
                image,
                "skin_bonevertadr",
                "skin_bonevertnum",
                &mut weights,
                bone.weights.len(),
            )?;
            image.int("skin_bonebodyid", bone.body as i32);
            image.floats("skin_bonebindpos", &bone.bind_position);
            image.floats("skin_bonebindquat", &bone.bind_quaternion);
            for &(vertex, weight) in &bone.weights {
                image.int("skin_bonevertid", vertex as i32);
                image.floats("skin_bonevertweight", &[weight]);
            }
        }
    }
    image.count("nskin", skins.len());
    for (field, count) in [
        ("nskinvert", vertices),
        ("nskintexvert", texcoords),
        ("nskinface", triangles),
        ("nskinbone", bones),
        ("nskinbonevert", weights),
    ] {
        image.count(field, count as usize);
    }
    Ok(())
}

fn range(
    image: &mut Image,
    address: &'static str,
    number: &'static str,
    offset: &mut i32,
    count: usize,
) -> Result<(), String> {
    let count = i32::try_from(count).map_err(|_| invalid(number))?;
    image.int(address, *offset);
    image.int(number, count);
    *offset = offset.checked_add(count).ok_or_else(|| invalid(address))?;
    Ok(())
}
