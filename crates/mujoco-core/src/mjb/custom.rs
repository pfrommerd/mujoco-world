use std::{collections::BTreeSet, ops::Range};

use super::{Image, checked_range, invalid};
use crate::{ObjectType, TupleElement, custom::CustomData};

pub(super) struct Table {
    pub count: &'static str,
    pub data_count: &'static str,
    pub names: &'static str,
    pub addresses: &'static str,
    pub sizes: &'static str,
}

pub(super) const TEXT: Table = Table {
    count: "ntext",
    data_count: "ntextdata",
    names: "name_textadr",
    addresses: "text_adr",
    sizes: "text_size",
};

pub(super) const NUMERIC: Table = Table {
    count: "nnumeric",
    data_count: "nnumericdata",
    names: "name_numericadr",
    addresses: "numeric_adr",
    sizes: "numeric_size",
};

pub(super) const TUPLE: Table = Table {
    count: "ntuple",
    data_count: "ntupledata",
    names: "name_tupleadr",
    addresses: "tuple_adr",
    sizes: "tuple_size",
};

pub(super) fn read(image: &Image<'_>) -> Result<CustomData, String> {
    let text = read_records(image, &TEXT, |range| {
        let value = image.arrays["text_data"][range]
            .strip_suffix(&[0])
            .filter(|data| !data.contains(&0))
            .ok_or_else(|| invalid("text_data"))?;
        Ok(std::str::from_utf8(value)
            .map_err(|_| invalid("text_data"))?
            .to_owned())
    })?;
    let numeric = read_records(image, &NUMERIC, |range| {
        range
            .map(|index| image.raw_double("numeric_data", index))
            .collect()
    })?;
    let tuples = read_records(image, &TUPLE, |range| {
        range
            .map(|index| {
                let object_type = ObjectType::from_code(image.int("tuple_objtype", index)?)
                    .ok_or_else(|| invalid("tuple_objtype"))?;
                let object_id = image.int("tuple_objid", index)?;
                if let Some(field) = object_type.count_field()
                    && object_id as usize >= image.count(field)
                {
                    return Err(invalid("tuple_objid"));
                }
                Ok(TupleElement {
                    object_type,
                    object_id,
                    parameter: image.raw_double("tuple_objprm", index)?,
                })
            })
            .collect()
    })?;
    Ok(CustomData {
        text,
        numeric,
        tuples,
    })
}

fn read_records<T>(
    image: &Image<'_>,
    table: &Table,
    mut read: impl FnMut(Range<usize>) -> Result<T, String>,
) -> Result<Vec<(String, T)>, String> {
    let mut records = Vec::new();
    let mut names = BTreeSet::new();
    for id in 0..image.count(table.count) {
        let name = image.name(table.names, id)?;
        if name.is_empty() || !names.insert(name.clone()) {
            return Err(invalid(table.names));
        }
        let range = checked_range(
            image.int(table.addresses, id)?,
            image.int(table.sizes, id)?,
            image.count(table.data_count),
            table.data_count,
        )?;
        if range.is_empty() {
            return Err(invalid(table.sizes));
        }
        records.push((name, read(range)?));
    }
    Ok(records)
}
