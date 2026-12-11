//! Resolve named repository plugins against the current native registry.
use std::{borrow::Cow, ffi::CStr};

use crate::mjb_bundle::{File, PLUGIN_TEXT, invalid};

use super::Library;

impl Library {
    pub(super) fn remap_plugin_slots<'a>(&self, bytes: &'a [u8]) -> Result<Cow<'a, [u8]>, String> {
        let image = File::read(bytes)?;
        let count = image.count("nplugin");
        if count == 0 {
            return Ok(Cow::Borrowed(bytes));
        }

        let manifest = (0..image.count("ntext"))
            .find_map(|index| match name(&image, "name_textadr", index) {
                Ok(PLUGIN_TEXT) => Some(text(&image, index)),
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            })
            .transpose()?;
        let Some(manifest) = manifest else {
            for index in 0..count {
                let slot = image.int("plugin", index)?;
                self.plugin_name_at_slot(slot)?;
            }
            return Ok(Cow::Borrowed(bytes));
        };
        let plugins: serde_json::Map<String, serde_json::Value> = serde_json::from_str(manifest)
            .map_err(|error| format!("Invalid {PLUGIN_TEXT}: {error}"))?;
        if plugins.len() != count {
            return Err(invalid(PLUGIN_TEXT));
        }

        // The binary stores native registry slots. Those numbers depend on which
        // libraries were loaded first, even when the plugin instances are identical.
        let offset = image.arrays["plugin"].as_ptr() as usize - bytes.as_ptr() as usize;
        let mut remapped = None;
        let mut anonymous = 0;
        for index in 0..count {
            let instance = name(&image, "name_pluginadr", index)?;
            let kind = plugins
                .get(&crate::builtin_plugins::instance_key(
                    instance,
                    &mut anonymous,
                ))
                .and_then(|plugin| plugin.get("kind"))
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| invalid(PLUGIN_TEXT))?;
            let slot = self.plugin_slot(kind)?;
            if slot != image.int("plugin", index)? {
                let output = remapped.get_or_insert_with(|| bytes.to_vec());
                let start = offset + index * 4;
                output[start..start + 4].copy_from_slice(&slot.to_le_bytes());
            }
        }
        Ok(remapped.map_or(Cow::Borrowed(bytes), Cow::Owned))
    }

    pub(super) fn plugin_name_at_slot(&self, slot: i32) -> Result<&str, String> {
        let plugin = unsafe { (self.plugin_at_slot)(slot).as_ref() }
            .ok_or_else(|| format!("MuJoCo MJB plugin slot {slot} is not registered"))?;
        let name = unsafe { CStr::from_ptr(plugin.name) }
            .to_str()
            .map_err(|error| error.to_string())?;
        crate::builtin_plugins::check(name)?;
        Ok(name)
    }
}

fn name<'a>(image: &File<'a>, array: &str, index: usize) -> Result<&'a str, String> {
    let address = image.int(array, index)?;
    if address == -1 {
        return Ok("");
    }
    let bytes = image.arrays["names"]
        .get(address as usize..)
        .ok_or_else(|| invalid(array))?;
    CStr::from_bytes_until_nul(bytes)
        .ok()
        .and_then(|name| name.to_str().ok())
        .ok_or_else(|| invalid(array))
}

fn text<'a>(image: &File<'a>, index: usize) -> Result<&'a str, String> {
    let start = usize::try_from(image.int("text_adr", index)?).map_err(|_| invalid("text_adr"))?;
    let size = usize::try_from(image.int("text_size", index)?).map_err(|_| invalid("text_size"))?;
    let bytes = image.arrays["text_data"]
        .get(start..)
        .and_then(|tail| tail.get(..size))
        .ok_or_else(|| invalid("text_data"))?;
    CStr::from_bytes_with_nul(bytes)
        .ok()
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| invalid("text_data"))
}
