use std::{
    cell::{Ref, RefCell},
    collections::BTreeMap,
    io::Cursor,
    ops::Deref,
};

use crate::Assets;

pub(super) struct Bundle<'a> {
    assets: &'a Assets,
    aliases: Option<&'a Assets>,
    archives: RefCell<Archives>,
}

#[derive(Default)]
struct Archives {
    members: Assets,
    mounted: BTreeMap<String, zip::ZipArchive<Cursor<Vec<u8>>>>,
}

pub(super) enum Bytes<'a> {
    Direct(&'a [u8]),
    Member(Ref<'a, [u8]>),
}

impl Deref for Bytes<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Direct(bytes) => bytes,
            Self::Member(bytes) => bytes,
        }
    }
}

fn archive_prefixes(path: &str) -> impl Iterator<Item = &str> {
    path.match_indices('/')
        .map(|(end, _)| &path[..end])
        .filter(|prefix| matches!(prefix.rsplit_once('.'), Some((_, "mjz" | "zip"))))
}

impl<'a> Bundle<'a> {
    pub(super) fn new(assets: &'a Assets) -> Self {
        Self {
            assets,
            aliases: None,
            archives: RefCell::default(),
        }
    }

    pub(super) fn with_aliases(mut self, aliases: &'a Assets) -> Self {
        self.aliases = Some(aliases);
        self
    }

    fn supplied(&self, path: &str) -> Option<&[u8]> {
        self.assets
            .get(path)
            .or_else(|| self.aliases?.get(path))
            .map(Vec::as_slice)
    }

    pub(super) fn contains(&self, path: &str) -> bool {
        self.supplied(path).is_some() || self.archives.borrow().members.contains_key(path)
    }

    pub(super) fn bytes(&self, path: &str) -> Bytes<'_> {
        if let Some(bytes) = self.supplied(path) {
            return Bytes::Direct(bytes);
        }
        Bytes::Member(Ref::map(self.archives.borrow(), |files| {
            files.members[path].as_slice()
        }))
    }

    pub(super) fn archive_mount<'p>(&self, path: &'p str) -> Option<&'p str> {
        archive_prefixes(path).find(|prefix| {
            self.contains(prefix) || self.archives.borrow().mounted.contains_key(*prefix)
        })
    }

    pub(super) fn basename_asset(&self, file: &str) -> Option<&str> {
        let filename = super::basename(file);
        self.assets
            .keys()
            .chain(self.aliases.into_iter().flat_map(Assets::keys))
            .find(|path| {
                super::basename(path).eq_ignore_ascii_case(filename)
                    && self.archive_mount(path).is_none()
            })
            .map(String::as_str)
    }

    pub(super) fn contains_resource(&self, path: &str) -> Result<bool, String> {
        if self.contains(path) {
            return Ok(true);
        }
        let mut parent = None;
        for archive in archive_prefixes(path) {
            if self.archives.borrow().mounted.contains_key(archive) {
                parent = Some(archive);
                continue;
            }
            if !self.contains(archive)
                && let Some(parent) = parent
            {
                self.load_member(parent, archive)?;
            }
            if self.contains(archive) {
                let bytes = self.bytes(archive).to_vec();
                self.mount(archive, bytes)?;
                parent = Some(archive);
            }
        }
        match parent {
            Some(archive) => self.load_member(archive, path),
            None => Ok(false),
        }
    }

    pub(super) fn mount(&self, archive: &str, bytes: Vec<u8>) -> Result<(), String> {
        let reader = crate::mjz::open_archive(archive, Cursor::new(bytes))?;
        self.archives
            .borrow_mut()
            .mounted
            .insert(archive.to_owned(), reader);
        Ok(())
    }

    fn load_member(&self, archive: &str, path: &str) -> Result<bool, String> {
        let name = &path[archive.len() + 1..];
        let mut files = self.archives.borrow_mut();
        let zip = files.mounted.get_mut(archive).unwrap();
        let Some(bytes) = crate::mjz::read_named(archive, zip, name)? else {
            return Ok(false);
        };
        files.members.insert(path.to_owned(), bytes);
        Ok(true)
    }
}
