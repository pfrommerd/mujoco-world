use bytes::Bytes;
use mujoco_world::AssetRepository;
use object_store::{ObjectStoreExt, memory::InMemory, path::Path};
use std::sync::Arc;

#[test]
fn rust_store_mount_inside_an_existing_runtime() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let store = Arc::new(InMemory::new());
        store
            .put(
                &Path::from("release/world.ts"),
                Bytes::from_static(
                    b"import {tree} from 'mjcf';\n\
                    type ModelName = string;\n\
                    export default () => tree({tag: 'mujoco', attributes: {model: 'mounted' as ModelName}});",
                )
                .into(),
            )
            .await
            .unwrap();
        let mut repository = AssetRepository::new();
        repository
            .mount("fixture", store.clone(), "release")
            .unwrap();
        let bundle = repository.load("@fixture/world.ts").unwrap();
        store
            .put(
                &Path::from("release/world.ts"),
                Bytes::from_static(b"invalid").into(),
            )
            .await
            .unwrap();
        assert!(bundle.schema().unwrap().is_empty());
        let world = bundle.compile(0, &Default::default()).unwrap();
        assert!(world.xml.starts_with("<mujoco model=\"mounted\">\n"));
        assert!(world.assets.is_empty());
        assert!(world.exports.is_empty());
    });
}
