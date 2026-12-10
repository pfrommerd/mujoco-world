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
                &Path::from("release/world.jsx"),
                Bytes::from_static(b"export default () => <mujoco model=\"mounted\"/>;").into(),
            )
            .await
            .unwrap();
        let mut repository = AssetRepository::new();
        repository
            .mount("fixture", store.clone(), "release")
            .unwrap();
        let bundle = repository.load("asset://fixture/world.jsx").unwrap();
        store
            .put(
                &Path::from("release/world.jsx"),
                Bytes::from_static(b"invalid").into(),
            )
            .await
            .unwrap();
        assert!(bundle.schema().unwrap().is_empty());
        let world = bundle.compile(0, &Default::default()).unwrap();
        assert_eq!(world.xml, "<mujoco model=\"mounted\"/>\n");
        assert!(world.assets.is_empty());
        assert!(world.exports.is_empty());
    });
}
