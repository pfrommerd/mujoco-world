use bytes::Bytes;
use mujoco_world::{AssetRepository, Repositories, compile_world};
use object_store::{ObjectStore, memory::InMemory, path::Path};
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
        let repositories = Repositories::from([(
            "fixture".into(),
            AssetRepository::new(store, "release").unwrap(),
        )]);
        let world = compile_world(
            "asset://fixture/world.jsx",
            &repositories,
            0,
            &Default::default(),
        )
        .unwrap();
        assert_eq!(world.xml, "<mujoco model=\"mounted\"/>\n");
        assert!(world.assets.is_empty());
    });
}
