use crate::{cli, export, repository::Repository};
use axum::{
    Extension, Router,
    extract::{ConnectInfo, OriginalUri, Request, connect_info::Connected},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
};
use dioxus::prelude::*;
use std::{
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};
use tokio::net::TcpListener;

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
struct Config {
    load_path: String,
    task_seed: String,
}

#[get("/world.json", seed: Extension<u64>)]
async fn config() -> Result<Config, ServerFnError> {
    Ok(Config {
        load_path: "./api/worlds".into(),
        task_seed: seed.0.to_string(),
    })
}

// On a wildcard bind only trust the address this connection actually reached.
#[derive(Clone, Copy)]
struct Local(SocketAddr);
impl Connected<axum::serve::IncomingStream<'_, TcpListener>> for Local {
    fn connect_info(stream: axum::serve::IncomingStream<'_, TcpListener>) -> Self {
        Self(stream.io().local_addr().expect("connected TCP socket"))
    }
}
fn authority(host: &str, port: u16) -> String {
    match port {
        80 => host.into(),
        _ => format!("{host}:{port}"),
    }
}

fn error(status: StatusCode, msg: impl ToString) -> Response {
    (
        status,
        axum::Json(serde_json::json!({"error":msg.to_string()})),
    )
        .into_response()
}

async fn guard(
    ConnectInfo(Local(addr)): ConnectInfo<Local>,
    Extension(hosts): Extension<Arc<Vec<String>>>,
    req: Request,
    next: Next,
) -> Response {
    {
        let ip = addr.ip().to_canonical();
        let port = addr.port();
        let header = |key: &str| req.headers().get(key).and_then(|h| h.to_str().ok());
        let host = header("host").unwrap_or_default().to_ascii_lowercase();
        let host = if port == 80 {
            host.strip_suffix(":80").unwrap_or(&host)
        } else {
            &host
        };
        let named = hosts
            .iter()
            .any(|name| host == name || host == authority(name, port));
        if !(named
            || host == url_host(ip, port)
            || ip.is_loopback() && host == authority("localhost", port))
        {
            return error(StatusCode::FORBIDDEN, "Unknown Host");
        }
        if req.uri().path().starts_with("/api/") {
            let same = header("origin").is_none_or(|o| {
                o == format!("http://{host}")
                    || named
                        && o == format!("https://{}", host.strip_suffix(":443").unwrap_or(host))
            });
            if !same
                || !matches!(
                    header("sec-fetch-site"),
                    None | Some("same-origin" | "none")
                )
            {
                return error(StatusCode::FORBIDDEN, "World downloads must be same-origin");
            }
        }
    }
    let mut response = next.run(req).await;
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, "no-store".parse().unwrap());
    response
        .headers_mut()
        .insert(header::X_CONTENT_TYPE_OPTIONS, "nosniff".parse().unwrap());
    response
}

fn url_host(ip: IpAddr, port: u16) -> String {
    if ip.is_ipv6() {
        authority(&format!("[{ip}]"), port)
    } else {
        authority(&ip.to_string(), port)
    }
}

async fn download(
    Extension(repo): Extension<Arc<Repository>>,
    OriginalUri(uri): OriginalUri,
) -> Response {
    let raw = uri.path().strip_prefix("/api/worlds/").unwrap_or_default();
    if raw.is_empty()
        || raw.len() > 16384
        || raw.contains('/')
        || uri.query().is_some()
        || raw
            .split('%')
            .skip(1)
            .any(|s| s.len() < 2 || !s.as_bytes()[..2].iter().all(u8::is_ascii_hexdigit))
    {
        return error(
            StatusCode::BAD_REQUEST,
            "Expected one URL-encoded world entry point",
        );
    }
    let Ok(decoded) = percent_encoding::percent_decode_str(raw).decode_utf8() else {
        return error(StatusCode::BAD_REQUEST, "Invalid path");
    };
    let path = decoded.trim().to_owned();
    if path.is_empty() || path.contains('\0') {
        return error(StatusCode::BAD_REQUEST, "Invalid world entry point");
    }
    match tokio::task::spawn_blocking(move || repo.compile(&path)).await {
        Ok(Ok(bytes)) => bytes.into_response(),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, e),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn asset(uri: axum::http::Uri) -> Response {
    let name = match uri.path() {
        "/" => "index.html",
        other => &other[1..],
    };
    match export::SITE.iter().find(|(path, _)| *path == name) {
        Some((_, bytes)) => (
            [(
                header::CONTENT_TYPE,
                mime_guess::from_path(name)
                    .first_or_octet_stream()
                    .to_string(),
            )],
            *bytes,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

pub async fn serve(
    root: PathBuf,
    ip: IpAddr,
    port: u16,
    mut hosts: Vec<String>,
    seed: u64,
) -> cli::Result<()> {
    let dev = export::SITE.is_empty() && std::env::var_os("DIOXUS_DEVSERVER_PORT").is_some();
    if !dev {
        export::check_site()?;
    }
    for host in &mut hosts {
        host.make_ascii_lowercase();
        if host.len() > 253
            || host.trim_end_matches('.').split('.').any(|s| {
                s.is_empty()
                    || s.len() > 63
                    || s.starts_with('-')
                    || s.ends_with('-')
                    || !s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            })
        {
            return Err(format!("Invalid --host {host}").into());
        }
    }
    let repo = Repository::discover(&root)?;
    let listener = TcpListener::bind((ip, port)).await?;
    let mut router = Router::new().register_server_functions();
    if dev {
        let public = std::env::current_exe()?.parent().unwrap().join("public");
        let html = axum::response::Html(std::fs::read_to_string(public.join("index.html"))?);
        router = router
            .serve_static_assets()
            .route("/", get(move || async move { html }));
        let port = std::env::var("DIOXUS_DEVSERVER_PORT")?.parse()?;
        for host in ["127.0.0.1", "localhost", "[::1]"] {
            hosts.push(authority(host, port))
        }
    }
    let router = router
        .with_state(dioxus_server::FullstackState::headless())
        .route("/api/worlds/{*path}", get(download))
        .fallback(get(asset))
        .layer(middleware::from_fn(guard))
        .layer(Extension(Arc::new(hosts)))
        .layer(Extension(Arc::new(repo)))
        .layer(Extension(seed));
    let ip = if ip.is_unspecified() {
        if ip.is_ipv6() {
            "::1".parse()?
        } else {
            "127.0.0.1".parse()?
        }
    } else {
        ip
    };
    println!("http://{}/", url_host(ip, listener.local_addr()?.port()));
    axum::serve(
        listener,
        router.into_make_service_with_connect_info::<Local>(),
    )
    .await?;
    Ok(())
}
