//! The `mct-acq` binary as it is deployed: its own start-up, not a server a
//! test assembled. It must attach a backend and drive it, or not start.

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Variables of the developer's shell that would change what is tested.
const CLEARED: [&str; 10] = [
    "MCT_PRODUCTION",
    "MCT_HW_ALLOWLIST",
    "MCT_SCRIPTED_RIG",
    "MCT_NO_HW",
    "MCT_JUMBO_PACKETS",
    "MCT_RECORDING_ENCODER",
    "MCT_RECORDING_CODEC",
    "MCT_NVENC_SESSION_BUDGET",
    "MCT_PREVIEW_H264_ENCODER",
    "MCT_DJ_STARTUP_SYNC",
];

/// `mct-acq` in `workdir` on a free port, with only `vars` set.
fn command(workdir: &Path, vars: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mct-acq"));
    for name in CLEARED {
        command.env_remove(name);
    }
    command
        .current_dir(workdir)
        .env("MCT_TEST_PORT", "0")
        .env("RUST_LOG", "info")
        .envs(vars.iter().copied())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    command
}

/// Start-up must fail: exit status 2, without ever listening. Returns stderr.
#[allow(dead_code)]
fn refused(vars: &[(&str, &str)]) -> String {
    let workdir = tempfile::tempdir().unwrap();
    let output = command(workdir.path(), vars).output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(!stderr.contains("listening on"), "{stderr}");
    stderr
}

#[cfg(not(any(feature = "link-spinnaker", feature = "test-control")))]
#[test]
fn a_build_without_cameras_refuses_to_start() {
    let stderr = refused(&[]);
    assert!(stderr.contains("no acquisition backend is attached"), "{stderr}");
    assert!(stderr.contains("link-spinnaker,ffmpeg-nvenc"), "{stderr}");
}

/// `MCT_NO_HW=1` stops the start-up at the SDK, so this needs no camera. That
/// it gets as far as the SDK shows that `main` attaches the hardware backend.
#[cfg(all(feature = "link-spinnaker", not(feature = "test-control")))]
#[test]
fn a_hardware_build_refuses_to_start_without_its_cameras() {
    let no_hw = ("MCT_NO_HW", "1");
    let stderr = refused(&[no_hw, ("MCT_HW_ALLOWLIST", "24000001")]);
    assert!(stderr.contains("cannot start the engine"), "{stderr}");
    assert!(stderr.contains("MCT_NO_HW=1"), "{stderr}");
    let stderr = refused(&[no_hw]);
    assert!(stderr.contains("MCT_HW_ALLOWLIST is empty"), "{stderr}");
    let stderr = refused(&[no_hw, ("MCT_RECORDING_ENCODER", "x264")]);
    assert!(stderr.contains("MCT_RECORDING_ENCODER"), "{stderr}");
}

// ---------------------------------------------------------------------------
// A running server
// ---------------------------------------------------------------------------

/// A running `mct-acq`, stopped with SIGTERM (the cameras are released then).
#[allow(dead_code)]
struct Server {
    child: Child,
    address: String,
    log: Arc<Mutex<String>>,
}

#[allow(dead_code)]
impl Server {
    fn start(workdir: &Path, vars: &[(&str, &str)]) -> Self {
        let mut child = command(workdir, vars).spawn().unwrap();
        let log = Arc::new(Mutex::new(String::new()));
        let (sender, receiver) = std::sync::mpsc::channel();
        let lines = BufReader::new(child.stderr.take().unwrap()).lines();
        let sink = Arc::clone(&log);
        std::thread::spawn(move || {
            for line in lines.map_while(Result::ok) {
                if let Some((_, rest)) = line.split_once("listening on http://0.0.0.0:") {
                    let port = rest.split_whitespace().next().unwrap();
                    let _ = sender.send(format!("127.0.0.1:{port}"));
                }
                let mut log = sink.lock().unwrap();
                log.push_str(&line);
                log.push('\n');
            }
        });
        // The SDK can take most of a minute to open on a LAN with many devices.
        match receiver.recv_timeout(Duration::from_secs(180)) {
            Ok(address) => Self { child, address, log },
            Err(_) => {
                terminate(&mut child);
                panic!("the server did not start:\n{}", log.lock().unwrap());
            }
        }
    }

    fn log(&self) -> String {
        self.log.lock().unwrap().clone()
    }

    /// SIGTERM; returns the exit status.
    fn stop(mut self) -> Option<i32> {
        terminate(&mut self.child)
    }

    async fn request(&self, method: &str, path: &str, body: Option<serde_json::Value>) -> (u16, String) {
        use http_body_util::{BodyExt, Full};
        use hyper_util::client::legacy::Client;
        use hyper_util::rt::TokioExecutor;

        let client = Client::builder(TokioExecutor::new()).build_http();
        let request = http::Request::builder()
            .method(method)
            .uri(format!("http://{}/api/v1{path}", self.address))
            .header("content-type", "application/json")
            .body(Full::new(bytes::Bytes::from(
                body.map(|b| b.to_string()).unwrap_or_default(),
            )))
            .unwrap();
        let response = client.request(request).await.unwrap();
        let status = response.status().as_u16();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        terminate(&mut self.child);
    }
}

/// SIGTERM, never SIGKILL first: a killed server leaves the cameras as it
/// configured them.
fn terminate(child: &mut Child) -> Option<i32> {
    if let Ok(Some(status)) = child.try_wait() {
        return status.code();
    }
    let pid = nix::unistd::Pid::from_raw(i32::try_from(child.id()).unwrap());
    let _ = nix::sys::signal::kill(pid, nix::sys::signal::Signal::SIGTERM);
    let deadline = Instant::now() + Duration::from_secs(120);
    while Instant::now() < deadline {
        if let Ok(Some(status)) = child.try_wait() {
            return status.code();
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let _ = child.kill();
    child.wait().ok().and_then(|status| status.code())
}

/// Configure `config` (in the server's config directory), preview it over
/// `/video_ws?codec=h264` until `frames` access units came, and stop.
/// Returns the size of the picture and the received access units.
#[allow(dead_code)]
async fn stream_h264(server: &Server, config: &str, serials: usize, frames: usize) -> ((u16, u16), Vec<u8>) {
    use futures_util::StreamExt;

    let (status, body) = server
        .request("POST", "/current_config", Some(serde_json::json!({ "config": config })))
        .await;
    assert_eq!(status, 200, "configure: {body}\n{}", server.log());
    let (_, cameras) = server.request("GET", "/camera_status", None).await;
    let cameras: serde_json::Value = serde_json::from_str(&cameras).unwrap();
    assert_eq!(cameras.as_array().unwrap().len(), serials, "{cameras}");

    let url = format!("ws://{}/api/v1/video_ws?codec=h264", server.address);
    let (mut socket, _) = tokio_tungstenite::connect_async(url).await.unwrap();
    let preview = server.request("POST", "/preview", Some(serde_json::json!({ "max_frames": 100_000 })));
    let receive = async {
        let (mut size, mut stream, mut last_pts) = (None, Vec::new(), i64::MIN);
        for index in 0..frames {
            let message = tokio::time::timeout(Duration::from_secs(60), socket.next())
                .await
                .unwrap_or_else(|_| panic!("no preview frame {index}:\n{}", server.log()))
                .unwrap()
                .unwrap();
            let packet = message.into_data();
            // CV01: magic, codec, flags, index, count, width, height, pts.
            assert_eq!(&packet[..5], b"CV01\x01", "access unit {index}");
            if index == 0 {
                assert_eq!(packet[5] & 0b11, 0b11, "the first one has IDR and SPS/PPS");
            }
            let of = |at: usize| u16::from_be_bytes([packet[at], packet[at + 1]]);
            assert_eq!(*size.get_or_insert((of(8), of(10))), (of(8), of(10)));
            let pts = i64::from_be_bytes(packet[12..20].try_into().unwrap());
            assert!(pts > last_pts, "pts {pts} after {last_pts}");
            last_pts = pts;
            stream.extend_from_slice(&packet[20..]);
        }
        let (status, _) = server.request("POST", "/stop", None).await;
        assert_eq!(status, 200);
        (size.unwrap(), stream)
    };
    let ((status, body), received) = tokio::join!(preview, receive);
    assert_eq!(status, 200, "preview: {body}\n{}", server.log());
    let (_, idle) = server.request("GET", "/recording_status", None).await;
    assert_eq!(idle, "\"Idle\"");
    received
}

#[cfg(all(feature = "test-control", feature = "ffmpeg-nvenc"))]
#[tokio::test(flavor = "multi_thread")]
async fn the_server_configures_its_cameras_and_streams_h264() {
    let workdir = tempfile::tempdir().unwrap();
    let scenario = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/scenarios/clean-2cam.yaml");
    // The scenario's `config:` block is the camera config of its rig.
    let text = std::fs::read_to_string(&scenario).unwrap();
    let config: Vec<&str> = text
        .lines()
        .skip_while(|line| *line != "config:")
        .skip(1)
        .take_while(|line| line.starts_with("  "))
        .map(|line| &line[2..])
        .collect();
    std::fs::write(workdir.path().join("rig.yaml"), config.join("\n")).unwrap();
    std::fs::create_dir(workdir.path().join("data")).unwrap();

    let server = Server::start(
        workdir.path(),
        &[
            ("MCT_SCRIPTED_RIG", scenario.to_str().unwrap()),
            ("MCT_CONFIG_PATH", workdir.path().to_str().unwrap()),
            ("MCT_RECORDING_ENCODER", "cpu"),
        ],
    );
    let (size, stream) = stream_h264(&server, "rig.yaml", 2, 20).await;
    assert_eq!(size.1, 1080);
    assert!(stream.starts_with(&[0, 0, 0, 1]) || stream.starts_with(&[0, 0, 1]), "Annex B");
    assert_eq!(server.stop(), Some(0));
}

/// Real cameras. Run it by hand:
///
/// ```text
/// MCT_TEST_CAMERAS=<serials> MCT_TEST_CONFIG=<dir/config.yaml> [MCT_TEST_OUT=x.h264] \
///   cargo test -p api-server --features link-spinnaker,ffmpeg-nvenc \
///   --test server_boot -- --ignored --nocapture
/// ```
///
/// plus the settings of `api_server::backend` as `MCT_TEST_VARS="A=1 B=2"`.
#[cfg(all(feature = "link-spinnaker", feature = "ffmpeg-nvenc", not(feature = "test-control")))]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "drives real cameras"]
async fn real_cameras_stream_h264() {
    let serials = std::env::var("MCT_TEST_CAMERAS").expect("MCT_TEST_CAMERAS");
    let config = std::path::PathBuf::from(std::env::var("MCT_TEST_CONFIG").expect("MCT_TEST_CONFIG"));
    let extra = std::env::var("MCT_TEST_VARS").unwrap_or_default();
    let workdir = tempfile::tempdir().unwrap();
    std::fs::create_dir(workdir.path().join("data")).unwrap();

    let mut vars = vec![
        ("MCT_HW_ALLOWLIST", serials.as_str()),
        ("MCT_CONFIG_PATH", config.parent().unwrap().to_str().unwrap()),
    ];
    vars.extend(extra.split_whitespace().map(|pair| pair.split_once('=').expect("A=1")));
    let server = Server::start(workdir.path(), &vars);
    let log = Arc::clone(&server.log);
    let name = config.file_name().unwrap().to_str().unwrap();
    let started = Instant::now();
    let (size, stream) = stream_h264(&server, name, serials.split(',').count(), 150).await;
    println!("{size:?}, {} bytes in 150 access units, {:?} with configure", stream.len(), started.elapsed());
    if let Some(path) = std::env::var_os("MCT_TEST_OUT") {
        std::fs::write(path, &stream).unwrap();
    }
    let status = server.stop();
    let log = log.lock().unwrap();
    println!("{log}");
    assert_eq!(status, Some(0));
    assert_eq!(log.matches("camera released as found").count(), serials.split(',').count());
}
