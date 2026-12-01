use std::path::PathBuf;

use wsp_runtime::{BackendChoice, Engine};
use wsp_ui::WorkbenchServer;

struct Args {
    headless: bool,
    port: u16,
    demo_latency_ms: u64,
    checkpoints: PathBuf,
}

impl Default for Args {
    fn default() -> Self {
        Args {
            headless: false,
            port: 0,
            demo_latency_ms: 0,
            checkpoints: PathBuf::from("checkpoints"),
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args::default();
    let mut iterator = std::env::args().skip(1);
    while let Some(flag) = iterator.next() {
        match flag.as_str() {
            "--headless" => args.headless = true,
            "--port" => {
                args.port = iterator
                    .next()
                    .ok_or("--port needs a value")?
                    .parse()
                    .map_err(|_| "--port needs a number")?;
            }
            "--demo-latency" => {
                args.demo_latency_ms = iterator
                    .next()
                    .ok_or("--demo-latency needs milliseconds")?
                    .parse()
                    .map_err(|_| "--demo-latency needs a number")?;
            }
            "--checkpoints" => {
                args.checkpoints = PathBuf::from(
                    iterator.next().ok_or("--checkpoints needs a directory")?,
                );
            }
            "--help" | "-h" => {
                println!(
                    "hood — weight-space workbench\n\n\
                     --headless            serve the UI without a native window\n\
                     --port <n>            loopback port (0 = ephemeral)\n\
                     --demo-latency <ms>   delay apply/infer responses to show pending states\n\
                     --checkpoints <dir>   where save/restore writes (default ./checkpoints)\n\n\
                     model session (against a running headless server):\n\
                     hood models | load <id> | unload | export <id> | chat <prompt> [--port 8812]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other}")),
        }
    }
    Ok(args)
}

fn main() {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if let Some(command) = raw.first() {
        if wsp_ui::client::is_command(command) {
            if let Err(error) = wsp_ui::client::run(raw) {
                eprintln!("hood: {error}");
                std::process::exit(1);
            }
            return;
        }
    }
    let args = match parse_args() {
        Ok(args) => args,
        Err(error) => {
            eprintln!("hood: {error}");
            std::process::exit(2);
        }
    };

    let mut engine = match Engine::kitchen(BackendChoice::auto()) {
        Ok(engine) => engine,
        Err(error) => {
            eprintln!("hood: engine failed to load: {error}");
            std::process::exit(1);
        }
    };
    engine.set_checkpoint_dir(args.checkpoints);

    let server = match WorkbenchServer::new(engine)
        .with_demo_latency(args.demo_latency_ms)
        .start(args.port)
    {
        Ok(server) => server,
        Err(error) => {
            eprintln!("hood: cannot bind the workbench server: {error}");
            std::process::exit(1);
        }
    };

    let url = format!("http://{}", server.addr);
    println!("HOOD workbench ready at {url}");

    if args.headless {
        println!("headless mode — open the URL above, ctrl-c to stop");
        server.wait();
        return;
    }

    #[cfg(feature = "desktop")]
    {
        println!("opening the workbench window (WebKit)");
        if let Err(error) = wsp_ui::native::run_window(&url) {
            eprintln!("hood: native window unavailable: {error}");
            println!("falling back to the headless server");
            server.wait();
        }
    }

    #[cfg(not(feature = "desktop"))]
    {
        println!("built without the desktop shell — serving headless");
        server.wait();
    }
}
