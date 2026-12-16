//! Test-only launcher for Holochain's own bootstrap and embedded Iroh relay.
use kitsune2_bootstrap_srv::{BootstrapSrv, Config};
use std::net::{Ipv4Addr, SocketAddr};

fn main() {
    let port: u16 = std::env::args().nth(1).expect("port").parse().expect("u16");
    rustls::crypto::ring::default_provider().install_default().unwrap();
    let mut config = Config::testing();
    config.listen_address_list = vec![SocketAddr::from((Ipv4Addr::LOCALHOST, port))];
    let server = BootstrapSrv::new(config).expect("test Kitsune bootstrap");
    server.print_addrs();
    loop {
        std::thread::park();
    }
}
