pub mod ca;
pub mod chunk;
pub mod svo;
pub mod utils;

use clap::Args;

#[derive(Args, Debug, Clone, Copy)]
pub struct GlobalConfig {
    #[arg(long, default_value_t = 256)]
    pub size: u32,

    #[arg(long, default_value_t = 1337)]
    pub seed: u32,
}

pub mod worlds {
    include!(concat!(env!("OUT_DIR"), "/auto_worlds.rs"));
}
