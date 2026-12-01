//! HOOD workbench surface.
//!
//! The Rust process serves a local, dependency-free instrument UI on loopback and
//! optionally hosts it in a native WebKit window. The same page is what a browser
//! review opens, so the reviewed surface is the shipped surface.

pub mod assets;
pub mod client;
pub mod hub;
pub mod server;

#[cfg(feature = "desktop")]
pub mod native;

pub use server::{RunningServer, WorkbenchServer};
