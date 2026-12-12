//! Headless core of the impact scanner: detection, network inference, statistics,
//! storage. No GUI code here (the Rust counterpart of the rule that `detection.py`,
//! `stats.py` and `drawstyle.py` stay free of Tk and SQLite).
#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod db;
pub mod detection;
pub mod drawstyle;
pub mod export;
pub mod hole_model;
pub mod images;
pub mod imgproc;
pub mod labels;
pub mod recordfilter;
pub mod stats;
