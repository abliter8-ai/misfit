//! nemochonk - NemoChonk-Nano 95B A7B (general.architecture `nemochonk`):
//! 3-stream static hyper-connections, 32 rank-3 Householder Gated Delta Product (GDP) layers,
//! 8 NoPE MQA layers with Lightning Indexer (top-2048), 4 dense clamped-ReLU^2 FFN layers,
//! 28 latent-space MoE layers (512 experts, top-10, 1 shared, latent=768, up+down),
//! native `sm125` MTP (`blk.40.*`), DFlash2 (`TORC_DFLASH`), Hexagon NPU offload, and 2-box USB4 pipeline.

pub mod chat;
pub mod nemochonk;
pub mod pipe;
pub mod serve;
