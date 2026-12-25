//! Structured data: MessagePack, with or without a JSON Schema, and CBOR.

mod formats;
mod from_python;
mod to_python;

pub(crate) use formats::pack_for_every_release;
#[cfg(feature = "schema-validation")]
pub use formats::pack_messagepack_validated;
pub use formats::{pack_cbor, pack_messagepack, unpack_cbor, unpack_messagepack};
