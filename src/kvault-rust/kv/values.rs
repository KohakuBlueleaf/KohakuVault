//! From Python objects to stored bytes and back, for every table that keeps values.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyMemoryView};

use super::autopacker::{AutoPacker, ValueKey};
use super::compress::{compress, encoding_of, expand};
use super::header::{EncodingType, Header, HEADER_SIZE};

/// Only bytes go in and come out.
const NO_PACKER: u8 = 0;
const WITHOUT_PICKLE: u8 = 1;
const WITH_PICKLE: u8 = 2;

/// How one table encodes its values. Without locks, which a forked child might find held.
pub(crate) struct Values {
    headers: AtomicBool,
    packer: AtomicU8,
    compress: AtomicBool,
}

impl Values {
    /// Any Python object goes in, with a header that names its encoding.
    pub(crate) fn new(compress: bool) -> Self {
        Self {
            headers: AtomicBool::new(true),
            packer: AtomicU8::new(WITH_PICKLE),
            compress: AtomicBool::new(compress),
        }
    }

    pub(crate) fn enable_auto_pack(&self, use_pickle: bool) {
        let packer = if use_pickle {
            WITH_PICKLE
        } else {
            WITHOUT_PICKLE
        };
        self.packer.store(packer, Ordering::Relaxed);
        self.set_headers(true);
    }

    pub(crate) fn disable_auto_pack(&self) {
        self.packer.store(NO_PACKER, Ordering::Relaxed);
    }

    pub(crate) fn packer(&self) -> Option<AutoPacker> {
        match self.packer.load(Ordering::Relaxed) {
            NO_PACKER => None,
            packer => Some(AutoPacker::new(packer == WITH_PICKLE)),
        }
    }

    /// Encode as `other` does; whether values are compressed is up to the table.
    pub(crate) fn take_over(&self, other: &Self) {
        self.set_headers(other.has_headers());
        self.packer
            .store(other.packer.load(Ordering::Relaxed), Ordering::Relaxed);
    }

    pub(crate) fn set_headers(&self, on: bool) {
        self.headers.store(on, Ordering::Relaxed);
    }

    pub(crate) fn has_headers(&self) -> bool {
        self.headers.load(Ordering::Relaxed)
    }

    pub(crate) fn compresses(&self) -> bool {
        self.compress.load(Ordering::Relaxed)
    }

    /// The stored form of `value`. Runs Python code of the value's class, so no lock may
    /// be held.
    pub(crate) fn pack(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
        let stored = match self.packer() {
            Some(packer) => {
                let headers = self.has_headers();
                let (bytes, encoding) = packer.serialize(py, value)?;
                if !headers || encoding == EncodingType::Raw {
                    bytes
                } else {
                    let mut result = Vec::with_capacity(HEADER_SIZE + bytes.len());
                    result.extend_from_slice(&Header::new(encoding).encode());
                    result.extend_from_slice(&bytes);
                    result
                }
            }
            None => value
                .extract::<Vec<u8>>()
                .map_err(|_| PyTypeError::new_err("Expected bytes or bytearray"))?,
        };
        Ok(self.shrink(py, stored))
    }

    /// Like [`Self::pack`], with every bytes-like object taken as raw bytes.
    pub(crate) fn pack_bytes_like(
        &self,
        py: Python<'_>,
        value: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<u8>> {
        let raw = if let Ok(bytes) = value.downcast::<PyBytes>() {
            bytes.as_bytes().to_vec()
        } else if let Ok(bytes) = value.downcast::<PyByteArray>() {
            bytes.to_vec()
        } else if value.is_instance_of::<PyMemoryView>() {
            value.call_method0("tobytes")?.extract()?
        } else if self.packer().is_some() {
            return self.pack(py, value);
        } else {
            return Err(PyTypeError::new_err("value must be bytes-like (or enable auto-pack)"));
        };
        Ok(self.shrink(py, raw))
    }

    fn shrink(&self, py: Python<'_>, stored: Vec<u8>) -> Vec<u8> {
        if self.compresses() {
            py.allow_threads(|| compress(stored))
        } else {
            stored
        }
    }

    /// The object that `stored` holds; `key` names it in errors.
    pub(crate) fn unpack(
        &self,
        py: Python<'_>,
        key: ValueKey<'_>,
        stored: &[u8],
    ) -> PyResult<PyObject> {
        let stored = expand(stored).map_err(PyValueError::new_err)?;
        if let Some(packer) = self.packer() {
            if let Some(header) = Header::decode(&stored).map_err(PyValueError::new_err)? {
                return packer.deserialize(py, &stored[HEADER_SIZE..], header.encoding, key);
            }
        }
        Ok(PyBytes::new(py, &stored).into())
    }
}

/// Whether reading `stored` with `packer` would be refused as a pickle.
pub(crate) fn refuses(packer: Option<AutoPacker>, stored: &[u8]) -> bool {
    packer.is_some_and(|packer| !packer.use_pickle_fallback)
        && encoding_of(stored) == Some(EncodingType::Pickle)
}
