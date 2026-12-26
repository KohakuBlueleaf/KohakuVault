// Allow PyO3-specific false positive warnings
#![allow(clippy::useless_conversion)]

//! MessagePack and CBOR as bytes, from Python objects and back.

use std::fmt::Display;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAny;
use serde::de::DeserializeSeed;

use super::from_python::{Forms, FromPython};
use super::to_python::{Loaded, ToPython};

fn refused(what: &'static str) -> impl Fn(&dyn Display) -> PyErr {
    move |error| PyValueError::new_err(format!("{what} failed: {error}"))
}

fn messagepack(value: &Bound<PyAny>, forms: Forms, keep_nan: bool) -> PyResult<Vec<u8>> {
    rmp_serde::to_vec(&FromPython::new(value, forms, keep_nan))
        .map_err(|error| refused("MessagePack encoding")(&error))
}

/// Pack Python object to MessagePack format. NaN and the infinities are null, as every
/// release has written them, unless `keep_nan`.
pub fn pack_messagepack(value: &Bound<PyAny>, keep_nan: bool) -> PyResult<Vec<u8>> {
    messagepack(value, Forms::MessagePack, keep_nan)
}

/// Pack Python object to MessagePack format, if releases before 1.4.1 read it too.
pub(crate) fn pack_for_every_release(value: &Bound<PyAny>) -> PyResult<Vec<u8>> {
    messagepack(value, Forms::EveryRelease, false)
}

/// Pack Python object to MessagePack format with JSON Schema validation.
#[cfg(feature = "schema-validation")]
pub fn pack_messagepack_validated(
    value: &Bound<PyAny>,
    schema: &jsonschema::JSONSchema,
) -> PyResult<Vec<u8>> {
    // A schema speaks about values of JSON only.
    let json_value: serde_json::Value = pythonize::depythonize(value.as_any())
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(e.to_string()))?;

    // Validate against schema
    if let Err(errors) = schema.validate(&json_value) {
        let error_msgs: Vec<String> = errors.map(|e| e.to_string()).collect();
        return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
            "Validation errors: {}",
            error_msgs.join(", ")
        )));
    }

    pack_messagepack(value, false)
}

/// Unpack MessagePack data to Python object.
pub fn unpack_messagepack(py: Python, data: &[u8]) -> PyResult<Py<PyAny>> {
    let mut reader = rmp_serde::Deserializer::from_read_ref(data);
    ToPython::new(py)
        .deserialize(&mut reader)
        .map(Bound::unbind)
        .map_err(|error| refused("MessagePack decoding")(&error))
}

/// Pack Python object to CBOR format, with NaN as in [`pack_messagepack`].
pub fn pack_cbor(value: &Bound<PyAny>, _schema: Option<&str>, keep_nan: bool) -> PyResult<Vec<u8>> {
    let mut buf = Vec::new();
    ciborium::ser::into_writer(&FromPython::new(value, Forms::Cbor, keep_nan), &mut buf)
        .map_err(|error| refused("CBOR encoding")(&error))?;

    // TODO: CDDL validation if schema provided

    Ok(buf)
}

/// Unpack CBOR data to Python object.
pub fn unpack_cbor(_py: Python, data: &[u8]) -> PyResult<Py<PyAny>> {
    ciborium::de::from_reader(data)
        .map(|Loaded(object)| object)
        .map_err(|error| refused("CBOR decoding")(&error))
}
