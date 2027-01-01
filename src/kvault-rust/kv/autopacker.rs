//! Auto-packing for arbitrary Python objects
//!
//! Automatically detects type and chooses best serialization:
//!
//! Priority order:
//! 1. bytes → Raw (no encoding/header)
//! 2. Wrapped types (MsgPack, Json, Cbor, Pickle) → Specified encoding
//! 3. **DataPacker-supported types**:
//!    - numpy array → vec:* (f32, i64, etc.)
//!    - int → i64
//!    - float → f64
//! 4. str → UTF-8 encode (simple, automatic decode)
//! 5. dict/list → MessagePack if every release reads it, else Pickle; without pickles
//!    MessagePack or CBOR, whichever has a form for all of it
//! 6. Custom objects → Pickle (last resort)
//!
//! Numbers that eight bytes do not tell apart (see `number.rs`) go the way of 5.

use super::header::EncodingType;
use super::number::Number;
use crate::packer::{
    pack_cbor, pack_for_every_release, pack_messagepack, unpack_cbor, unpack_messagepack,
    DataPacker, ElementType, PackerDType,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt, PyList, PyString};
use pyo3::IntoPyObjectExt;

/// Where a stored value lies, for an error to name it.
#[derive(Clone, Copy)]
pub enum ValueKey<'a> {
    Bytes(&'a [u8]),
    Text(&'a str),
    Id(i64),
}

/// The package's `PickleRefused` for the value at `key`.
pub(crate) fn pickle_refused(py: Python<'_>, key: ValueKey<'_>) -> PyErr {
    let error = py
        .import("kohakuvault.errors")
        .and_then(|errors| errors.getattr("PickleRefused"))
        .and_then(|class| match key {
            ValueKey::Bytes(key) => class.call1((PyBytes::new(py, key),)),
            ValueKey::Text(key) => class.call1((key,)),
            ValueKey::Id(id) => class.call1((id,)),
        });
    match error {
        Ok(error) => PyErr::from_value(error),
        Err(error) => error,
    }
}

/// Anything shorter can be a number or text.
const SMALLEST_VECTOR: usize = 9;

/// Whether `data` is an array and nothing else: its type, its shape, and just the bytes that
/// follow from them. Releases before 1.4.1 have written small ones like this.
fn is_small_vector(data: &[u8]) -> bool {
    let [element, dimensions, rest @ ..] = data else {
        return false;
    };
    let Some(element) = ElementType::from_u8(*element) else {
        return false;
    };
    let Some((shape, values)) = rest.split_at_checked(usize::from(*dimensions) * 4) else {
        return false;
    };
    let mut sizes = shape
        .chunks_exact(4)
        .map(|size| u64::from(u32::from_le_bytes([size[0], size[1], size[2], size[3]])));
    let bytes = sizes.try_fold(element.byte_size() as u64, |all, size| all.checked_mul(size));
    bytes == Some(values.len() as u64)
}

/// Whether a pickle written here names a module of numpy.
fn names_numpy(pickled: &[u8]) -> bool {
    // A text of up to 255 bytes: this mark, its length, the text.
    const SHORT_TEXT: u8 = 0x8c;
    const NAME: &[u8] = b"numpy";
    memchr::memmem::find_iter(pickled, NAME).any(|at| {
        at > 1
            && pickled[at - 2] == SHORT_TEXT
            && (usize::from(pickled[at - 1]) == NAME.len()
                || pickled.get(at + NAME.len()) == Some(&b'.'))
    })
}

/// Auto-packer that detects type and serializes accordingly
#[derive(Clone, Copy)]
pub struct AutoPacker {
    /// Whether pickles are written as a last resort, and read at all.
    pub use_pickle_fallback: bool,
}

impl AutoPacker {
    pub fn new(use_pickle_fallback: bool) -> Self {
        Self { use_pickle_fallback }
    }

    /// Serialize a Python object automatically
    ///
    /// Returns: (serialized_bytes, encoding_type)
    pub fn serialize(
        &self,
        py: Python,
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<u8>, EncodingType)> {
        // 1. Check if it's bytes - keep raw (no header!)
        if obj.is_instance_of::<PyBytes>() {
            let bytes: Vec<u8> = obj.extract()?;
            return Ok((bytes, EncodingType::Raw));
        }

        // Builtin types cannot override wrapper/numeric protocols.
        if obj.is_exact_instance_of::<PyDict>() || obj.is_exact_instance_of::<PyList>() {
            return self.serialize_container(py, obj);
        }
        if let Ok(real) = obj.cast_exact::<PyFloat>() {
            return self.serialize_number(py, Number::Real(real.value()), real);
        }
        if let Ok(text) = obj.cast_exact::<PyString>() {
            if let Ok(text) = text.to_cow() {
                return Ok((text.into_owned().into_bytes(), EncodingType::Utf8String));
            }
        }

        // 2. Check if it's a wrapped type (MsgPack, Json, Cbor, Pickle)
        if obj.hasattr("encoding_name")? && obj.hasattr("data")? {
            let encoding_name: String = obj.getattr("encoding_name")?.extract()?;
            let data = obj.getattr("data")?;

            return match encoding_name.as_str() {
                "msgpack" => {
                    let bytes = pack_messagepack(&data, true)?;
                    Ok((bytes, EncodingType::MessagePack))
                }
                "json" => {
                    let json_mod = py.import("json")?;
                    let json_str = json_mod.call_method1("dumps", (&data,))?;
                    let bytes: Vec<u8> = json_str.extract::<String>()?.into_bytes();
                    Ok((bytes, EncodingType::Json))
                }
                "cbor" => {
                    let bytes = pack_cbor(&data, None, true)?;
                    Ok((bytes, EncodingType::Cbor))
                }
                "pickle" => {
                    let pickle = py.import("pickle")?;
                    let pickled = pickle.call_method1("dumps", (&data,))?;
                    let bytes: Vec<u8> = pickled.extract()?;
                    Ok((bytes, EncodingType::Pickle))
                }
                _ => Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "Unknown encoding wrapper: {}",
                    encoding_name
                ))),
            };
        }

        // 3. Try numpy array → DataPacker vec:*
        if obj.hasattr("__array__")? {
            if let Ok(result) = self.serialize_numpy(py, obj) {
                return Ok(result);
            }
        }

        // 4. Try int → DataPacker i64
        if let Ok(whole) = obj.extract::<i64>() {
            return self.serialize_number(py, Number::Whole(whole), whole);
        }
        if let Ok(whole) = obj.extract::<u64>() {
            return self.serialize_container(py, whole.into_pyobject(py)?.as_any());
        }
        if obj.is_instance_of::<PyInt>() {
            return self.serialize_container(py, obj);
        }

        // 5. Try float → DataPacker f64
        if let Ok(real) = obj.extract::<f64>() {
            return self.serialize_number(py, Number::Real(real), real);
        }

        // 6. Try str → UTF-8 encode (simple, always decodable)
        if let Ok(s) = obj.extract::<String>() {
            let bytes = s.into_bytes();
            return Ok((bytes, EncodingType::Utf8String));
        }

        // 7. Try dict/list → MessagePack first, fallback to Pickle if fails
        if obj.is_instance_of::<PyDict>() || obj.is_instance_of::<PyList>() {
            return self.serialize_container(py, obj);
        }

        // 8. Last resort: Pickle (for custom objects)
        if self.use_pickle_fallback {
            let pickle = py.import("pickle")?;
            let pickled = pickle.call_method1("dumps", (obj,))?;
            let bytes: Vec<u8> = pickled.extract()?;
            return Ok((bytes, EncodingType::Pickle));
        }

        Err(pyo3::exceptions::PyTypeError::new_err(
            "Cannot auto-pack object: unsupported type and pickle fallback disabled",
        ))
    }

    fn serialize_number<'py>(
        &self,
        py: Python<'py>,
        number: Number,
        value: impl IntoPyObject<'py, Error: Into<PyErr>>,
    ) -> PyResult<(Vec<u8>, EncodingType)> {
        match number.bytes() {
            Some(bytes) => Ok((bytes.to_vec(), EncodingType::DataPacker)),
            None => self.serialize_container(py, &value.into_bound_py_any(py)?),
        }
    }

    /// Releases before 1.4.1 read pickles, and no MessagePack with bytes or with keys that
    /// are not text. NaN and the infinities are null in the other two, as before: programs
    /// hand what they read on as JSON, which has none.
    fn serialize_container(
        &self,
        py: Python<'_>,
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<u8>, EncodingType)> {
        if let Ok(bytes) = pack_for_every_release(obj) {
            return Ok((bytes, EncodingType::MessagePack));
        }
        if self.use_pickle_fallback {
            let pickled = py.import("pickle")?.call_method1("dumps", (obj,))?;
            return Ok((pickled.extract()?, EncodingType::Pickle));
        }
        if let Ok(bytes) = pack_messagepack(obj, false) {
            return Ok((bytes, EncodingType::MessagePack));
        }
        match pack_cbor(obj, None, false) {
            Ok(bytes) => Ok((bytes, EncodingType::Cbor)),
            Err(error) => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "Cannot auto-pack object with pickle disabled: {}",
                error.value(py)
            ))),
        }
    }

    /// Serialize numpy array to DataPacker vec:* format
    fn serialize_numpy(
        &self,
        py: Python,
        obj: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<u8>, EncodingType)> {
        // Get shape (not used since we use arbitrary shape format, but needed to validate)
        let shape_obj = obj.getattr("shape")?;
        let shape_tuple = shape_obj.cast::<pyo3::types::PyTuple>()?;
        let _shape: Vec<usize> = shape_tuple
            .iter()
            .map(|x| x.extract::<usize>())
            .collect::<Result<Vec<_>, _>>()?;

        // Get dtype
        let dtype_obj = obj.getattr("dtype")?;
        let dtype_name_obj = dtype_obj.getattr("name")?;
        let dtype_name: String = dtype_name_obj.extract()?;

        // Map numpy dtype to our ElementType
        let element_type = match dtype_name.as_str() {
            "float32" => ElementType::F32,
            "float64" => ElementType::F64,
            "int32" => ElementType::I32,
            "int64" => ElementType::I64,
            "uint8" => ElementType::U8,
            "uint16" => ElementType::U16,
            "uint32" => ElementType::U32,
            "uint64" => ElementType::U64,
            "int8" => ElementType::I8,
            "int16" => ElementType::I16,
            _ => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "Unsupported numpy dtype: {}",
                    dtype_name
                )))
            }
        };

        // Use arbitrary shape format (includes shape in data)
        // This allows deserializer to reconstruct shape without metadata
        let dtype = PackerDType::Vector {
            element_type,
            fixed_shape: None, // Arbitrary shape
        };
        let packer = DataPacker { dtype, keep_nan: false };

        // Pack the array; every release reads it by the shape in it, and leaves out the rest
        let mut bytes = packer.pack_impl(py, obj)?;
        if bytes.len() < SMALLEST_VECTOR {
            bytes.resize(SMALLEST_VECTOR, 0);
        }

        Ok((bytes, EncodingType::DataPacker))
    }

    /// Deserialize based on encoding type
    ///
    /// Returns actual Python object (not bytes!). `key` names the value in an error.
    pub fn deserialize(
        &self,
        py: Python,
        data: &[u8],
        encoding: EncodingType,
        key: ValueKey<'_>,
    ) -> PyResult<Py<PyAny>> {
        match encoding {
            EncodingType::Raw => {
                // Return as bytes
                Ok(PyBytes::new(py, data).into())
            }
            EncodingType::DataPacker => {
                // Determine what type of DataPacker data this is based on length and content
                if data.is_empty() {
                    return Ok(PyBytes::new(py, data).into());
                }

                // Primitives are exactly 8 bytes (i64, f64)
                let small_vector = data.len() < SMALLEST_VECTOR && is_small_vector(data);
                if let Ok(bytes) = <[u8; 8]>::try_from(data) {
                    match Number::read(bytes) {
                        number if small_vector && !number.is_small() => {}
                        Number::Whole(whole) => return whole.into_py_any(py),
                        Number::Real(real) => return real.into_py_any(py),
                    }
                }

                // Vectors have type byte (0x01-0x0A)
                if small_vector
                    || data.len() >= SMALLEST_VECTOR && ElementType::from_u8(data[0]).is_some()
                {
                    let elem_type = ElementType::from_u8(data[0]).unwrap();
                    match crate::packer::unpack_vector(py, data, 0, None, elem_type) {
                        // Bytes that are no vector; anything else says that numpy failed.
                        Err(error)
                            if error.is_instance_of::<pyo3::exceptions::PyValueError>(py) => {}
                        vector => return vector,
                    }
                }

                // Try string (no specific marker, just valid UTF-8)
                if let Ok(s) = std::str::from_utf8(data) {
                    return Ok(s.into_pyobject(py).unwrap().into_any().unbind());
                }

                // Fallback to raw bytes
                Ok(PyBytes::new(py, data).into())
            }
            EncodingType::Utf8String => {
                // Decode UTF-8 bytes to string
                let s = std::str::from_utf8(data)
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
                Ok(s.into_pyobject(py).unwrap().into_any().unbind())
            }
            EncodingType::MessagePack => unpack_messagepack(py, data),
            EncodingType::Json => {
                let json_mod = py.import("json")?;
                let text = std::str::from_utf8(data)
                    .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
                let decoded = json_mod.call_method1("loads", (text,))?;
                Ok(decoded.into())
            }
            EncodingType::Cbor => unpack_cbor(py, data),
            EncodingType::Pickle => {
                if !self.use_pickle_fallback {
                    return Err(pickle_refused(py, key));
                }
                if names_numpy(data) {
                    // As a whole first: a thread that begins with a part of numpy, as pickles
                    // do, and one that loads the whole wait for each other.
                    py.import("numpy")?;
                }
                let pickle = py.import("pickle")?;
                let unpickled = pickle.call_method1("loads", (PyBytes::new(py, data),))?;
                Ok(unpickled.into())
            }
            EncodingType::Reserved => {
                Err(pyo3::exceptions::PyValueError::new_err("Reserved encoding type"))
            }
        }
    }
}
